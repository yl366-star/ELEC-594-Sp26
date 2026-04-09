import torch
import torch.optim as optim
import os
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'external/RAFT/core'))
sys.path.append(os.path.join(BASE_DIR, '..'))

from Model.model import *
from Model.Loss import *
from Model.Dataset import Mirror3DDataset

import argparse
import tqdm
import datetime

import numpy as np
import matplotlib.pyplot as plt

import math
import time
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.nn.parallel import DistributedDataParallel as DDP
import subprocess


from torch.utils.tensorboard import SummaryWriter



def _set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _move_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out

def _normalize_normals_chw(x, eps=1e-6):
    return F.normalize(x, p=2, dim=1, eps=eps)

def _reshape_pred_to_frames(pred_bhwc, num_frames):
    b, h, w, c = pred_bhwc.shape
    if c != 3 * num_frames:
        raise ValueError(f"pred channels={c} does not match 3*num_frames={3*num_frames}")
    pred = pred_bhwc.view(b, h, w, num_frames, 3)
    return pred

def _select_ref_frame(pred_bhwc_or_bhwf3, ref_idx):
    if pred_bhwc_or_bhwf3.dim() == 4:
        return pred_bhwc_or_bhwf3
    return pred_bhwc_or_bhwf3[:, :, :, ref_idx, :]

def train_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default='/rhf/yl366/Mirror3D/')

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--target_h", type=int, default=336)
    parser.add_argument("--target_w", type=int, default=336)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--save_dir", type=str, default="/rhf/yl366/ckpts/MirrorNormal")
    parser.add_argument("--save_every_epochs", type=int, default=1)

    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--min_frames", type=int, default=2)



    parser.add_argument("--w_pose", type=float, default=0.0)
    parser.add_argument("--w_mask", type=int, default=1.0)
    parser.add_argument("--w_weingarten", type=float, default=0.0)
    parser.add_argument("--w_integrability", type=float, default=0.0)
    parser.add_argument("--w_normal", type=float, default=1.0)
    parser.add_argument("--w_physics", type=float, default=0.0)
    parser.add_argument("--w_divergence", type=float, default=0.0)
    args = parser.parse_args()

    _set_seed(args.seed)
    times = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"train_{times}")
    os.makedirs(save_dir, exist_ok=True)
    log_file = open(os.path.join(save_dir, "train_log.txt"), "a")

    # logging training configs
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except:
        git_hash = "unknown"

    with open(os.path.join(save_dir, "train_args.txt"), "a") as f:
        for k, v in vars(args).items():
            f.write(f"{k}: {v}\n")
        f.write(f"\ngit_hash: {git_hash}\n")



    device = torch.device(args.device if torch.cuda.is_available() else "cpu")


    writer = SummaryWriter(log_dir=os.path.join(save_dir, "tensorboard"))

    target_size = (args.target_h, args.target_w)

    full_ds = Mirror3DDataset(DIR=args.data_root, target_size=target_size, is_train=True, max_frames=args.max_frames, min_frames=args.min_frames)
    n_total = len(full_ds)
    n_val = max(1, int(round(n_total * args.val_ratio)))
    n_train = max(1, n_total - n_val)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model =  WholeModel(
        encoder=VGGTVisualEncoderWrapper(
            vggt=VGGT.from_pretrained("facebook/VGGT-1B"),
            freeze_encoder=True,
            unfreeze_camera_head=False,
            unfreeze_point_head=False,
            unfreeze_depth_head=False,
            unfreeze_track_head=False,
        ),
        patch_size=14,
        patch_start_idx=5,
    ).to(device)

    model.train()

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f"Using {n_gpus} GPUs")
        if n_gpus > 1:
            model = torch.nn.DataParallel(model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    global_step = 0

    def run_one_epoch(loader, train=True, epoch=1):
        nonlocal global_step
        model.train(train)
        total_loss, total_ln, total_lw, total_li, total_lphys = 0.0, 0.0, 0.0, 0.0, 0.0
        count = 0

        logged_images_this_epoch = False

        for it, batch in tqdm.tqdm(enumerate(loader), total=len(loader), desc="Train" if train else "Val"):
            batch = _move_to_device(batch, device)

            rgb = batch["rgb_frames"]
            gt = batch["gt_normals"]
            mask = batch["mask"] 
            pose_in = batch.get("pose", None)

            B, S, C, H, W = rgb.shape

            gt = gt.view(B, S, 3, H, W)
            mask = mask.view(B, S, 1, H, W)
            

            # with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            prediction = model(rgb, grid_size=50, use_gt_camera=(pose_in is not None), gt_camera_params=pose_in)
            
            
            pred_normals = prediction["normal"].float()
            mask_logits = prediction["mask_logits"].float()
            raw_tracks = prediction["tracks"].float() 
            raw_pose_pred = prediction["raw_pose_pred"].float()

            # print all shapes for debugging
            # print(f"rgb: {rgb.shape}, gt: {gt.shape}, mask: {mask.shape}, pose_in: {pose_in.shape if pose_in is not None else None}")
            # print(f"pred_normals: {pred_normals.shape}, mask_logits: {mask_logits.shape}, raw_tracks: {raw_tracks.shape}, raw_pose_pred: {raw_pose_pred.shape}")

            loss, parts = combined_mirror_geometry_loss(
                pred_normals=pred_normals,
                gt_normals=gt,
                pred_pose=raw_pose_pred,
                gt_pose=pose_in,
                pred_mask=mask_logits,
                gt_mask=mask,
                tracks=raw_tracks,
                w_normal=args.w_normal,
                w_weingarten=args.w_weingarten,
                w_integrability=args.w_integrability,
                w_mask=args.w_mask,
                w_pose=args.w_pose,
                w_physics=args.w_physics,        
                w_divergence=args.w_divergence,   
                weingarten_eps=1e-3,
                integrability_eps=1e-3,
                mask_erode_k=1,
            )

            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if args.grad_clip is not None and args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scaler.step(opt)
                scaler.update()
                
                writer.add_scalar("Train/Total_Loss", loss.item(), global_step)
                writer.add_scalar("Train/Loss_Normal", parts["normal"].item(), global_step)
                writer.add_scalar("Train/Loss_Weingarten", parts["weingarten"].item(), global_step)
                writer.add_scalar("Train/Loss_Integrability", parts["integrability"].item(), global_step)
                if "physics" in parts:
                    writer.add_scalar("Train/Loss_Physics", parts["physics"].item(), global_step)
                writer.add_scalar("LR", opt.param_groups[0]["lr"], global_step)
                
                global_step += 1

                if args.log_every > 0 and (global_step % args.log_every == 0):
                    lr_now = opt.param_groups[0]["lr"]
                    log_file.write(f"step={global_step} epoch={epoch} iter={it} lr={lr_now:.6f} loss={loss.item():.5f} "
                                f"ln={parts['normal'].item():.5f} lw={parts['weingarten'].item():.5f}\n")
                    log_file.flush()


            # --- TensorBoard 图像可视化 (每个 Epoch 每个模式仅记录一次) ---
            if not logged_images_this_epoch:
                mode = "Train" if train else "Val"
                step_to_log = global_step if train else epoch
                
                # 取 Batch 中的第一个序列的参考帧 (第0帧)
                # RGB 从 [0, 1] 直接记录
                writer.add_image(f"{mode}/RGB", rgb[0, 0], step_to_log)
                
                # 法线从 [-1, 1] 映射到 [0, 1] 才能正确显示颜色
                pred_n_vis = (pred_normals[0, 0] + 1.0) / 2.0
                gt_n_vis = (gt[0, 0] + 1.0) / 2.0
                writer.add_image(f"{mode}/Normal_Pred", pred_n_vis, step_to_log)
                writer.add_image(f"{mode}/Normal_GT", gt_n_vis, step_to_log)
                
                # Mask 经过 Sigmoid 后映射到 [0, 1]
                mask_prob_vis = torch.sigmoid(mask_logits[0, 0])
                writer.add_image(f"{mode}/Mask_Pred", mask_prob_vis, step_to_log)
                writer.add_image(f"{mode}/Mask_GT", mask[0, 0], step_to_log)
                
                logged_images_this_epoch = True

            total_loss += float(loss.detach().item())
            total_ln += float(parts["normal"].detach().item())
            total_lw += float(parts["weingarten"].detach().item())
            total_li += float(parts["integrability"].detach().item())
            if "physics" in parts:
                total_lphys += float(parts["physics"].detach().item())
            count += 1

        if count == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        return total_loss / count, total_ln / count, total_lw / count, total_li / count, total_lphys / count

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        total_loss, total_ln, total_lw, total_li, total_lphys = run_one_epoch(train_loader, train=True, epoch=epoch)

        with torch.no_grad():
            va_loss, va_ln, va_lw, va_li, va_lphys = run_one_epoch(val_loader, train=False, epoch=epoch)

        scheduler.step()

        dt = time.time() - t0
        # print(
        #     f"epoch={epoch}/{args.epochs} time={dt:.1f}s "
        #     f"train(loss={total_loss:.5f}, ln={total_ln:.5f}, lw={total_lw:.5f}, li={total_li:.5f}) "
        #     f"val(loss={va_loss:.5f}, ln={va_ln:.5f}, lw={va_lw:.5f}, li={va_li:.5f})"
        # )

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model": model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict(),
            "opt": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
            "val_loss": va_loss,
        }

        if (epoch % max(1, args.save_every_epochs)) == 0:
            torch.save(ckpt, os.path.join(save_dir, f"epoch_{epoch:03d}.pt"))

        if va_loss < best_val:
            best_val = va_loss
            torch.save(ckpt, os.path.join(save_dir, "best.pt"))
        
    
    writer.close()

if __name__ == "__main__":
    train_main()

