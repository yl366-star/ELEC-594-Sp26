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
# multiple gpus
from torch.nn.parallel import DistributedDataParallel as DDP
import subprocess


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

def _ensure_model_out_channels(model, out_channels):
    if not hasattr(model, "outc"):
        raise ValueError("model must have attribute `outc` (nn.Conv2d)")
    conv = model.outc
    if conv.out_channels == out_channels:
        return model
    new_conv = torch.nn.Conv2d(conv.in_channels, out_channels, kernel_size=1, bias=True).to(conv.weight.device)
    torch.nn.init.kaiming_normal_(new_conv.weight, nonlinearity="linear")
    if new_conv.bias is not None:
        torch.nn.init.zeros_(new_conv.bias)
    model.outc = new_conv
    return model

def _forward_model(model, rgb_frames, mask, pose, flow):
    return model(rgb_frames=rgb_frames, masks=mask, pose=pose, flow=flow)

def train_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--num_frames", type=int, default=5)
    parser.add_argument("--use_flow", action="store_true")
    parser.add_argument("--use_mask", action="store_true")
    parser.add_argument("--w_weingarten", type=float, default=0.0)
    parser.add_argument("--w_integrability", type=float, default=0.0)
    parser.add_argument("--w_normal", type=float, default=1.0)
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
    parser.add_argument("--save_every_epochs", type=int, default=5)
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

    use_flow = bool(args.use_flow) and (args.num_frames > 1)
    use_pose = (args.num_frames > 1)
    use_mask = bool(args.use_mask)

    target_size = (args.target_h, args.target_w)

    full_ds = Mirror3DDataset(DIR=args.data_root, target_size=target_size, is_train=True, num_frames=args.num_frames)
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

    model = UNetMultiFrameNormals(
        num_frames=max(1, args.num_frames),
        in_rgb_ch=3,
        use_mask=use_mask,
        use_pose=use_pose,
        pose_embed_ch=64,
        use_flow=use_flow,
        flow_embed_ch=64,
        base_ch=64,
        bilinear=True,
        norm=True,
        fuse_mask_mode="ref",
    )

    with open(os.path.join(save_dir, "model.txt"), "w") as f:
        f.write(str(model))


    model = _ensure_model_out_channels(model, out_channels=3 * max(1, args.num_frames))

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f"Using {n_gpus} GPUs")
        if n_gpus > 1:
            model = torch.nn.DataParallel(model)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    global_step = 0

    def run_one_epoch(loader, train=True):
        nonlocal global_step
        model.train(train)
        total_loss = 0.0
        total_ln = 0.0
        total_lw = 0.0
        total_li = 0.0
        count = 0

        for it, batch in tqdm.tqdm(enumerate(loader), total=len(loader), desc="Train" if train else "Val"):
            batch = _move_to_device(batch, device)

            rgb = batch["rgb_frames"]
            gt = batch["gt_normals"]
            mask = batch["mask"] if use_mask else None

            # print(gt.shape)

            if args.num_frames == 1:
                if rgb.dim() != 4 or rgb.shape[1] < 3:
                    raise ValueError(f"rgb_frames must be (B,C,H,W) with C>=3, got {tuple(rgb.shape)}")
                rgb_in = rgb[:, :3, :, :]
                pose_in = None
                flow_in = None
            else:
                need_c = 3 * args.num_frames
                if rgb.dim() != 4 or rgb.shape[1] < need_c:
                    raise ValueError(f"rgb_frames must be (B,C,H,W) with C>={need_c}, got {tuple(rgb.shape)}")
                rgb_in = rgb[:, :need_c, :, :]
                pose_in = batch.get("pose", None)
                flow_in = batch.get("flow", None) if use_flow else None

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred = _forward_model(model, rgb_in, mask=mask, pose=pose_in, flow=flow_in)
                pred_f = _reshape_pred_to_frames(pred, num_frames=max(1, args.num_frames))
                pred_ref = _select_ref_frame(pred_f, ref_idx=max(0, args.num_frames - 1))

                # if gt.dim() == 4 and gt.shape[1] == 3:
                #     gt_bhwc = gt.permute(0, 2, 3, 1).contiguous()
                # elif gt.dim() == 4 and gt.shape[-1] == 3:
                #     gt_bhwc = gt.contiguous()
                # else:
                #     raise ValueError(f"gt_normals must be (B,3,H,W) or (B,H,W,3), got {tuple(gt.shape)}")

                # if mask is not None:
                #     if mask.dim() == 3:
                #         vm = mask
                #     elif mask.dim() == 4 and mask.shape[1] == 1:
                #         vm = mask[:, 0]
                #     else:
                #         raise ValueError(f"mask must be (B,H,W) or (B,1,H,W), got {tuple(mask.shape)}")
                # else:
                #     vm = None
                # print(pred_ref.shape)
                vm = mask[:, :, :, :].permute(0,2,3,1) if mask is not None else None
                # print(vm.shape if vm is not None else None)

                gt_bhwc = gt.permute(0, 2, 3, 1).contiguous() if gt.dim() == 4 else gt.contiguous()

                loss, parts = combined_mirror_geometry_loss(
                    pred_normals=pred,
                    gt_normals=gt_bhwc,
                    valid_mask=vm,
                    w_normal=float(args.w_normal),
                    w_weingarten=float(args.w_weingarten),
                    w_integrability=float(args.w_integrability),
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
                global_step += 1

                if args.log_every > 0 and (global_step % args.log_every == 0):
                    lr_now = opt.param_groups[0]["lr"]
                    log_file.write(f"step={global_step} epoch={epoch} iter={it} lr={lr_now:.6f} loss={loss.item():.5f} "
                                   f"ln={parts['normal'].item():.5f} lw={parts['weingarten'].item():.5f} "
                                   f"li={parts['integrability'].item():.5f}\n")
                    log_file.flush()

            total_loss += float(loss.detach().item())
            total_ln += float(parts["normal"].detach().item())
            total_lw += float(parts["weingarten"].detach().item())
            total_li += float(parts["integrability"].detach().item())
            count += 1

        if count == 0:
            return 0.0, 0.0, 0.0, 0.0
        return total_loss / count, total_ln / count, total_lw / count, total_li / count

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_ln, tr_lw, tr_li = run_one_epoch(train_loader, train=True)

        with torch.no_grad():
            va_loss, va_ln, va_lw, va_li = run_one_epoch(val_loader, train=False)

        scheduler.step()

        dt = time.time() - t0
        print(
            f"epoch={epoch}/{args.epochs} time={dt:.1f}s "
            f"train(loss={tr_loss:.5f}, ln={tr_ln:.5f}, lw={tr_lw:.5f}, li={tr_li:.5f}) "
            f"val(loss={va_loss:.5f}, ln={va_ln:.5f}, lw={va_lw:.5f}, li={va_li:.5f})"
        )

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

if __name__ == "__main__":
    train_main()

