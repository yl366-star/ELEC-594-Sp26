import torch
import torch.optim as optim
import os
import sys

os.environ['OMP_NUM_THREADS'] = '2'
torch.set_num_threads(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'external/RAFT/core'))
sys.path.append(os.path.join(BASE_DIR, '..'))

BASE_DA3 = os.path.join(BASE_DIR, '..', 'external', 'Depth-Anything-3', 'src')
sys.path.append(BASE_DA3)

from Model.model import *
from Model.DA3 import DA3VisualEncoderWrapper
from Model.Loss import *
from Model.Dataset import Mirror3DDataset, DynamicFrameBatchSampler, TupleSafeSubset
import argparse
import tqdm
import datetime
import numpy as np
import matplotlib.pyplot as plt
import math
import time
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset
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

def assert_finite(x, name):
    if x is None:
        return
    if not torch.is_tensor(x):
        return
    if not torch.isfinite(x).all():
        bad = ~torch.isfinite(x)
        print(f"\n[BAD] {name}")
        print("shape:", tuple(x.shape))
        print("num_bad:", bad.sum().item())
        try:
            x2 = torch.nan_to_num(x.detach())
            print("min:", x2.min().item())
            print("max:", x2.max().item())
            print("mean:", x2.mean().item())
        except Exception:
            pass
        raise RuntimeError(f"{name} has nan/inf")

def check_model_grads(model):
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            print(f"\n[BAD GRAD] {name}")
            g = torch.nan_to_num(p.grad.detach())
            print("grad min:", g.min().item())
            print("grad max:", g.max().item())
            print("grad mean:", g.mean().item())
            raise RuntimeError(f"gradient nan/inf in {name}")

def check_model_params(model):
    for name, p in model.named_parameters():
        if not torch.isfinite(p.data).all():
            print(f"\n[BAD PARAM] {name}")
            d = torch.nan_to_num(p.data.detach())
            print("param min:", d.min().item())
            print("param max:", d.max().item())
            print("param mean:", d.mean().item())
            raise RuntimeError(f"parameter nan/inf in {name}")

def grad_global_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            n = p.grad.detach().data.norm(2)
            total += n.item() ** 2
    return total ** 0.5

def train_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default='/home/yl366/temp_dataset/processed_dataset_merged/')
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--target_h", type=int, default=504)
    parser.add_argument("--target_w", type=int, default=504)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_dir", type=str, default="/home/yl366/Weingartenmap_patch/ckpts/")
    parser.add_argument("--run_name", type=str, default=None, help="Optional suffix appended to the run directory name")
    parser.add_argument("--save_every_epochs", type=int, default=10)

    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--min_frames", type=int, default=2)

    parser.add_argument("--w_pose", type=float, default=0.0)
    parser.add_argument("--w_mask", type=float, default=0.1)
    parser.add_argument("--w_weingarten", type=float, default=0.0)
    parser.add_argument("--w_integrability", type=float, default=0.0)
    parser.add_argument("--w_normal", type=float, default=10.0)
    parser.add_argument("--w_physics", type=float, default=0.0)
    parser.add_argument("--w_divergence", type=float, default=0.0)

    parser.add_argument("--debug_subset", type=int, default=0)
    parser.add_argument("--epoch_subset", type=int, default=0,
                        help="If > 0, sample this many training scenes per epoch (different each epoch).")
    parser.add_argument("--val_subset", type=int, default=0,
                        help="If > 0, evaluate on a fixed random subset of this many val scenes.")
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--shuffle_train", action="store_true")
    parser.add_argument("--use_gt_camera", action="store_true")

    parser.add_argument("--resume_from", type=int, default=0, help="epoch number to resume from")
    parser.add_argument("--ckpt_to_load", type=str, default=None, help="Path to checkpoint to load model weights from (but not optimizer/scheduler)")
    
    args = parser.parse_args()

    _set_seed(args.seed)
    torch.autograd.set_detect_anomaly(True)

    times = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"_{args.run_name}" if args.run_name else ""
    save_dir = os.path.join(args.save_dir, f"train_{times}{run_tag}")
    os.makedirs(save_dir, exist_ok=True)
    log_file = open(os.path.join(save_dir, "train_log.txt"), "a")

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

    full_ds = Mirror3DDataset(args.data_root, target_size=target_size, max_frames=args.max_frames)

    if args.debug_subset and args.debug_subset > 0:
        n_keep = min(args.debug_subset, len(full_ds))
        full_ds = TupleSafeSubset(full_ds, list(range(n_keep)))

    n_total = len(full_ds)
    print(f"Total dataset size: {n_total}")
    n_val = max(1, int(round(n_total * args.val_ratio)))
    n_train = max(1, n_total - n_val)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))

    train_ds = TupleSafeSubset(full_ds, train_ds.indices)
    val_indices = val_ds.indices
    if args.val_subset > 0 and args.val_subset < len(val_indices):
        rng = torch.Generator().manual_seed(args.seed)
        perm = torch.randperm(len(val_indices), generator=rng)[:args.val_subset].tolist()
        val_indices = [val_indices[i] for i in perm]
    val_ds = TupleSafeSubset(full_ds, val_indices)

    batch_sampler = DynamicFrameBatchSampler(
        dataset_len=len(train_ds),
        batch_size=args.batch_size, 
        shuffle=args.shuffle_train, 
        min_frames=args.min_frames, max_frames=args.max_frames, 
        drop_last=False, seed=args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = WholeModel(
        encoder=DA3VisualEncoderWrapper(
            model_name="da3-large",
            freeze_backbone=True,
            unfreeze_last_n_blocks=0,
        ),
        backbone_type="da3",
        patch_size=14,
        patch_start_idx=5,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)


    global_step = 0
    ckpt_path = args.ckpt_to_load if args.ckpt_to_load is not None else os.path.join(save_dir, f"epoch_{args.resume_from:03d}.pt")
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint['model']
        if not isinstance(model, torch.nn.DataParallel) and list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict)
        opt.load_state_dict(checkpoint['opt'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        global_step = checkpoint.get('global_step', 0)
        print(f"Resumed at global_step={global_step}")

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f"Using {n_gpus} GPUs")
        if n_gpus > 1:
            model = torch.nn.DataParallel(model)

    scaler = torch.amp.GradScaler('cuda', enabled=not args.disable_amp)

    def run_one_epoch(loader, train=True, epoch=1):
        nonlocal global_step
        model.train(train)
        total_loss, total_ln, total_lw, total_li, total_lphys = 0.0, 0.0, 0.0, 0.0, 0.0
        count = 0
        logged_images_this_epoch = False

        for it, batch in tqdm.tqdm(enumerate(loader), total=len(loader), desc="Train" if train else "Val"):
            batch_cpu = batch
            try:
                batch = _move_to_device(batch, device)

                assert_finite(batch["rgb_frames"], "batch/rgb_frames")
                assert_finite(batch["gt_normals"], "batch/gt_normals")
                assert_finite(batch["mask"], "batch/mask")
                assert_finite(batch.get("pose", None), "batch/pose")

                rgb = batch["rgb_frames"]
                gt = batch["gt_normals"]
                mask = batch["mask"]
                pose_in = batch.get("pose", None)

                B, S, C, H, W = rgb.shape

                gt = gt.view(B, S, 3, H, W)
                mask = mask.view(B, S, 1, H, W)

                if mask.sum().item() < 1:
                    raise RuntimeError(f"empty mask at epoch={epoch}, iter={it}")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=not args.disable_amp):
                    prediction = model(
                        rgb, grid_size=50,
                        use_gt_camera=args.use_gt_camera,
                        gt_camera_params=pose_in if args.use_gt_camera else None,
                    )

                    # assert_finite(prediction["normal"], "prediction/normal")
                    # assert_finite(prediction["mask_logits"], "prediction/mask_logits")
                    # assert_finite(prediction.get("tracks"), "prediction/tracks")
                    # assert_finite(prediction.get("raw_pose_pred"), "prediction/raw_pose_pred")

                    pred_normals = prediction["normal"].float()
                    mask_logits = prediction["mask_logits"].float()
                    raw_tracks = prediction.get("tracks", torch.zeros_like(pred_normals)).float()
                    _rpp = prediction.get("raw_pose_pred", None)
                    raw_pose_pred = _rpp.float() if _rpp is not None else torch.zeros(B, S, 7, device=rgb.device)

                    # print(raw_pose_pred.shape, pose_in.shape)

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

                    assert_finite(loss, "loss/total")
                    for k, v in parts.items():
                        assert_finite(v, f"loss_part/{k}")

                if train:
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)

                    check_model_grads(model)
                    gnorm = grad_global_norm(model)

                    if args.grad_clip is not None and args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))

                    scaler.step(opt)
                    scaler.update()
                    check_model_params(model)

                    writer.add_scalar("Train/Total_Loss", loss.item(), global_step)
                    writer.add_scalar("Train/Loss_Normal", parts["normal"].item(), global_step)
                    writer.add_scalar("Train/Loss_Mask", parts["mask"].item(), global_step)
                    # writer.add_scalar("Train/Loss_Weingarten", parts.get("weingarten", torch.tensor(0.0)).item(), global_step)
                    # writer.add_scalar("Train/Loss_Integrability", parts.get("integrability", torch.tensor(0.0)).item(), global_step)
                    # if "physics" in parts:
                    #     writer.add_scalar("Train/Loss_Physics", parts["physics"].item(), global_step)
                    # if "divergence" in parts:
                    #     writer.add_scalar("Train/Loss_Divergence", parts["divergence"].item(), global_step)
                    writer.add_scalar("Train/Grad_Norm", gnorm, global_step)
                    writer.add_scalar("LR", opt.param_groups[0]["lr"], global_step)

                    global_step += 1

                    if args.log_every > 0 and (global_step % args.log_every == 0):
                        lr_now = opt.param_groups[0]["lr"]
                        log_file.write(
                            f"step={global_step} epoch={epoch} iter={it} lr={lr_now:.6f} "
                            f"loss={loss.item():.7f} ln={parts['normal'].item():.7f} "
                            f"lw={parts.get('weingarten', torch.tensor(0.0)).item():.7f} li={parts.get('integrability', torch.tensor(0.0)).item():.7f} "
                            f"l_physics={parts['physics'].item():.7f} " if "physics" in parts else ""
                            f"l_divergence={parts['divergence'].item():.7f} " if "divergence" in parts else ""
                        )
                        log_file.flush()

                if not logged_images_this_epoch:
                    mode = "Train" if train else "Val"
                    step_to_log = global_step if train else epoch

                    _mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(3, 1, 1)
                    _std  = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(3, 1, 1)
                    writer.add_image(f"{mode}/RGB", (rgb[0, 0] * _std + _mean).clamp(0, 1), step_to_log)
                    pred_n_vis = (pred_normals[0, 0] + 1.0) / 2.0
                    gt_n_vis = (gt[0, 0] + 1.0) / 2.0
                    writer.add_image(f"{mode}/Normal_Pred", pred_n_vis, step_to_log)
                    writer.add_image(f"{mode}/Normal_GT", gt_n_vis, step_to_log)
                    mask_prob_vis = torch.sigmoid(mask_logits[0, 0])
                    writer.add_image(f"{mode}/Mask_Pred", mask_prob_vis, step_to_log)
                    writer.add_image(f"{mode}/Mask_GT", mask[0, 0], step_to_log)

                    logged_images_this_epoch = True

                total_loss += float(loss.detach().item())
                total_ln += float(parts["normal"].detach().item())
                total_lw += float(parts.get("weingarten", torch.tensor(0.0)).detach().item())
                total_li += float(parts.get("integrability", torch.tensor(0.0)).detach().item())
                if "physics" in parts:
                    total_lphys += float(parts["physics"].detach().item())
                count += 1

            except Exception as e:
                save_dict = {"epoch": epoch, "iter": it}
                if isinstance(batch_cpu, dict):
                    for k, v in batch_cpu.items():
                        if torch.is_tensor(v):
                            save_dict[k] = v.detach().cpu()
                        else:
                            save_dict[k] = v
                torch.save(save_dict, os.path.join(save_dir, f"bad_batch_e{epoch:03d}_i{it:06d}.pt"))
                print(f"\n[CRASH] saved bad batch: epoch={epoch}, iter={it} to {save_dir}")
                raise e

        if count == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        return total_loss / count, total_ln / count, total_lw / count, total_li / count, total_lphys / count

    best_val = float("inf")



    for epoch in range(args.resume_from + 1, args.epochs + 1):
        if args.epoch_subset > 0 and args.epoch_subset < len(train_ds):
            rng = torch.Generator().manual_seed(args.seed + epoch)
            perm = torch.randperm(len(train_ds), generator=rng)[:args.epoch_subset].tolist()
            epoch_ds = TupleSafeSubset(train_ds, perm)
            epoch_sampler = DynamicFrameBatchSampler(
                dataset_len=len(epoch_ds),
                batch_size=args.batch_size,
                shuffle=True,
                min_frames=args.min_frames, max_frames=args.max_frames,
                drop_last=False, seed=args.seed + epoch,
            )
            epoch_loader = DataLoader(epoch_ds, batch_sampler=epoch_sampler,
                                      num_workers=args.num_workers, pin_memory=True)
        else:
            batch_sampler.set_epoch(epoch)
            epoch_loader = train_loader

        t0 = time.time()
        total_loss, total_ln, total_lw, total_li, total_lphys = run_one_epoch(epoch_loader, train=True, epoch=epoch)

        with torch.no_grad():
            va_loss, va_ln, va_lw, va_li, va_lphys = run_one_epoch(val_loader, train=False, epoch=epoch)

        scheduler.step()
        dt = time.time() - t0

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model": model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict(),
            "opt": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
            "val_loss": va_loss,
            "scaler": scaler.state_dict(),
        }

        if (epoch % max(1, args.save_every_epochs)) == 0:
            torch.save(ckpt, os.path.join(save_dir, f"epoch_{epoch:03d}.pt"))

        if va_loss < best_val:
            best_val = va_loss
            torch.save(ckpt, os.path.join(save_dir, "best.pt"))

        log_file.write(
            f"epoch={epoch}/{args.epochs} time={dt:.1f}s "
            f"train(loss={total_loss:.7f}, ln={total_ln:.7f}, lw={total_lw:.7f}, li={total_li:.7f}, lphys={total_lphys:.7f}) "
            f"val(loss={va_loss:.7f}, ln={va_ln:.7f}, lw={va_lw:.7f}, li={va_li:.7f}, lphys={va_lphys:.7f})\n"
        )
        log_file.flush()

    writer.close()
    log_file.close()

if __name__ == "__main__":
    train_main()