"""Evaluate WholeModel (DA3 backbone) under two conditions:
  - GT pose:   use_gt_camera=True  (ground-truth 4x4 c2w from HDF5)
  - Pred pose: use_gt_camera=False, use_ray_pose=True  (DA3 ray head)

Reports per-scene and aggregate normal MAE/RMSE + mask IoU for each condition,
then prints a side-by-side comparison table.

Saves per-scene visualisation strips and raw .npz predictions for future vis.

Usage:
    conda run -n DAv3 python script/pose_ablation_eval.py \
        --ckpt ckpts/train_20260420_001458/epoch_020_E.pt \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir eval_results/pose_ablation/
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, ".."))
sys.path.append(os.path.join(BASE_DIR, "..", "external", "Depth-Anything-3", "src"))

from Model.DA3 import DA3VisualEncoderWrapper
from Model.Dataset import Mirror3DDataset
from Model.model import WholeModel


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _move_to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def angular_error_deg(pred_nchw, gt_nchw, mask_n1hw=None, eps=1e-6):
    """Returns per-pixel angular error in degrees; NaN where mask is 0."""
    p = pred_nchw.astype(np.float32)
    g = gt_nchw.astype(np.float32)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    dot = np.clip(np.sum(p * g, axis=1, keepdims=True), -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    if mask_n1hw is not None:
        ang = np.where(mask_n1hw > 0.5, ang, np.nan)
    return ang  # (N, 1, H, W)


def normal_to_rgb(n_chw: np.ndarray) -> np.ndarray:
    """(3,H,W) float [-1,1] → (H,W,3) uint8."""
    n = np.clip(np.transpose(n_chw, (1, 2, 0)), -1.0, 1.0)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def _undo_imagenet(t_chw: torch.Tensor) -> np.ndarray:
    """ImageNet-normalised CHW tensor → HWC uint8."""
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std  = np.array([0.229, 0.224, 0.225], np.float32)
    x = t_chw.cpu().float().numpy()
    x = np.transpose(x * std[:, None, None] + mean[:, None, None], (1, 2, 0))
    return (x * 255).clip(0, 255).astype(np.uint8)


def _save_vis(vis_dir: str, tag: str, scene_name: str, sample_idx: int,
              rgb_chw: torch.Tensor,
              pred_n: np.ndarray, gt_n: np.ndarray,
              pred_m: np.ndarray, gt_m: np.ndarray,
              ang: np.ndarray):
    os.makedirs(vis_dir, exist_ok=True)

    H, W = gt_n.shape[1], gt_n.shape[2]

    rgb = _undo_imagenet(rgb_chw)
    pred_rgb = normal_to_rgb(pred_n)
    gt_rgb   = normal_to_rgb(gt_n)

    # Error heatmap (mirror region only, 0-90° → colormap)
    err = np.where(gt_m[0] > 0.5, np.nan_to_num(ang[0], nan=0.0), 0.0).astype(np.float32)
    err_color = cv2.applyColorMap((np.clip(err / 90.0, 0, 1) * 255).astype(np.uint8),
                                   cv2.COLORMAP_JET)
    err_color = cv2.cvtColor(err_color, cv2.COLOR_BGR2RGB)
    err_color[gt_m[0] < 0.5] = 0

    # Predicted mask (binarised at 0.5)
    pred_m_vis = (np.repeat((pred_m[0, 0:1] > 0.5).astype(np.uint8) * 255, 3, axis=0))
    pred_m_vis = np.transpose(pred_m_vis, (1, 2, 0))

    # GT mask
    gt_m_vis = (np.repeat((gt_m[0:1] > 0.5).astype(np.uint8) * 255, 3, axis=0))
    gt_m_vis = np.transpose(gt_m_vis, (1, 2, 0))

    def _resize(img, h, w):
        if img.shape[:2] != (h, w):
            return cv2.resize(img, (w, h))
        return img

    panels = [_resize(x, H, W) for x in [rgb, gt_rgb, pred_rgb, err_color, gt_m_vis, pred_m_vis]]
    strip = np.concatenate(panels, axis=1)

    fname = f"{sample_idx:04d}_{tag}_{scene_name}.png"
    cv2.imwrite(os.path.join(vis_dir, fname),
                cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def _save_npz(npz_dir: str, tag: str, scene_name: str, sample_idx: int,
              pred_normals: np.ndarray, pred_masks: np.ndarray,
              gt_normals: np.ndarray, gt_masks: np.ndarray):
    """Save raw per-scene predictions for future custom visualisation."""
    os.makedirs(npz_dir, exist_ok=True)
    fname = f"{sample_idx:04d}_{tag}_{scene_name}.npz"
    np.savez_compressed(
        os.path.join(npz_dir, fname),
        pred_normals=pred_normals,  # (S, 3, H, W)
        pred_masks=pred_masks,      # (S, 1, H, W)
        gt_normals=gt_normals,      # (S, 3, H, W)
        gt_masks=gt_masks,          # (S, 1, H, W)
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str, device: torch.device) -> WholeModel:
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

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}  (epoch={ckpt.get('epoch', '?')})")
    return model


# ---------------------------------------------------------------------------
# Evaluation loop for one condition
# ---------------------------------------------------------------------------

def evaluate_condition(
    model: WholeModel,
    dataloader: DataLoader,
    device: torch.device,
    condition: str,          # "gt_pose" | "pred_pose"
    save_dir: str,
    grid_size: int = 50,
    amp: bool = True,
):
    """Run inference under one pose condition and compute metrics.

    Returns a dict with aggregate metrics and a list of per-scene records.
    """
    assert condition in ("gt_pose", "pred_pose")
    use_gt_camera = (condition == "gt_pose")
    use_ray_pose  = (condition == "pred_pose")

    vis_dir = os.path.join(save_dir, condition, "vis")
    npz_dir = os.path.join(save_dir, condition, "npz")
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)

    normal_errors_all = []
    mask_ious_all = []
    per_scene = []

    with torch.no_grad():
        for sample_idx, batch in enumerate(dataloader):
            batch = _move_to_device(batch, device)

            rgb    = batch["rgb_frames"]     # (B, S, 3, H, W)
            gt_n   = batch["gt_normals"]     # (B, S, 3, H, W)
            gt_m   = batch["mask"]           # (B, S, 1, H, W)
            pose   = batch.get("pose", None) # (B, S, 4, 4)

            B, S, _, H, W = rgb.shape

            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                pred = model(
                    rgb,
                    grid_size=grid_size,
                    use_gt_camera=use_gt_camera,
                    gt_camera_params=pose if use_gt_camera else None,
                    use_ray_pose=use_ray_pose,
                )

            pred_n  = pred["normal"].float()      # (B, S, 3, H, W)
            pred_ml = pred["mask_logits"].float()  # (B, S, 1, H, W)
            pred_mp = torch.sigmoid(pred_ml)       # (B, S, 1, H, W)

            # Flatten to (B*S, ...) for per-frame metrics
            pred_n_flat  = pred_n.view(B * S, 3, H, W)
            pred_mp_flat = pred_mp.view(B * S, 1, H, W)
            gt_n_flat    = F.normalize(gt_n.view(B * S, 3, H, W).float(), dim=1)
            gt_m_flat    = gt_m.view(B * S, 1, H, W).float()

            pred_n_np  = pred_n_flat.cpu().numpy()
            pred_mp_np = pred_mp_flat.cpu().numpy()
            gt_n_np    = gt_n_flat.cpu().numpy()
            gt_m_np    = gt_m_flat.cpu().numpy()

            # --- normal error (masked) ---
            ang = angular_error_deg(pred_n_np, gt_n_np, gt_m_np)  # (B*S, 1, H, W)
            mae  = float(np.nanmean(ang))
            rmse = float(np.sqrt(np.nanmean(ang ** 2)))
            normal_errors_all.append(ang.reshape(-1))

            # --- mask IoU ---
            pred_bin = (pred_mp_np > 0.5).astype(np.float32)
            gt_bin   = (gt_m_np > 0.5).astype(np.float32)
            inter = (pred_bin * gt_bin).sum(axis=(1, 2, 3))
            union = (pred_bin + gt_bin - pred_bin * gt_bin).sum(axis=(1, 2, 3)) + 1e-6
            iou = float(np.mean(inter / union))
            mask_ious_all.append(inter / union)

            # --- scene name ---
            scene_name = "unknown"
            for k in ("scene_name", "scene_id", "name"):
                if k in batch:
                    v = batch[k]
                    scene_name = str(v[0] if isinstance(v, (list, tuple)) else v)
                    break

            record = {
                "scene_name": scene_name,
                "sample_idx": sample_idx,
                "normal_mae_deg": mae,
                "normal_rmse_deg": rmse,
                "mask_iou": iou,
            }
            per_scene.append(record)

            print(
                f"[{condition}] [{sample_idx:04d}] {scene_name:20s} | "
                f"mae={mae:6.3f}°  rmse={rmse:6.3f}°  iou={iou:.4f}"
            )

            # --- save visualisation (first frame of scene) ---
            _save_vis(
                vis_dir, condition, scene_name, sample_idx,
                rgb[0, 0],
                pred_n_np[0], gt_n_np[0],
                pred_mp_np[0:1], gt_m_np[0],
                ang[0],
            )

            # --- save raw predictions ---
            _save_npz(
                npz_dir, condition, scene_name, sample_idx,
                pred_normals=pred_n_np,   # all frames
                pred_masks=pred_mp_np,
                gt_normals=gt_n_np,
                gt_masks=gt_m_np,
            )

    # Aggregate
    all_ang = np.concatenate(normal_errors_all)
    all_iou = np.concatenate(mask_ious_all)
    summary = {
        "normal_mae_deg":  float(np.nanmean(all_ang)),
        "normal_rmse_deg": float(np.sqrt(np.nanmean(all_ang ** 2))),
        "mask_iou":        float(np.mean(all_iou)),
        "n_scenes":        len(per_scene),
    }

    cond_dir = os.path.join(save_dir, condition)
    with open(os.path.join(cond_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(cond_dir, "metrics_per_scene.json"), "w") as f:
        json.dump(per_scene, f, indent=2)

    return summary, per_scene


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="GT vs predicted pose ablation eval")
    p.add_argument("--ckpt",       type=str, required=True,
                   help="Path to checkpoint .pt (e.g. epoch_020_E.pt)")
    p.add_argument("--data_root",  type=str, required=True)
    p.add_argument("--save_dir",   type=str, default="eval_results/pose_ablation")
    p.add_argument("--split",      type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h",   type=int, default=504)
    p.add_argument("--target_w",   type=int, default=504)
    p.add_argument("--max_frames", type=int, default=10)
    p.add_argument("--min_frames", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers",type=int, default=4)
    p.add_argument("--grid_size",  type=int, default=50)
    p.add_argument("--device",     type=str, default="cuda")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--disable_amp",action="store_true")
    p.add_argument("--conditions", type=str, default="gt_pose,pred_pose",
                   help="Comma-separated subset of: gt_pose,pred_pose")
    p.add_argument("--val_subset", type=int, default=0,
                   help="Limit evaluation to first N scenes (0 = all)")
    args = p.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = load_model(args.ckpt, device)

    ds = Mirror3DDataset(
        processed_dir=args.data_root,
        target_size=(args.target_h, args.target_w),
        is_train=(args.split == "train"),
        max_frames=args.max_frames,
        min_frames=args.min_frames,
    )
    if args.val_subset > 0:
        from torch.utils.data import Subset
        ds = Subset(ds, list(range(min(args.val_subset, len(ds)))))

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    conditions = [c.strip() for c in args.conditions.split(",")]
    results = {}

    for cond in conditions:
        print(f"\n{'='*60}")
        print(f"Running condition: {cond}")
        print(f"{'='*60}")
        summary, _ = evaluate_condition(
            model=model,
            dataloader=loader,
            device=device,
            condition=cond,
            save_dir=args.save_dir,
            grid_size=args.grid_size,
            amp=not args.disable_amp,
        )
        results[cond] = summary

    # Save comparison
    with open(os.path.join(args.save_dir, "comparison.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Print comparison table
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    header = f"{'Condition':<15} {'Normal MAE (°)':>16} {'Normal RMSE (°)':>17} {'Mask IoU':>10}"
    print(header)
    print("-" * len(header))
    for cond, m in results.items():
        print(
            f"{cond:<15} "
            f"{m['normal_mae_deg']:>16.3f} "
            f"{m['normal_rmse_deg']:>17.3f} "
            f"{m['mask_iou']:>10.4f}"
        )

    if "gt_pose" in results and "pred_pose" in results:
        gt  = results["gt_pose"]
        pr  = results["pred_pose"]
        print(f"\nDelta (pred - gt):")
        print(f"  Normal MAE:  {pr['normal_mae_deg']  - gt['normal_mae_deg']:+.3f}°")
        print(f"  Normal RMSE: {pr['normal_rmse_deg'] - gt['normal_rmse_deg']:+.3f}°")
        print(f"  Mask IoU:    {pr['mask_iou']        - gt['mask_iou']:+.4f}")

    print(f"\nResults saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
