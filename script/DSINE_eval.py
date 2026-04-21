"""Evaluate DSINE (CVPR 2024) on the Mirror3D val set as a per-frame baseline.

DSINE is a single-image model — each frame is run independently with no
temporal context. Predictions are in OpenCV camera space (X=right, Y=down,
Z=front); GT normals are in OpenGL world space, so we rotate them into
OpenCV camera space per frame before computing angular error.

Evaluation is restricted to mirror-region pixels (GT mask), same as our model.

Usage:
    conda run -n DAv3 python script/DSINE_eval.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --dsine_ckpt external/DSINE/projects/dsine/checkpoints/exp001_cvpr2024/dsine.pt \
        --ds1_root /shared/yl366/Mirror3D/3dmodels/output/ \
        --ds2_root /shared/yl366/Mirror3D/3dmodels/output_2/ \
        --save_dir eval_results/DSINE/ \
        --val_subset 50
"""

import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from torch.utils.data import DataLoader, Subset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, ".."))

DSINE_DIR = os.path.join(BASE_DIR, "..", "external", "DSINE")
sys.path.append(DSINE_DIR)
sys.path.append(os.path.join(DSINE_DIR, "projects", "dsine"))

from Model.Dataset import Mirror3DDataset
import utils.utils as dsine_utils
from utils.projection import intrins_from_fov
import projects.dsine.config as dsine_config
from models.dsine.v02 import DSINE_v02 as DSINE

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]
_normalize = T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)

_IMAGENET_MEAN_T = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
_IMAGENET_STD_T  = torch.tensor(_IMAGENET_STD).view(3, 1, 1)


def _set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _move_to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def load_dsine(ckpt_path: str, device: torch.device) -> DSINE:
    config_path = os.path.join(
        DSINE_DIR, "projects", "dsine",
        "experiments", "exp001_cvpr2024", "dsine.txt"
    )
    sys.argv = ["eval", config_path]
    args = dsine_config.get_args(test=True)
    args.ckpt_path = ckpt_path

    model = DSINE(args).to(device)
    model = dsine_utils.load_checkpoint(ckpt_path, model)
    model.eval()
    print(f"Loaded DSINE from: {ckpt_path}")
    return model


def load_scene_intrinsics(scene_name: str, raw_roots: dict,
                          target_h: int, target_w: int):
    """Load cam_K from raw Mirror3D HDF5, scaled to target resolution."""
    for root in raw_roots.values():
        frame_files = sorted(glob.glob(os.path.join(root, scene_name, "*.hdf5")))
        if not frame_files:
            continue
        try:
            with h5py.File(frame_files[0], "r") as h:
                cs = h["cam_states"][()]
                if isinstance(cs, bytes):
                    cs = cs.decode()
                import json as _json
                cs = _json.loads(cs)
                K = np.array(cs["cam_K"], dtype=np.float32)
                K[0, 0] *= target_w / 512.0
                K[0, 2] *= target_w / 512.0
                K[1, 1] *= target_h / 512.0
                K[1, 2] *= target_h / 512.0
                return K
        except Exception:
            pass
    return None


def _k_to_intrins_tensor(K: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert 3×3 cam_K numpy array to DSINE intrins tensor (1, 3, 3)."""
    return torch.from_numpy(K).float().unsqueeze(0).to(device)


def _unnorm_rgb(img_chw: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised CHW → [0, 1] CHW float."""
    mean = _IMAGENET_MEAN_T.to(img_chw)
    std  = _IMAGENET_STD_T.to(img_chw)
    return (img_chw * std + mean).clamp(0, 1)


def _dsine_to_gt_space(pred_n_3hw: torch.Tensor) -> torch.Tensor:
    """
    GT normals are in OpenGL camera space (X=right, Y=up, Z=backward), inward convention.
    DSINE predicts in OpenCV camera space (X=right, Y=down, Z=forward), outward convention.
    Convert: flip Y and Z (OpenCV→OpenGL), then negate (outward→inward).
    Net effect: multiply by [-1, 1, 1].
    """
    flip = torch.tensor([-1.0, 1.0, 1.0], device=pred_n_3hw.device).view(3, 1, 1)
    return pred_n_3hw * flip


def angular_error_deg(pred_3hw: np.ndarray, gt_3hw: np.ndarray,
                      mask_1hw: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = pred_3hw.astype(np.float32)
    g = gt_3hw.astype(np.float32)
    p = p / (np.linalg.norm(p, axis=0, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=0, keepdims=True) + eps)
    dot = np.clip((p * g).sum(axis=0, keepdims=True), -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    return np.where(mask_1hw > 0.5, ang, np.nan)  # (1, H, W)


def _scene_name(batch, fallback):
    for k in ("item_id", "scene_name", "scene_id", "name"):
        if k in batch:
            v = batch[k]
            return str(v[0] if isinstance(v, (list, tuple)) else v)
    return f"scene_{fallback:05d}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",   type=str, required=True)
    p.add_argument("--dsine_ckpt",  type=str,
                   default="external/DSINE/projects/dsine/checkpoints/exp001_cvpr2024/dsine.pt")
    p.add_argument("--ds1_root",    type=str,
                   default="/shared/yl366/Mirror3D/3dmodels/output/",
                   help="Raw Mirror3D root 1 for loading intrinsics")
    p.add_argument("--ds2_root",    type=str,
                   default="/shared/yl366/Mirror3D/3dmodels/output_2/",
                   help="Raw Mirror3D root 2 for loading intrinsics")
    p.add_argument("--save_dir",    type=str, default="eval_results/DSINE")
    p.add_argument("--split",       type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h",    type=int, default=504)
    p.add_argument("--target_w",    type=int, default=504)
    p.add_argument("--max_frames",  type=int, default=40)
    p.add_argument("--min_frames",  type=int, default=5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device",      type=str, default="cuda")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--val_subset",  type=int, default=0,
                   help="Limit to N scenes (0 = all)")
    p.add_argument("--fallback_fov", type=float, default=60.0,
                   help="FoV fallback if GT intrinsics cannot be loaded")
    args = p.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    raw_roots = {"ds1": args.ds1_root, "ds2": args.ds2_root}

    model = load_dsine(args.dsine_ckpt, device)

    ds = Mirror3DDataset(
        processed_dir=args.data_root,
        target_size=(args.target_h, args.target_w),
        is_train=(args.split == "train"),
        max_frames=args.max_frames,
        min_frames=args.min_frames,
    )
    if args.val_subset > 0:
        rng = np.random.RandomState(args.seed)
        idxs = sorted(rng.choice(len(ds), size=min(args.val_subset, len(ds)),
                                  replace=False).tolist())
        ds = Subset(ds, idxs)

    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False)

    fallback_intrins = intrins_from_fov(
        new_fov=args.fallback_fov, H=args.target_h, W=args.target_w, device=device
    ).unsqueeze(0)   # (1, 3, 3)

    all_errors  = []
    per_scene   = []
    n_fallback  = 0

    with torch.no_grad():
        for scene_idx, batch in enumerate(loader):
            batch  = _move_to_device(batch, device)
            rgb  = batch["rgb_frames"][0]    # (S, 3, H, W) ImageNet-normed
            gt_n = batch["gt_normals"][0]    # (S, 3, H, W) OpenGL camera space
            gt_m = batch["mask"][0]          # (S, 1, H, W)

            S, _, H, W = rgb.shape
            sname = _scene_name(batch, scene_idx)

            # Load GT intrinsics once per scene
            K = load_scene_intrinsics(sname, raw_roots, args.target_h, args.target_w)
            if K is not None:
                intrins_base = _k_to_intrins_tensor(K, device)   # (1, 3, 3)
            else:
                intrins_base = fallback_intrins
                n_fallback += 1
                print(f"  [warn] intrinsics not found for {sname}, using {args.fallback_fov}° FoV fallback")

            frame_errors = []

            for f in range(S):
                # ── Prepare image ──────────────────────────────────────────
                img_01 = _unnorm_rgb(rgb[f]).unsqueeze(0)        # (1, 3, H, W)

                # Pad to multiples of 32
                lrtb = dsine_utils.get_padding(H, W)
                img_padded = F.pad(img_01, lrtb, mode="constant", value=0.0)
                img_normed = _normalize(img_padded[0]).unsqueeze(0)  # (1, 3, H_pad, W_pad)

                # Shift cx, cy to account for left/top padding
                intrins = intrins_base.clone()
                intrins[:, 0, 2] += lrtb[0]   # left pad → cx shift
                intrins[:, 1, 2] += lrtb[2]   # top pad  → cy shift

                # ── DSINE forward ──────────────────────────────────────────
                pred_padded = model(img_normed, intrins=intrins)[-1]  # (1, 3, H_pad, W_pad)

                l, _, t, _ = lrtb
                pred_norm = pred_padded[:, :, t:t + H, l:l + W]      # (1, 3, H, W)
                # ── Convert DSINE (OpenCV cam) → OpenGL cam space (GT space) ──
                pred_converted = _dsine_to_gt_space(pred_norm[0])
                pred_np = pred_converted.cpu().numpy()  # (3, H, W)

                # GT is in OpenGL camera space — compare directly
                gt_np   = gt_n[f].cpu().numpy()
                mask_np = gt_m[f].cpu().numpy()

                # ── Angular error on mirror pixels ─────────────────────────
                ang = angular_error_deg(pred_np, gt_np, mask_np)  # (1, H, W)
                frame_errors.append(ang.reshape(-1))

            scene_ang = np.concatenate(frame_errors)
            mae  = float(np.nanmean(scene_ang))
            rmse = float(np.sqrt(np.nanmean(scene_ang ** 2)))
            all_errors.append(scene_ang)

            per_scene.append({"scene_name": sname, "scene_idx": scene_idx,
                               "num_frames": int(S),
                               "normal_mae_deg": mae, "normal_rmse_deg": rmse,
                               "gt_intrinsics": K is not None})
            print(f"[{scene_idx:04d}] {sname:25s} | S={S:2d}  mae={mae:.3f}°  rmse={rmse:.3f}°"
                  + (" [fallback K]" if K is None else ""))

    all_ang = np.concatenate(all_errors)
    summary = {
        "normal_mae_deg":  float(np.nanmean(all_ang)),
        "normal_rmse_deg": float(np.sqrt(np.nanmean(all_ang ** 2))),
        "n_scenes":        len(per_scene),
        "n_fallback_intrinsics": n_fallback,
    }

    with open(os.path.join(args.save_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.save_dir, "metrics_per_scene.json"), "w") as f:
        json.dump(per_scene, f, indent=2)

    print(f"\n{'='*50}")
    print(f"DSINE Evaluation  (mirror-region pixels only)")
    print(f"{'='*50}")
    print(f"  Normal MAE  : {summary['normal_mae_deg']:.3f}°")
    print(f"  Normal RMSE : {summary['normal_rmse_deg']:.3f}°")
    print(f"  Scenes      : {summary['n_scenes']}")
    if n_fallback:
        print(f"  Fallback K  : {n_fallback} scenes used {args.fallback_fov}° FoV")
    print(f"\nResults saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
