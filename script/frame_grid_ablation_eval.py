"""B.3 inference-time ablation: frame count × grid size sweep.

Evaluates a single checkpoint under every combination of
(num_frames, grid_size) without any retraining.

B.3.1  frame count  : 5 / 10 / 20 / 40   (grid_size fixed at 50)
B.3.2  grid size    : 25 / 50 / 75         (frame count fixed at 40)
Or run a full grid by passing both lists.

Usage:
    conda run -n DAv3 python script/frame_grid_ablation_eval.py \
        --ckpt ckpts/train_20260420_001458/epoch_040_E.pt \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir eval_results/frame_grid_ablation/ \
        --frame_counts 5 10 20 40 \
        --grid_sizes 50 \
        --val_subset 50
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, ".."))
sys.path.append(os.path.join(BASE_DIR, "..", "external", "Depth-Anything-3", "src"))

from Model.DA3 import DA3VisualEncoderWrapper
from Model.Dataset import Mirror3DDataset
from Model.model import WholeModel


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
    p = pred_nchw.astype(np.float32)
    g = gt_nchw.astype(np.float32)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    dot = np.clip(np.sum(p * g, axis=1, keepdims=True), -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    if mask_n1hw is not None:
        ang = np.where(mask_n1hw > 0.5, ang, np.nan)
    return ang  # (N, 1, H, W)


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


def make_loader(data_root, target_h, target_w, max_frames, min_frames,
                split, batch_size, num_workers, val_subset, seed):
    ds = Mirror3DDataset(
        processed_dir=data_root,
        target_size=(target_h, target_w),
        is_train=(split == "train"),
        max_frames=max_frames,
        min_frames=min_frames,
    )
    if val_subset > 0:
        rng = np.random.RandomState(seed)
        idxs = rng.choice(len(ds), size=min(val_subset, len(ds)), replace=False).tolist()
        idxs = sorted(idxs)
        ds = Subset(ds, idxs)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True, drop_last=False)


def evaluate_condition(model, loader, device, grid_size, amp=True, label=""):
    normal_errors_all = []
    mask_ious_all = []
    per_scene = []

    with torch.no_grad():
        for sample_idx, batch in enumerate(loader):
            batch = _move_to_device(batch, device)

            rgb  = batch["rgb_frames"]   # (B, S, 3, H, W)
            gt_n = batch["gt_normals"]   # (B, S, 3, H, W)
            gt_m = batch["mask"]         # (B, S, 1, H, W)
            pose = batch.get("pose", None)

            B, S, _, H, W = rgb.shape

            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                pred = model(
                    rgb,
                    grid_size=grid_size,
                    use_gt_camera=True,
                    gt_camera_params=pose,
                )

            pred_n  = pred["normal"].float()
            pred_mp = torch.sigmoid(pred["mask_logits"].float())

            pred_n_flat  = pred_n.view(B * S, 3, H, W)
            pred_mp_flat = pred_mp.view(B * S, 1, H, W)
            gt_n_flat    = F.normalize(gt_n.view(B * S, 3, H, W).float(), dim=1)
            gt_m_flat    = gt_m.view(B * S, 1, H, W).float()

            pred_n_np  = pred_n_flat.cpu().numpy()
            pred_mp_np = pred_mp_flat.cpu().numpy()
            gt_n_np    = gt_n_flat.cpu().numpy()
            gt_m_np    = gt_m_flat.cpu().numpy()

            ang  = angular_error_deg(pred_n_np, gt_n_np, gt_m_np)
            mae  = float(np.nanmean(ang))
            rmse = float(np.sqrt(np.nanmean(ang ** 2)))
            normal_errors_all.append(ang.reshape(-1))

            pred_bin = (pred_mp_np > 0.5).astype(np.float32)
            gt_bin   = (gt_m_np > 0.5).astype(np.float32)
            inter = (pred_bin * gt_bin).sum(axis=(1, 2, 3))
            union = (pred_bin + gt_bin - pred_bin * gt_bin).sum(axis=(1, 2, 3)) + 1e-6
            mask_ious_all.append(inter / union)

            scene_name = "unknown"
            for k in ("scene_name", "scene_id", "name"):
                if k in batch:
                    v = batch[k]
                    scene_name = str(v[0] if isinstance(v, (list, tuple)) else v)
                    break

            per_scene.append({
                "scene_name": scene_name,
                "num_frames": int(S),
                "grid_size": grid_size,
                "normal_mae_deg": mae,
                "normal_rmse_deg": rmse,
                "mask_iou": float(np.mean(inter / union)),
            })

            print(
                f"[{label}] [{sample_idx:04d}] {scene_name:20s} | "
                f"S={S:2d}  mae={mae:6.3f}°  rmse={rmse:6.3f}°"
            )

    all_ang = np.concatenate(normal_errors_all)
    all_iou = np.concatenate(mask_ious_all)
    return {
        "normal_mae_deg":  float(np.nanmean(all_ang)),
        "normal_rmse_deg": float(np.sqrt(np.nanmean(all_ang ** 2))),
        "mask_iou":        float(np.mean(all_iou)),
        "n_scenes":        len(per_scene),
    }, per_scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",         type=str, required=True)
    p.add_argument("--data_root",    type=str, required=True)
    p.add_argument("--save_dir",     type=str, default="eval_results/frame_grid_ablation")
    p.add_argument("--split",        type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h",     type=int, default=504)
    p.add_argument("--target_w",     type=int, default=504)
    p.add_argument("--batch_size",   type=int, default=1)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--device",       type=str, default="cuda")
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--disable_amp",  action="store_true")
    p.add_argument("--val_subset",   type=int, default=0,
                   help="Limit to first N scenes per condition (0 = all). "
                        "Scenes are sampled consistently across conditions.")
    p.add_argument("--frame_counts", type=int, nargs="+", default=[5, 10, 20, 40],
                   help="Frame counts to sweep (B.3.1)")
    p.add_argument("--grid_sizes",   type=int, nargs="+", default=[25, 50, 75],
                   help="Grid sizes to sweep (B.3.2)")
    args = p.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = load_model(args.ckpt, device)

    results = {}  # (frame_count, grid_size) -> summary
    all_per_scene = []

    for fc in args.frame_counts:
        for gs in args.grid_sizes:
            label = f"F{fc:02d}_G{gs:02d}"
            print(f"\n{'='*60}")
            print(f"Condition: frames={fc}  grid_size={gs}  [{label}]")
            print(f"{'='*60}")

            loader = make_loader(
                data_root=args.data_root,
                target_h=args.target_h,
                target_w=args.target_w,
                max_frames=fc,
                min_frames=min(fc, 5),
                split=args.split,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                val_subset=args.val_subset,
                seed=args.seed,
            )

            summary, per_scene = evaluate_condition(
                model=model,
                loader=loader,
                device=device,
                grid_size=gs,
                amp=not args.disable_amp,
                label=label,
            )
            results[(fc, gs)] = summary
            all_per_scene.extend(per_scene)

            cond_dir = os.path.join(args.save_dir, label)
            os.makedirs(cond_dir, exist_ok=True)
            with open(os.path.join(cond_dir, "metrics_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(cond_dir, "metrics_per_scene.json"), "w") as f:
                json.dump(per_scene, f, indent=2)

    # Save all results
    serialisable = {f"F{fc}_G{gs}": v for (fc, gs), v in results.items()}
    with open(os.path.join(args.save_dir, "all_results.json"), "w") as f:
        json.dump(serialisable, f, indent=2)
    with open(os.path.join(args.save_dir, "all_per_scene.json"), "w") as f:
        json.dump(all_per_scene, f, indent=2)

    # Summary table
    print(f"\n{'='*70}")
    print("FRAME COUNT × GRID SIZE ABLATION SUMMARY")
    print(f"{'='*70}")

    all_gs = sorted(set(gs for _, gs in results))
    all_fc = sorted(set(fc for fc, _ in results))

    # Table: rows = frame counts, cols = grid sizes
    col_w = 18
    header = f"{'frames \\ grid':<14}" + "".join(f"{'grid='+str(gs):>{col_w}}" for gs in all_gs)
    print(header)
    print("-" * len(header))
    for fc in all_fc:
        row = f"frames={fc:<6}  "
        for gs in all_gs:
            if (fc, gs) in results:
                mae = results[(fc, gs)]["normal_mae_deg"]
                row += f"{'  '+f'{mae:.3f}°':>{col_w}}"
            else:
                row += f"{'  —':>{col_w}}"
        print(row)

    print(f"\n(RMSE)")
    print("-" * len(header))
    for fc in all_fc:
        row = f"frames={fc:<6}  "
        for gs in all_gs:
            if (fc, gs) in results:
                rmse = results[(fc, gs)]["normal_rmse_deg"]
                row += f"{'  '+f'{rmse:.3f}°':>{col_w}}"
            else:
                row += f"{'  —':>{col_w}}"
        print(row)

    print(f"\nResults saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
