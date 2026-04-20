"""
Validate hypothesis: suppressing ray confidence on mirror regions improves camera pose.

Compares two pose estimates against GT poses for each scene:
  (A) Original ray_conf  (unmodified)
  (B) Mirror-suppressed  ray_conf *= (1 - mirror_mask)

Usage:
    CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 python script/validate_ray_pose.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --num_samples 20 --num_frames 10
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "external/Depth-Anything-3/src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY
from depth_anything_3.utils.ray_utils import get_extrinsic_from_camray
from depth_anything_3.utils.geometry import affine_inverse

from Model.Dataset import Mirror3DDataset


def rotation_error_deg(R_pred, R_gt):
    """
    R_pred, R_gt: (..., 3, 3)  both c2w rotation matrices.
    Returns angular error in degrees (...).
    """
    R_rel = R_pred.transpose(-1, -2) @ R_gt
    cos = ((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]) - 1) / 2
    cos = cos.clamp(-1, 1)
    return torch.acos(cos).rad2deg()


def translation_error(t_pred, t_gt):
    """L2 distance between translations (..., 3). Returns (...)."""
    return (t_pred - t_gt).norm(dim=-1)


def align_to_first_frame(extrinsics):
    """
    Normalize poses so frame-0 is identity (removes global frame ambiguity).
    extrinsics: (B, S, 4, 4)  c2w
    Returns:    (B, S, 4, 4)  c2w, frame-0 aligned
    """
    ref = extrinsics[:, 0:1]                       # (B, 1, 4, 4)
    ref_inv = affine_inverse(ref)                   # w2c of frame 0
    return ref_inv @ extrinsics                     # relative c2w


def solve_poses(ray, ray_conf):
    """
    Solve camera poses from ray map + confidence. Returns (B, S, 4, 4) c2w.
    ray:      (B, S, ray_H, ray_W, 6)  channels-last
    ray_conf: (B, S, ray_H, ray_W)     no channel dim
    get_extrinsic_from_camray expects (ray_H, ray_W) as last two positional args.
    """
    ray_H, ray_W = ray.shape[-3], ray.shape[-2]
    extr, _, _ = get_extrinsic_from_camray(ray, ray_conf, ray_H, ray_W)
    return affine_inverse(extr)                     # w2c → c2w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--num_frames",  type=int, default=10)
    parser.add_argument("--device",      default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    # ── Load DA3 net (backbone + DualDPT head) ───────────────────────────────
    print("Loading DA3-Large...")
    config = load_config(MODEL_REGISTRY["da3-large"])
    net = create_object(config).to(device).eval()
    print("Loaded.")

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset = Mirror3DDataset(
        args.data_root,
        target_size=(336, 336),
        is_train=False,
        min_frames=args.num_frames,
        max_frames=args.num_frames,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    rot_errs_orig   = []   # per-frame rotation errors, original conf
    rot_errs_masked = []
    tr_errs_orig    = []
    tr_errs_masked  = []
    mirror_fracs    = []   # fraction of image that is mirror, per scene

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_samples:
                break

            scene_id = batch["item_id"][0]
            rgb  = batch["rgb_frames"].to(device)   # (1, S, 3, H, W)
            mask = batch["mask"].to(device)          # (1, S, H, W)  GT binary mask
            pose_gt = batch["pose"].to(device)       # (1, S, 4, 4)  GT cam2world

            B, S, _, H, W = rgb.shape
            mirror_frac = mask.mean().item()
            mirror_fracs.append(mirror_frac)

            # ── Run backbone + DualDPT head (no pose solving yet) ───────────
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feats, _ = net.backbone(rgb)
                output   = net._process_depth_head(feats, H, W)

            ray      = output.ray.float()       # (1, S, ray_H, ray_W, 6)  channels-last
            ray_conf = output.ray_conf.float()  # (1, S, ray_H, ray_W)

            # ── (A) Solve with original confidence ───────────────────────────
            poses_orig = solve_poses(ray, ray_conf)     # (1, S, 4, 4) c2w

            # ── (B) Suppress mirror regions in confidence ────────────────────
            # ray map is at 192×192, NOT image resolution — downsample mask to match
            ray_H, ray_W = ray.shape[-3], ray.shape[-2]
            mask_ds = F.interpolate(
                mask.float(),            # (1, S, H, W) treated as (B, C, H, W)
                size=(ray_H, ray_W),
                mode="bilinear",
                align_corners=False,
            )                            # (1, S, ray_H, ray_W)
            ray_conf_masked = ray_conf * (1.0 - mask_ds)
            poses_masked = solve_poses(ray, ray_conf_masked)

            # ── Align both to frame-0 to remove global ambiguity ────────────
            poses_orig_rel   = align_to_first_frame(poses_orig)
            poses_masked_rel = align_to_first_frame(poses_masked)
            poses_gt_rel     = align_to_first_frame(pose_gt)

            # ── Compute per-frame errors (skip frame 0 — it's identity) ─────
            R_orig   = poses_orig_rel[0, 1:, :3, :3]     # (S-1, 3, 3)
            R_masked = poses_masked_rel[0, 1:, :3, :3]
            R_gt     = poses_gt_rel[0, 1:, :3, :3]

            t_orig   = poses_orig_rel[0, 1:, :3, 3]
            t_masked = poses_masked_rel[0, 1:, :3, 3]
            t_gt     = poses_gt_rel[0, 1:, :3, 3]

            re_orig   = rotation_error_deg(R_orig,   R_gt).mean().item()
            re_masked = rotation_error_deg(R_masked, R_gt).mean().item()
            te_orig   = translation_error(t_orig,    t_gt).mean().item()
            te_masked = translation_error(t_masked,  t_gt).mean().item()

            rot_errs_orig.append(re_orig)
            rot_errs_masked.append(re_masked)
            tr_errs_orig.append(te_orig)
            tr_errs_masked.append(te_masked)

            delta_r = re_orig - re_masked
            delta_t = te_orig - te_masked
            print(
                f"[{idx+1:2d}/{args.num_samples}] {scene_id:<20s} "
                f"mirror={mirror_frac:.2f}  "
                f"rot  orig={re_orig:6.2f}° masked={re_masked:6.2f}° Δ={delta_r:+.2f}°  "
                f"trans orig={te_orig:.4f} masked={te_masked:.4f} Δ={delta_t:+.4f}"
            )

    # ── Summary ──────────────────────────────────────────────────────────────
    ro = np.array(rot_errs_orig);   rm = np.array(rot_errs_masked)
    to = np.array(tr_errs_orig);    tm = np.array(tr_errs_masked)
    mf = np.array(mirror_fracs)

    print("\n" + "="*70)
    print(f"{'':30s}  {'Original':>12s}  {'Mirror-masked':>14s}  {'Δ (orig-masked)':>16s}")
    print(f"  Mean rotation error (°):     {ro.mean():12.3f}  {rm.mean():14.3f}  {ro.mean()-rm.mean():+16.3f}")
    print(f"  Median rotation error (°):   {np.median(ro):12.3f}  {np.median(rm):14.3f}  {np.median(ro)-np.median(rm):+16.3f}")
    print(f"  Mean translation error:      {to.mean():12.4f}  {tm.mean():14.4f}  {to.mean()-tm.mean():+16.4f}")
    print(f"  Median translation error:    {np.median(to):12.4f}  {np.median(tm):14.4f}  {np.median(to)-np.median(tm):+16.4f}")
    print()

    # Per-quartile by mirror fraction (low / high mirror coverage)
    thresh = np.median(mf)
    for label, sel in [("Low mirror  (<median)", mf < thresh), ("High mirror (≥median)", mf >= thresh)]:
        if sel.sum() == 0:
            continue
        print(f"  {label} (n={sel.sum()}, mirror={mf[sel].mean():.2f}):")
        print(f"    rot  orig={ro[sel].mean():.2f}°  masked={rm[sel].mean():.2f}°  Δ={ro[sel].mean()-rm[sel].mean():+.2f}°")
        print(f"    trans orig={to[sel].mean():.4f}  masked={tm[sel].mean():.4f}  Δ={to[sel].mean()-tm[sel].mean():+.4f}")
    print("="*70)

    # Hypothesis verdict
    rot_improved  = (rm < ro).sum()
    trans_improved = (tm < to).sum()
    n = len(ro)
    print(f"\nHypothesis check (mirror suppression helps):")
    print(f"  Rotation improved:    {rot_improved}/{n} scenes ({100*rot_improved/n:.0f}%)")
    print(f"  Translation improved: {trans_improved}/{n} scenes ({100*trans_improved/n:.0f}%)")


if __name__ == "__main__":
    main()
