"""
Validate hypothesis: suppressing ray confidence on mirror regions improves camera pose.

Compares pose estimates against GT poses for each scene:
  (A) Original ray_conf  (unmodified)
  (B) Soft-suppressed    ray_conf *= (1 - suppress * mask)
  (C) Hard-masked        ray_conf *= (1 - mask)
  (D) Eroded soft        ray_conf *= (1 - suppress * erode(mask))
  (E) Eroded hard        ray_conf *= (1 - erode(mask))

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

from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.ray_utils import get_extrinsic_from_camray
from depth_anything_3.utils.geometry import affine_inverse, affine_inverse_np
from depth_anything_3.utils.pose_align import align_poses_umeyama

from Model.Dataset import Mirror3DDataset

def solve_ray_poses(ray, ray_conf, seed=42):
    """Ray-map based pose. Returns (B, S, 4, 4) c2w."""
    torch.manual_seed(seed)
    ray_H, ray_W = ray.shape[-3], ray.shape[-2]
    extr, _, _ = get_extrinsic_from_camray(ray, ray_conf, ray_H, ray_W)
    return affine_inverse(extr)


def solve_camdec_poses(output, net, H, W):
    """MLP cam_dec based pose from output of use_ray_pose=False forward. Returns (B, S, 4, 4) c2w or None."""
    if not hasattr(output, "extrinsics") or output.extrinsics is None:
        return None
    ext = output.extrinsics.float()  # (B, S, 3, 4) w2c from cam_dec MLP
    # Pad to 4×4 so affine_inverse and matmul work correctly
    B, S = ext.shape[:2]
    bottom = torch.tensor([0., 0., 0., 1.], device=ext.device).expand(B, S, 1, 4)
    ext4 = torch.cat([ext, bottom], dim=2)  # (B, S, 4, 4)
    return affine_inverse(ext4)


def umeyama_align(c2w_pred, c2w_gt):
    """
    Sim(3)-align predicted c2w trajectory to GT c2w using Umeyama.
    c2w_pred, c2w_gt: (S, 4, 4) torch tensors
    Returns aligned c2w_pred (S, 4, 4) torch tensor in GT coordinate frame.

    NOTE: Umeyama optimises camera *positions*, so near-planar trajectories
    (e.g. a camera circling a mirror) can cause a degenerate 180° rotation flip
    in the solved global orientation.  Prefer frame-0-relative errors for a
    reliable metric — see f0_relative() below.
    """
    ext_gt   = affine_inverse_np(c2w_gt.numpy().astype(np.float64))    # (S,4,4) w2c
    ext_pred = affine_inverse_np(c2w_pred.numpy().astype(np.float64))  # (S,4,4) w2c
    _, _, _, ext_aligned = align_poses_umeyama(ext_gt, ext_pred, return_aligned=True)
    c2w_aligned = affine_inverse_np(ext_aligned).astype(np.float32)    # (S,4,4) c2w
    return torch.from_numpy(c2w_aligned)


def f0_relative(c2w):
    """
    Express all poses relative to frame 0 (removes global frame ambiguity).
    c2w: (S, 4, 4)  Returns (S, 4, 4) with frame 0 = identity.
    """
    return torch.inverse(c2w[0:1]) @ c2w


def cam_centers(c2w):
    """Extract camera centers from c2w matrices. Returns (S, 3)."""
    return c2w[:, :3, 3]


def cam_forward(c2w):
    """Camera forward direction (z-axis of rotation). Returns (S, 3)."""
    return c2w[:, :3, 2]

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


def erode_mask(mask, kernel_size):
    """
    Morphological erosion of a float mask (B, S, H, W) via max-pool on inverted mask.
    kernel_size=0 returns the mask unchanged.
    """
    if kernel_size <= 0:
        return mask
    B, S, H, W = mask.shape
    m = mask.view(B * S, 1, H, W)
    pad = kernel_size // 2
    eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=kernel_size, stride=1, padding=pad)
    return eroded.view(B, S, H, W)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",  default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--save_dir",   default="/home/yl366/Weingartenmap_patch/pose_vis")
    parser.add_argument("--num_frames", type=int, default=20)
    parser.add_argument("--scene_idx",  type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=10)
    parser.add_argument("--suppress",     type=float, default=0.5,
                        help="Mirror suppression factor in [0,1]. "
                             "1.0=zero out mirror conf, 0.5=halve it, 0.0=no change.")
    parser.add_argument("--erode_kernel", type=int, default=15,
                        help="Erosion kernel size (pixels at ray resolution). 0=no erosion.")
    parser.add_argument("--device",       default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    # ── Load DA3 net (backbone + DualDPT head) ───────────────────────────────
    print("Loading DA3-Large...")
    da3_wrapper = DepthAnything3.from_pretrained("depth-anything/da3-large").to(device).eval()
    net = da3_wrapper.model
    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset = Mirror3DDataset(
        args.data_root, target_size=(504, 504), is_train=False,
        min_frames=args.num_frames, max_frames=args.num_frames,
    )  
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    # Umeyama-aligned absolute errors (unreliable on near-planar trajectories)
    rot_errs_orig        = []
    rot_errs_soft        = []
    rot_errs_hard        = []
    rot_errs_eroded_soft = []
    rot_errs_eroded_hard = []
    rot_errs_dec         = []

    tr_errs_orig        = []
    tr_errs_soft        = []
    tr_errs_hard        = []
    tr_errs_eroded_soft = []
    tr_errs_eroded_hard = []
    tr_errs_dec         = []

    # Frame-0-relative errors (reliable metric for relative pose quality)
    f0_rot_errs_orig = []
    f0_rot_errs_dec  = []
    f0_tr_errs_orig  = []
    f0_tr_errs_dec   = []


    mirror_fracs    = []   # fraction of image that is mirror, per scene

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_scenes:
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
                output = net(rgb, use_ray_pose=True)

            ray      = output.ray.float()       # (1, S, ray_H, ray_W, 7)
            ray_conf = output.ray_conf.float()  # (1, S, ray_H, ray_W)

            ray_H, ray_W = ray.shape[-3], ray.shape[-2]
            print(f"  ray map: {ray_H}×{ray_W}")

            # Downsample mask to ray resolution; (1, S, ray_H, ray_W) matches ray_conf
            mask_ds = F.interpolate(
                mask.float(), size=(ray_H, ray_W), mode="bilinear", align_corners=False
            )  # (1, S, ray_H, ray_W)

            mask_eroded = erode_mask(mask_ds, args.erode_kernel)

            conf_soft        = ray_conf * (1.0 - args.suppress * mask_ds)     # soft suppress
            conf_hard        = ray_conf * (1.0 - mask_ds)                      # full zero-out
            conf_eroded_soft = ray_conf * (1.0 - args.suppress * mask_eroded)  # eroded soft
            conf_eroded_hard = ray_conf * (1.0 - mask_eroded)                  # eroded hard

            poses_orig        = solve_ray_poses(ray, ray_conf)
            poses_soft        = solve_ray_poses(ray, conf_soft)
            poses_hard        = solve_ray_poses(ray, conf_hard)
            poses_eroded_soft = solve_ray_poses(ray, conf_eroded_soft)
            poses_eroded_hard = solve_ray_poses(ray, conf_eroded_hard)

            # cam_dec pose: second forward pass without ray pose
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output_cd = net(rgb, use_ray_pose=False)
            poses_camdec = solve_camdec_poses(output_cd, net, H, W)

            print(poses_orig.shape, poses_soft.shape, poses_hard.shape,
                  poses_eroded_soft.shape, poses_eroded_hard.shape,
                  poses_camdec.shape if poses_camdec is not None else None)

            gt_c2w          = pose_gt[0].cpu()                           # (S, 4, 4)
            orig_rel        = umeyama_align(poses_orig[0].cpu(),        gt_c2w)
            soft_rel        = umeyama_align(poses_soft[0].cpu(),        gt_c2w)
            hard_rel        = umeyama_align(poses_hard[0].cpu(),        gt_c2w)
            eroded_soft_rel = umeyama_align(poses_eroded_soft[0].cpu(), gt_c2w)
            eroded_hard_rel = umeyama_align(poses_eroded_hard[0].cpu(), gt_c2w)
            camdec_rel      = umeyama_align(poses_camdec[0].cpu(), gt_c2w) if poses_camdec is not None else None
            gt_rel          = gt_c2w

            # c_gt     = cam_centers(gt_rel).numpy()
            # c_orig   = cam_centers(orig_rel).numpy()
            # c_soft   = cam_centers(soft_rel).numpy()
            # c_hard   = cam_centers(hard_rel).numpy()
            # c_camdec = cam_centers(camdec_rel).numpy() if camdec_rel is not None else None

            # fwd_gt     = cam_forward(gt_rel).numpy()
            # fwd_orig   = cam_forward(orig_rel).numpy()
            # fwd_soft   = cam_forward(soft_rel).numpy()
            # fwd_hard   = cam_forward(hard_rel).numpy()
            # fwd_camdec = cam_forward(camdec_rel).numpy() if camdec_rel is not None else None


            # ── Compute per-frame errors (skip frame 0 — it's identity) ─────
            gt_R = gt_rel[1:, :3, :3]
            gt_t = gt_rel[1:, :3, 3]

            def rerr(rel): return rotation_error_deg(rel[1:, :3, :3], gt_R).mean().item()
            def terr(rel): return translation_error(rel[1:, :3, 3],   gt_t).mean().item()

            re_orig        = rerr(orig_rel)
            re_soft        = rerr(soft_rel)
            re_hard        = rerr(hard_rel)
            re_eroded_soft = rerr(eroded_soft_rel)
            re_eroded_hard = rerr(eroded_hard_rel)
            re_camdec      = rerr(camdec_rel) if camdec_rel is not None else float("nan")

            te_orig        = terr(orig_rel)
            te_soft        = terr(soft_rel)
            te_hard        = terr(hard_rel)
            te_eroded_soft = terr(eroded_soft_rel)
            te_eroded_hard = terr(eroded_hard_rel)
            te_camdec      = terr(camdec_rel) if camdec_rel is not None else float("nan")

            rot_errs_orig.append(re_orig)
            rot_errs_soft.append(re_soft)
            rot_errs_hard.append(re_hard)
            rot_errs_eroded_soft.append(re_eroded_soft)
            rot_errs_eroded_hard.append(re_eroded_hard)
            rot_errs_dec.append(re_camdec)

            tr_errs_orig.append(te_orig)
            tr_errs_soft.append(te_soft)
            tr_errs_hard.append(te_hard)
            tr_errs_eroded_soft.append(te_eroded_soft)
            tr_errs_eroded_hard.append(te_eroded_hard)
            tr_errs_dec.append(te_camdec)

            # ── Frame-0-relative errors (reliable: no global alignment needed) ─
            gt_f0  = f0_relative(gt_c2w)
            pr_f0  = f0_relative(poses_orig[0].cpu())
            cd_f0  = f0_relative(poses_camdec[0].cpu()) if poses_camdec is not None else None

            f0_gt_R = gt_f0[1:, :3, :3]
            f0_gt_t = gt_f0[1:, :3, 3]

            f0_re_orig  = rotation_error_deg(pr_f0[1:, :3, :3], f0_gt_R).mean().item()
            f0_te_orig  = translation_error(pr_f0[1:, :3, 3],   f0_gt_t).mean().item()
            f0_re_dec   = rotation_error_deg(cd_f0[1:, :3, :3], f0_gt_R).mean().item() if cd_f0 is not None else float("nan")
            f0_te_dec   = translation_error(cd_f0[1:, :3, 3],   f0_gt_t).mean().item() if cd_f0 is not None else float("nan")

            f0_rot_errs_orig.append(f0_re_orig)
            f0_rot_errs_dec.append(f0_re_dec)
            f0_tr_errs_orig.append(f0_te_orig)
            f0_tr_errs_dec.append(f0_te_dec)

            print(
                f"[{idx+1:2d}/{args.num_scenes}] {scene_id:<20s} mirror={mirror_frac:.2f}\n"
                f"  [umeyama]  rot  orig={re_orig:6.2f}° soft={re_soft:6.2f}° hard={re_hard:6.2f}°"
                f" eroded_soft={re_eroded_soft:6.2f}° eroded_hard={re_eroded_hard:6.2f}°"
                f" cam_dec={re_camdec:6.2f}°\n"
                f"  [umeyama]  trans orig={te_orig:.4f} soft={te_soft:.4f} hard={te_hard:.4f}"
                f" eroded_soft={te_eroded_soft:.4f} eroded_hard={te_eroded_hard:.4f}"
                f" cam_dec={te_camdec:.4f}\n"
                f"  [f0-rel]   rot  orig={f0_re_orig:6.2f}° cam_dec={f0_re_dec:6.2f}°  "
                f"trans orig={f0_te_orig:.4f} cam_dec={f0_te_dec:.4f}"
            )

    # ── Summary ──────────────────────────────────────────────────────────────
    ro  = np.array(rot_errs_orig)
    rs  = np.array(rot_errs_soft)
    rh  = np.array(rot_errs_hard)
    res = np.array(rot_errs_eroded_soft)
    reh = np.array(rot_errs_eroded_hard)
    rd  = np.array(rot_errs_dec)
    to  = np.array(tr_errs_orig)
    ts  = np.array(tr_errs_soft)
    th  = np.array(tr_errs_hard)
    tes = np.array(tr_errs_eroded_soft)
    teh = np.array(tr_errs_eroded_hard)
    td  = np.array(tr_errs_dec)

    hdr = f"{'':28s}  {'Orig':>7s}  {'Soft':>7s}  {'Hard':>7s}  {'ErSoft':>8s}  {'ErHard':>8s}  {'CamDec':>8s}"
    sep = "=" * len(hdr)
    print(f"\n{sep}")
    print(hdr)
    print(sep)
    def row(label, vals):
        return f"  {label:<26s}  " + "  ".join(f"{v:>8.3f}" for v in vals)
    print(row("Mean rot error (°):",    [ro.mean(),        rs.mean(),        rh.mean(),        res.mean(),        reh.mean(),        rd.mean()]))
    print(row("Median rot error (°):",  [np.median(ro),    np.median(rs),    np.median(rh),    np.median(res),    np.median(reh),    np.median(rd)]))
    print(row("Mean trans error:",       [to.mean(),        ts.mean(),        th.mean(),        tes.mean(),        teh.mean(),        td.mean()]))
    print(row("Median trans error:",     [np.median(to),    np.median(ts),    np.median(th),    np.median(tes),    np.median(teh),    np.median(td)]))
    print(sep)
    print(f"  (erode kernel = {args.erode_kernel}px at ray resolution, suppress = {args.suppress})")
    print(f"  NOTE: Umeyama errors are ~178° due to trajectory degeneracy — use f0-relative below.")

    # ── Frame-0-relative summary (reliable metric) ───────────────────────────
    f0ro = np.array(f0_rot_errs_orig)
    f0rd = np.array(f0_rot_errs_dec)
    f0to = np.array(f0_tr_errs_orig)
    f0td = np.array(f0_tr_errs_dec)

    hdr2 = f"  FRAME-0-RELATIVE (no global alignment)   {'RayOrig':>10s}  {'CamDec':>10s}"
    print(f"\n{hdr2}")
    print(f"  {'Mean rot error (°):':<40s}  {f0ro.mean():10.3f}  {f0rd.mean():10.3f}")
    print(f"  {'Median rot error (°):':<40s}  {np.median(f0ro):10.3f}  {np.median(f0rd):10.3f}")
    print(f"  {'Mean trans error:':<40s}  {f0to.mean():10.4f}  {f0td.mean():10.4f}")
    print(f"  {'Median trans error:':<40s}  {np.median(f0to):10.4f}  {np.median(f0td):10.4f}")




    # print("\n" + "="*70)
    # print(f"{'':30s}  {'Original':>12s}  {'Mirror-masked':>14s}  {'Δ (orig-masked)':>16s}")
    # print(f"  Mean rotation error (°):     {ro.mean():12.3f}  {rm.mean():14.3f}  {ro.mean()-rm.mean():+16.3f}")
    # print(f"  Median rotation error (°):   {np.median(ro):12.3f}  {np.median(rm):14.3f}  {np.median(ro)-np.median(rm):+16.3f}")
    # print(f"  Mean translation error:      {to.mean():12.4f}  {tm.mean():14.4f}  {to.mean()-tm.mean():+16.4f}")
    # print(f"  Median translation error:    {np.median(to):12.4f}  {np.median(tm):14.4f}  {np.median(to)-np.median(tm):+16.4f}")
    # print()

    # Per-quartile by mirror fraction (low / high mirror coverage)
    # thresh = np.median(mf)
    # for label, sel in [("Low mirror  (<median)", mf < thresh), ("High mirror (≥median)", mf >= thresh)]:
    #     if sel.sum() == 0:
    #         continue
    #     print(f"  {label} (n={sel.sum()}, mirror={mf[sel].mean():.2f}):")
    #     print(f"    rot  orig={ro[sel].mean():.2f}°  masked={rm[sel].mean():.2f}°  Δ={ro[sel].mean()-rm[sel].mean():+.2f}°")
    #     print(f"    trans orig={to[sel].mean():.4f}  masked={tm[sel].mean():.4f}  Δ={to[sel].mean()-tm[sel].mean():+.4f}")
    # print("="*70)

    # # Hypothesis verdict
    # rot_improved  = (rm < ro).sum()
    # trans_improved = (tm < to).sum()
    # n = len(ro)
    # print(f"\nHypothesis check (mirror suppression helps):")
    # print(f"  Rotation improved:    {rot_improved}/{n} scenes ({100*rot_improved/n:.0f}%)")
    # print(f"  Translation improved: {trans_improved}/{n} scenes ({100*trans_improved/n:.0f}%)")


if __name__ == "__main__":
    main()
