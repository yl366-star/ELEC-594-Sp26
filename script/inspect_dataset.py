"""
Dataset diagnostic script.
Checks: normal validity, normal convention, pose sanity, track grid coverage, mask ratio.

Usage:
    python script/inspect_dataset.py --data_root /path/to/processed_dataset_merged/ --n_scenes 50
"""

import os, sys, glob, json, random, argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)


# ── helpers ──────────────────────────────────────────────────────────────────

def load_scene_frames(h5_path, n_frames=5):
    """Return list of dicts with raw numpy arrays for n_frames evenly-spaced frames."""
    frames = []
    with h5py.File(h5_path, "r") as f:
        keys = sorted([k for k in f.keys() if k.startswith("frame_")],
                      key=lambda x: int(x.split("_")[1]))
        keys = [k for k in keys if int(k.split("_")[1]) != 35]  # skip known bad frame
        if not keys:
            return frames
        step = max(1, len(keys) // n_frames)
        chosen = keys[::step][:n_frames]
        for k in chosen:
            g = f[k]
            frames.append({
                "rgb":    g["colors"][:].astype(np.float32) / 255.0,   # (H,W,3)
                "mask":   g["mask"][:].astype(np.float32),              # (H,W)
                "normal": g["normals"][:].astype(np.float32),           # (H,W,3)
                "pose":   g["cam2world"][:].astype(np.float64),         # (4,4)
                "key":    k,
            })
    return frames


def check_normals(normal_hw3, mask_hw):
    """Return dict of per-frame normal statistics."""
    n = normal_hw3
    m = mask_hw.astype(bool)
    norms = np.linalg.norm(n, axis=-1)                      # (H,W)

    has_nan   = np.isnan(n).any()
    has_inf   = np.isinf(n).any()

    inside_norms = norms[m] if m.any() else np.array([])
    # fraction of mask pixels with nearly unit normals
    unit_frac = (np.abs(inside_norms - 1.0) < 0.01).mean() if inside_norms.size else float("nan")
    # z-component sign (negative = pointing toward camera in OpenCV convention)
    nz_inside = n[m, 2] if m.any() else np.array([])
    nz_neg_frac = (nz_inside < 0).mean() if nz_inside.size else float("nan")  # expect ~1.0 if camera-space

    return {
        "has_nan":      has_nan,
        "has_inf":      has_inf,
        "unit_frac":    float(unit_frac),      # fraction of mask pixels with |n|≈1
        "nz_neg_frac":  float(nz_neg_frac),   # fraction with n_z < 0 (camera-space indicator)
        "mean_nz":      float(nz_inside.mean()) if nz_inside.size else float("nan"),
    }


def check_pose(pose_4x4):
    """Check that pose is a valid SE(3) matrix."""
    R = pose_4x4[:3, :3]
    RtR = R.T @ R
    ortho_err = np.abs(RtR - np.eye(3)).max()
    det = np.linalg.det(R)
    return {
        "ortho_err": float(ortho_err),   # should be < 1e-5
        "det_R":     float(det),         # should be +1.0
    }


def track_grid_coverage(mask_hw, grid_size=50):
    """
    Simulate VGGT's query point grid and check what fraction lands on the mirror mask.
    Points are at cell centres: (i+0.5)*H/grid, (j+0.5)*W/grid.
    """
    H, W = mask_hw.shape
    ys = (np.arange(grid_size) + 0.5) * (H / grid_size)
    xs = (np.arange(grid_size) + 0.5) * (W / grid_size)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")   # (grid, grid)
    yi = np.clip(yy.astype(int), 0, H - 1)
    xi = np.clip(xx.astype(int), 0, W - 1)
    on_mirror = mask_hw[yi, xi].astype(bool)
    return float(on_mirror.mean())   # fraction of grid points on mirror


def mask_ratio(mask_hw):
    return float(mask_hw.astype(bool).mean())


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
                        default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--n_scenes",  type=int, default=50,
                        help="Number of scenes to sample")
    parser.add_argument("--n_frames",  type=int, default=5,
                        help="Frames per scene to inspect")
    parser.add_argument("--grid_size", type=int, default=50,
                        help="VGGT query grid size")
    parser.add_argument("--out",       type=str, default="dataset_inspection.png")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # ── find all HDF5 files ──
    all_h5 = glob.glob(os.path.join(args.data_root, "*_packed.hdf5"))
    if not all_h5:
        print(f"[ERROR] No *_packed.hdf5 files found in {args.data_root}")
        return
    chosen = random.sample(all_h5, min(args.n_scenes, len(all_h5)))
    print(f"Inspecting {len(chosen)} scenes, {args.n_frames} frames each ...\n")

    # ── per-frame accumulators ──
    records = []
    empty_mask_scenes = []
    bad_pose_scenes   = []
    nan_normal_scenes = []

    for h5_path in chosen:
        scene_name = os.path.basename(h5_path)
        frames = load_scene_frames(h5_path, n_frames=args.n_frames)
        if not frames:
            print(f"  [WARN] no frames: {scene_name}")
            continue

        scene_mask_ratios   = []
        scene_track_covs    = []
        scene_unit_fracs    = []
        scene_nz_neg_fracs  = []
        scene_ortho_errs    = []
        scene_det_Rs        = []

        for fr in frames:
            mr  = mask_ratio(fr["mask"])
            tc  = track_grid_coverage(fr["mask"], grid_size=args.grid_size)
            ns  = check_normals(fr["normal"], fr["mask"])
            ps  = check_pose(fr["pose"])

            scene_mask_ratios.append(mr)
            scene_track_covs.append(tc)
            scene_unit_fracs.append(ns["unit_frac"])
            scene_nz_neg_fracs.append(ns["nz_neg_frac"])
            scene_ortho_errs.append(ps["ortho_err"])
            scene_det_Rs.append(ps["det_R"])

            if ns["has_nan"] or ns["has_inf"]:
                nan_normal_scenes.append(scene_name)
            if ps["ortho_err"] > 1e-4 or abs(ps["det_R"] - 1.0) > 1e-4:
                bad_pose_scenes.append(f"{scene_name}/{fr['key']}")

        mean_mr = np.mean(scene_mask_ratios)
        mean_tc = np.mean(scene_track_covs)
        if mean_mr < 0.01:
            empty_mask_scenes.append(scene_name)

        records.append({
            "scene":         scene_name,
            "mask_ratio":    np.mean(scene_mask_ratios),
            "track_cov":     np.mean(scene_track_covs),
            "unit_frac":     np.nanmean(scene_unit_fracs),
            "nz_neg_frac":   np.nanmean(scene_nz_neg_fracs),
            "ortho_err":     np.max(scene_ortho_errs),
            "det_R":         np.mean(scene_det_Rs),
        })

    if not records:
        print("[ERROR] No records collected.")
        return

    # ── aggregate stats ──
    mask_ratios   = [r["mask_ratio"]  for r in records]
    track_covs    = [r["track_cov"]   for r in records]
    unit_fracs    = [r["unit_frac"]   for r in records]
    nz_neg_fracs  = [r["nz_neg_frac"] for r in records]
    ortho_errs    = [r["ortho_err"]   for r in records]
    det_Rs        = [r["det_R"]       for r in records]

    print("=" * 60)
    print(f"  Scenes inspected : {len(records)}")
    print()
    print("── Mask ratio (mirror px / total px) ──")
    print(f"  mean={np.mean(mask_ratios):.3f}  median={np.median(mask_ratios):.3f}"
          f"  min={np.min(mask_ratios):.3f}  max={np.max(mask_ratios):.3f}")
    print(f"  scenes with mask_ratio < 1% : {len(empty_mask_scenes)}")
    if empty_mask_scenes:
        for s in empty_mask_scenes[:5]:
            print(f"    {s}")

    print()
    print(f"── Track grid coverage (grid={args.grid_size}x{args.grid_size} → mirror) ──")
    print(f"  mean={np.mean(track_covs):.3f}  median={np.median(track_covs):.3f}"
          f"  min={np.min(track_covs):.3f}  max={np.max(track_covs):.3f}")
    print(f"  scenes with <5% coverage : {sum(c < 0.05 for c in track_covs)}")

    print()
    print("── Normal validity (inside mask) ──")
    print(f"  unit-norm fraction  mean={np.nanmean(unit_fracs):.3f}"
          f"  min={np.nanmin(unit_fracs):.3f}  (expect ≈1.0)")
    print(f"  nz<0 fraction       mean={np.nanmean(nz_neg_fracs):.3f}"
          f"  (≈1.0 = camera-space, ≈0.0 = world-space, mixed = problem)")
    print(f"  scenes with NaN/Inf normals : {len(set(nan_normal_scenes))}")

    print()
    print("── Pose sanity ──")
    print(f"  ortho error   mean={np.mean(ortho_errs):.2e}  max={np.max(ortho_errs):.2e}"
          f"  (expect < 1e-5)")
    print(f"  det(R)        mean={np.mean(det_Rs):.6f}  min={np.min(det_Rs):.6f}"
          f"  (expect +1.0)")
    if bad_pose_scenes:
        print(f"  BAD poses ({len(bad_pose_scenes)}):")
        for s in bad_pose_scenes[:5]:
            print(f"    {s}")

    print("=" * 60)

    # ── plots ──
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"Dataset inspection  ({len(records)} scenes)", fontsize=13)

    def hist(ax, data, title, xlabel, color="steelblue", vline=None):
        ax.hist(data, bins=30, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("scenes")
        if vline is not None:
            ax.axvline(vline, color="red", linestyle="--", linewidth=1.2)

    hist(axes[0, 0], mask_ratios,   "Mask ratio",             "mirror px / total px")
    hist(axes[0, 1], track_covs,    "Track grid coverage",    "fraction of grid pts on mirror",
         vline=0.05)
    hist(axes[0, 2], unit_fracs,    "Normal unit-norm frac",  "fraction of mask px with |n|≈1",
         color="seagreen", vline=0.99)
    hist(axes[1, 0], nz_neg_fracs,  "n_z < 0 fraction",
         "fraction of mask px with n_z<0\n(~1=cam-space, ~0=world-space)",
         color="darkorange")
    hist(axes[1, 1], ortho_errs,    "Pose ortho error",       "max|R^T R - I|",
         color="tomato")
    hist(axes[1, 2], det_Rs,        "det(R)",                 "determinant of rotation",
         color="mediumpurple", vline=1.0)

    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    print(f"\nPlot saved → {args.out}")


if __name__ == "__main__":
    main()
