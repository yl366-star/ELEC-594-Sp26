"""
Debug evaluation script.

Demonstrates:
  1. F.normalize(dim=1) bug in model.py — prints pre/post normal shapes and magnitudes.
  2. Physics-loss zero issue — shows track positions on the mirror mask and flow magnitudes.
  3. Visual comparison of predicted vs GT normals.

Usage:
    CUDA_VISIBLE_DEVICES=2 python script/debug_eval.py \
        --ckpt /home/yl366/Weingartenmap_patch/ckpts/train_20260419_014751/best.pt \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir /home/yl366/Weingartenmap_patch/debug_eval_out \
        --num_samples 3
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "external/vggt"))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch.utils.data import DataLoader

from Model.model import WholeModel
from Model.VGGT import VGGTVisualEncoderWrapper
from Model.Dataset import Mirror3DDataset
from vggt.models.vggt import VGGT


# ─────────────────────────────────────────────────────────────────────────────
# Patched forward that prints shape/magnitude diagnostics
# ─────────────────────────────────────────────────────────────────────────────

_DIAG_PRINTED = False   # print once per run

def _patched_forward(self, x, grid_size=20, use_gt_camera=False, gt_camera_params=None):
    """WholeModel.forward with extra diagnostics injected before the F.normalize call."""
    global _DIAG_PRINTED
    from Model.geometry_utils import matrix_4x4_to_pose_7d

    b, s, _, h_img, w_img = x.shape

    with torch.no_grad():
        encoder_outputs = self.encoder(x, grid_size=grid_size)

    aggregated_tokens_list = encoder_outputs["aggregated_tokens_list"]
    tracks = encoder_outputs["track"]
    vis    = encoder_outputs["vis"]
    conf   = encoder_outputs["conf"]
    pose_pred = encoder_outputs["pose_enc"]

    if use_gt_camera:
        pose_params = self._prepare_pose_params(gt_camera_params)
        if pose_params is None:
            raise ValueError("gt_camera_params must be provided when use_gt_camera=True")
    else:
        pose_params = self._prepare_pose_params(pose_pred)

    track_tokens = self.track_encoder(tracks=tracks, vis=vis, conf=conf, pose_7d=pose_params)

    multiscale_feats, patch_hw = self._build_multiscale_feats(
        aggregated_tokens_list, img_h=h_img, img_w=w_img
    )

    feat_fused = []
    for i, fusion in enumerate(self.fusion_block):
        fused = fusion(image_features=multiscale_feats[i], track_tokens=track_tokens)
        feat_fused.append(fused)

    mask_logits = self.mask_head(feat_fused)
    if mask_logits.shape[-2:] != (h_img, w_img):
        mask_logits = F.interpolate(mask_logits, size=(h_img, w_img), mode="bilinear", align_corners=False)
    mask_prob = torch.sigmoid(mask_logits)

    normal = self.normal_head(feats=feat_fused, mask_logits=mask_logits, out_hw=(h_img, w_img))
    if normal.shape[-2:] != (h_img, w_img):
        normal = F.interpolate(normal, size=(h_img, w_img), mode="bilinear", align_corners=False)

    # ── BUG 1 DIAGNOSTICS ────────────────────────────────────────────────────
    if not _DIAG_PRINTED:
        print("\n" + "="*70)
        print("BUG 1 DIAGNOSTICS: F.normalize dimension check")
        print("="*70)
        print(f"  normal.shape BEFORE 2nd F.normalize: {tuple(normal.shape)}")
        print(f"  (B={b}, S={s}, C=3, H={h_img}, W={w_img})")

        # Per-pixel xyz magnitude BEFORE the wrong normalize (should all be ≈1.0)
        mag_before = normal.float().norm(dim=2)   # dim=2 = xyz channel → (B, S, H, W)
        print(f"\n  Per-pixel xyz magnitude BEFORE normalize (dim=2 = xyz):")
        print(f"    mean={mag_before.mean():.4f}  std={mag_before.std():.4f}  "
              f"min={mag_before.min():.4f}  max={mag_before.max():.4f}")
        frac_unit = ((mag_before - 1.0).abs() < 0.05).float().mean()
        print(f"    Fraction of pixels with |xyz|∈[0.95,1.05]: {frac_unit:.4f}  (expect ≈1.0)")

        # Apply the WRONG normalize (as currently coded in model.py)
        normal_wrong = F.normalize(normal, dim=1, eps=1e-6)
        mag_wrong = normal_wrong.float().norm(dim=2)   # xyz magnitude after wrong norm
        print(f"\n  Per-pixel xyz magnitude AFTER F.normalize(dim=1) [WRONG — normalizes across frames]:")
        print(f"    mean={mag_wrong.mean():.4f}  std={mag_wrong.std():.4f}  "
              f"min={mag_wrong.min():.4f}  max={mag_wrong.max():.4f}")
        print(f"    Fraction of pixels with |xyz|∈[0.95,1.05]: "
              f"{((mag_wrong-1.0).abs()<0.05).float().mean():.4f}  (should still be ≈1.0, but is broken)")
        print(f"\n  Expected: F.normalize(dim=1) on {tuple(normal.shape)} normalizes across "
              f"dim=1 = FRAME axis (S={s}), NOT the xyz channel axis (dim=2).")
        print(f"  Fix: remove the 2nd F.normalize in model.py (Normal.py already normalizes correctly).")
        print("="*70 + "\n")
        _DIAG_PRINTED = True

    # Apply the WRONG normalize to match current model behaviour
    normal = F.normalize(normal, dim=1, eps=1e-6)

    mask_logits = mask_logits.view(b, s, 1, h_img, w_img)
    mask_prob   = mask_prob.view(b, s, 1, h_img, w_img)
    normal      = normal.view(b, s, 3, h_img, w_img)

    return {
        "mask_logits": mask_logits,
        "mask_prob":   mask_prob,
        "normal":      normal,
        "track_tokens": track_tokens,
        "raw_pose_pred": pose_pred,
        "tracks": tracks,
        "vis":    vis,
        "conf":   conf,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def unnorm_rgb(t):
    """Undo ImageNet normalization for a (3,H,W) tensor → numpy (H,W,3)."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t.cpu().float() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def normal_to_rgb(t):
    """(3,H,W) unit normal in [-1,1] → (H,W,3) in [0,1]."""
    return ((t.cpu().float() + 1.0) / 2.0).clamp(0, 1).permute(1, 2, 0).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Physics-loss (Bug 2) diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def analyze_physics_loss(tracks, vis, mask, flow_margin=1.0, neighborhood=50.0):
    """
    Reproduce the pair-selection logic from curvature_flow_ranking_loss and report
    why total_pairs == 0.

    tracks : (S, N, 2)
    vis    : (S, N)
    mask   : (H, W)   binary
    """
    S, N, _ = tracks.shape
    H, W = mask.shape

    print("\n" + "="*70)
    print("BUG 2 DIAGNOSTICS: Why physics losses are always 0")
    print("="*70)

    # ── track coverage on mirror ──
    tx = tracks[0, :, 0].astype(np.int32).clip(0, W - 1)
    ty = tracks[0, :, 1].astype(np.int32).clip(0, H - 1)
    on_mirror = mask[ty, tx].astype(bool)
    print(f"\n  Track grid: S={S} frames, N={N} points")
    print(f"  Mirror mask coverage: {mask.mean()*100:.1f}% of pixels")
    print(f"  Track points on mirror (frame 0): {on_mirror.sum()}/{N} = {on_mirror.mean()*100:.1f}%")

    # ── flow magnitudes ──
    disp = tracks - tracks[0:1]          # (S, N, 2)
    flow_mag = np.linalg.norm(disp, axis=-1).mean(axis=0)   # (N,) mean across frames
    print(f"\n  Flow magnitude (mean across frames):")
    print(f"    overall: mean={flow_mag.mean():.3f}  max={flow_mag.max():.3f}  "
          f"p95={np.percentile(flow_mag,95):.3f}")
    flow_on_mirror = flow_mag[on_mirror]
    if on_mirror.any():
        print(f"    on mirror: mean={flow_on_mirror.mean():.3f}  max={flow_on_mirror.max():.3f}")
    else:
        print(f"    on mirror: no track points land on the mirror!")

    # ── pair count for each frame ──
    total_pairs = 0
    for s in range(S):
        vis_s = vis[s] > 0.5 if vis is not None else np.ones(N, dtype=bool)
        on_m  = on_mirror & vis_s
        if on_m.sum() < 2:
            continue
        pts = tracks[s, on_m]
        f   = flow_mag[on_m]
        dmat   = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
        f_diff = np.abs(f[:, None] - f[None, :])
        pair_mask = (dmat > 1e-6) & (dmat < neighborhood) & (f_diff > flow_margin)
        pair_mask = np.triu(pair_mask, 1)
        total_pairs += int(pair_mask.sum())

    print(f"\n  Valid pairs found with flow_margin={flow_margin}, neighborhood={neighborhood}: {total_pairs}")
    print(f"  Conclusion: {'NO pairs → loss returns 0' if total_pairs == 0 else f'{total_pairs} pairs found'}")

    # ── what margin would give pairs? ──
    if total_pairs == 0 and on_mirror.sum() >= 2:
        pts = tracks[0, on_mirror]
        f   = flow_mag[on_mirror]
        f_diff_all = np.abs(f[:, None] - f[None, :])
        f_diff_vals = f_diff_all[np.triu(np.ones_like(f_diff_all, dtype=bool), 1)]
        if f_diff_vals.size:
            print(f"\n  Flow-diff between mirror pairs: max={f_diff_vals.max():.4f}  "
                  f"p50={np.median(f_diff_vals):.4f}")
            print(f"  To get pairs you'd need flow_margin ≲ {np.percentile(f_diff_vals,90):.4f}")

    print("="*70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def visualize_sample(sample_idx, rgb_frames, gt_normals, gt_mask,
                     pred_normals, pred_mask_prob, tracks, vis, save_dir):
    """
    Grid: rows = selected frames, cols = RGB | GT normal | Pred normal (bugged) | mask | track
    Plus a track-on-mirror coverage subplot.
    """
    os.makedirs(save_dir, exist_ok=True)

    S = rgb_frames.shape[0]
    show_frames = min(S, 4)
    step = max(1, S // show_frames)
    frame_idx = list(range(0, S, step))[:show_frames]

    tracks_np = tracks.cpu().float().numpy()  # (S, N, 2)
    vis_np    = vis.cpu().float().numpy() if vis is not None else None
    mask_np   = gt_mask[0].cpu().float().numpy()  # (H, W) — frame 0

    # ── Bug 1 figure: pred normals look wrong due to wrong normalization dim ──
    ncols = 4
    nrows = len(frame_idx)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5),
                             squeeze=False)
    fig.suptitle(f"Sample {sample_idx}  —  Bug 1: Pred normals look wrong "
                 f"(F.normalize across frame dim → xyz magnitude ≠ 1)",
                 fontsize=11, y=1.01)

    col_titles = ["RGB (unnorm)", "GT Normal", "Pred Normal (bugged)", "Pred Mask"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=9, fontweight="bold")

    for row, fi in enumerate(frame_idx):
        rgb_vis  = unnorm_rgb(rgb_frames[fi])
        gt_n_vis = normal_to_rgb(gt_normals[fi])
        # pred normal: currently has wrong xyz magnitude due to F.normalize(dim=1) on 5D tensor
        pred_n_vis = normal_to_rgb(pred_normals[fi])

        # compute and annotate xyz magnitude for the pred
        mag = pred_normals[fi].float().norm(dim=0)  # (H, W)
        mag_mean = mag.mean().item()

        axes[row, 0].imshow(rgb_vis)
        axes[row, 0].set_ylabel(f"Frame {fi}", fontsize=8)

        axes[row, 1].imshow(gt_n_vis)

        im = axes[row, 2].imshow(pred_n_vis)
        axes[row, 2].set_xlabel(f"xyz‖·‖ mean={mag_mean:.3f} (expect 1.0)", fontsize=7, color="red")

        axes[row, 3].imshow(pred_mask_prob[fi, 0].cpu().float().numpy(), cmap="gray", vmin=0, vmax=1)

        for c in range(ncols):
            axes[row, c].axis("off")

    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, f"sample{sample_idx:02d}_normals.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved normals figure.")

    # ── Bug 2 figure: track coverage on mirror ──
    H, W = mask_np.shape
    tx = tracks_np[0, :, 0].astype(np.int32).clip(0, W - 1)
    ty = tracks_np[0, :, 1].astype(np.int32).clip(0, H - 1)
    on_mirror = mask_np[ty, tx] > 0.5

    disp     = tracks_np - tracks_np[0:1]
    flow_mag = np.linalg.norm(disp, axis=-1).mean(axis=0)  # (N,)

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    fig2.suptitle(f"Sample {sample_idx}  —  Bug 2: Track coverage & flow magnitudes", fontsize=11)

    # subplot 1: track points coloured by on-mirror status
    axes2[0].imshow(mask_np, cmap="gray", alpha=0.5)
    off_idx = np.where(~on_mirror)[0]
    on_idx  = np.where(on_mirror)[0]
    axes2[0].scatter(tracks_np[0, off_idx, 0], tracks_np[0, off_idx, 1],
                     c="red", s=6, label=f"off-mirror ({len(off_idx)})", alpha=0.6)
    axes2[0].scatter(tracks_np[0, on_idx, 0], tracks_np[0, on_idx, 1],
                     c="lime", s=10, label=f"on-mirror ({len(on_idx)})", alpha=0.8)
    axes2[0].legend(fontsize=7, loc="upper right")
    axes2[0].set_title("Track pts on mirror mask (frame 0)", fontsize=9)
    axes2[0].axis("off")

    # subplot 2: flow magnitude heatmap for on-mirror tracks
    axes2[1].imshow(mask_np, cmap="gray", alpha=0.5)
    if on_mirror.any():
        sc = axes2[1].scatter(tracks_np[0, on_idx, 0], tracks_np[0, on_idx, 1],
                              c=flow_mag[on_idx], cmap="hot", s=15, vmin=0,
                              vmax=max(flow_mag.max(), 1.0))
        plt.colorbar(sc, ax=axes2[1], label="mean flow magnitude (px)")
    axes2[1].set_title("Flow magnitude on-mirror (flow_margin=1.0 → need diff > 1px)", fontsize=9)
    axes2[1].axis("off")

    # subplot 3: histogram of flow differences between all on-mirror track pairs
    axes2[2].set_title("Flow-diff between on-mirror pairs", fontsize=9)
    if on_mirror.sum() >= 2:
        f = flow_mag[on_mirror]
        f_diff = np.abs(f[:, None] - f[None, :])
        vals = f_diff[np.triu(np.ones_like(f_diff, dtype=bool), 1)].ravel()
        axes2[2].hist(vals, bins=50, color="steelblue", edgecolor="white")
        for margin in [0.1, 0.5, 1.0]:
            pct = (vals > margin).mean() * 100
            axes2[2].axvline(margin, linestyle="--", label=f"margin={margin} → {pct:.1f}% valid pairs")
        axes2[2].set_xlabel("|f_i - f_j| (px)")
        axes2[2].set_ylabel("pair count")
        axes2[2].legend(fontsize=7)
    else:
        axes2[2].text(0.5, 0.5, "< 2 on-mirror tracks", ha="center", va="center", transform=axes2[2].transAxes)

    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"sample{sample_idx:02d}_physics_debug.png"), dpi=130, bbox_inches="tight")
    plt.close(fig2)
    print(f"  Saved physics-debug figure.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",        type=str,
                        default="/home/yl366/Weingartenmap_patch/ckpts/train_20260419_014751/best.pt")
    parser.add_argument("--data_root",   type=str,
                        default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--save_dir",    type=str,
                        default="/home/yl366/Weingartenmap_patch/debug_eval_out")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--num_frames",  type=int, default=10)
    parser.add_argument("--device",      type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load model ──
    print("Loading model...")
    model = WholeModel(
        encoder=VGGTVisualEncoderWrapper(
            vggt=VGGT.from_pretrained("facebook/VGGT-1B"),
            freeze_encoder=True,
            unfreeze_last_n_blocks=0,
            unfreeze_camera_head=False,
            unfreeze_point_head=False,
            unfreeze_depth_head=False,
            unfreeze_track_head=False,
        ),
        patch_size=14,
        patch_start_idx=5,
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt["model"]
    if list(state.keys())[0].startswith("module."):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt}  (epoch={ckpt.get('epoch','?')})")

    # Monkey-patch forward to inject diagnostics
    import types
    model.forward = types.MethodType(_patched_forward, model)

    # ── dataset ──
    dataset = Mirror3DDataset(
        args.data_root,
        target_size=(336, 336),
        is_train=False,
        min_frames=args.num_frames,
        max_frames=args.num_frames,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    print(f"Val dataset: {len(dataset)} samples")

    with torch.no_grad():
        for sample_idx, batch in enumerate(loader):
            if sample_idx >= args.num_samples:
                break

            rgb    = batch["rgb_frames"].to(device)     # (1, S, 3, H, W)
            gt_n   = batch["gt_normals"]                # (1, S, 3, H, W)
            gt_m   = batch["mask"]                      # (1, S, H, W)
            pose   = batch["pose"].to(device)           # (1, S, 4, 4)

            print(f"\n{'─'*60}")
            print(f"Sample {sample_idx}: {batch['item_id'][0]}  shape={tuple(rgb.shape)}")

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(rgb, grid_size=50, use_gt_camera=True, gt_camera_params=pose)

            pred_n    = pred["normal"]          # (1, S, 3, H, W)
            pred_m    = pred["mask_prob"]       # (1, S, 1, H, W)
            tracks    = pred["tracks"]          # (1, S, N, 2)
            vis_t     = pred.get("vis", None)   # (1, S, N)

            # Print tensor shapes
            print(f"\n  Tensor shapes:")
            print(f"    rgb:          {tuple(rgb.shape)}")
            print(f"    gt_normals:   {tuple(gt_n.shape)}")
            print(f"    pred_normals: {tuple(pred_n.shape)}")
            print(f"    tracks:       {tuple(tracks.shape)}")
            if vis_t is not None:
                print(f"    vis:          {tuple(vis_t.shape)}")

            # Squeeze batch dim for visualization
            rgb_s   = rgb[0]         # (S, 3, H, W)
            gt_n_s  = gt_n[0]        # (S, 3, H, W)
            gt_m_s  = gt_m[0]        # (S, H, W)
            pred_n_s= pred_n[0]      # (S, 3, H, W)
            pred_m_s= pred_m[0]      # (S, 1, H, W)
            tracks_s= tracks[0]      # (S, N, 2)
            vis_s   = vis_t[0] if vis_t is not None else None

            # Bug 2 diagnostics
            mask0_np = gt_m_s[0].cpu().float().numpy()
            analyze_physics_loss(
                tracks_s.cpu().float().numpy(),
                vis_s.cpu().float().numpy() if vis_s is not None else None,
                mask0_np,
                flow_margin=1.0,
            )

            # Visualize
            visualize_sample(
                sample_idx=sample_idx,
                rgb_frames=rgb_s,
                gt_normals=gt_n_s,
                gt_mask=gt_m_s,
                pred_normals=pred_n_s,
                pred_mask_prob=pred_m_s,
                tracks=tracks_s,
                vis=vis_s,
                save_dir=args.save_dir,
            )

    print(f"\nAll outputs saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
