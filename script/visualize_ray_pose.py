"""
Visualize predicted vs GT camera trajectories for a single scene,
with and without mirror confidence suppression.

Usage:
    CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 python script/visualize_ray_pose.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir  /home/yl366/Weingartenmap_patch/pose_vis \
        --num_frames 10 --scene_idx 0
"""

import argparse, os, sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "external/Depth-Anything-3/src"))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    """
    ext_gt   = affine_inverse_np(c2w_gt.numpy().astype(np.float64))    # (S,4,4) w2c
    ext_pred = affine_inverse_np(c2w_pred.numpy().astype(np.float64))  # (S,4,4) w2c
    _, _, _, ext_aligned = align_poses_umeyama(ext_gt, ext_pred, return_aligned=True)
    c2w_aligned = affine_inverse_np(ext_aligned).astype(np.float32)    # (S,4,4) c2w
    return torch.from_numpy(c2w_aligned)


def cam_centers(c2w):
    """Extract camera centers from c2w matrices. Returns (S, 3)."""
    return c2w[:, :3, 3]


def cam_forward(c2w):
    """Camera forward direction (z-axis of rotation). Returns (S, 3)."""
    return c2w[:, :3, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",  default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--save_dir",   default="/home/yl366/Weingartenmap_patch/pose_vis")
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--scene_idx",  type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=4)
    parser.add_argument("--suppress",   type=float, default=0.5,
                        help="Mirror suppression factor in [0,1]. "
                             "1.0=zero out mirror conf, 0.5=halve it, 0.0=no change.")
    parser.add_argument("--device",     default="cuda")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device)

    print("Loading DA3-Large...")
    da3_wrapper = DepthAnything3.from_pretrained("depth-anything/da3-large").to(device).eval()
    net = da3_wrapper.model

    dataset = Mirror3DDataset(
        args.data_root, target_size=(504, 504), is_train=False,
        min_frames=args.num_frames, max_frames=args.num_frames,
    )  
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    for scene_idx, batch in enumerate(loader):
        if scene_idx < args.scene_idx:
            continue
        if scene_idx >= args.scene_idx + args.num_scenes:
            break

        scene_id = batch["item_id"][0]
        rgb     = batch["rgb_frames"].to(device)   # (1, S, 3, 504, 504)
        mask    = batch["mask"].to(device)          # (1, S, 504, 504)
        pose_gt = batch["pose"].to(device)          # (1, S, 4, 4) c2w

        B, S, _, H, W = rgb.shape
        print(f"Scene {scene_idx}: {scene_id}  frames={S}  res={H}×{W}")

        with torch.no_grad():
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

            conf_soft = ray_conf * (1.0 - args.suppress * mask_ds)   # soft suppression
            conf_hard = ray_conf * (1.0 - mask_ds)                    # full zero-out

            poses_orig = solve_ray_poses(ray, ray_conf)
            poses_soft = solve_ray_poses(ray, conf_soft)
            poses_hard = solve_ray_poses(ray, conf_hard)

            # cam_dec pose: second forward pass without ray pose
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output_cd = net(rgb, use_ray_pose=False)
            poses_camdec = solve_camdec_poses(output_cd, net, H, W)

        # Umeyama Sim(3)-align predicted trajectories to GT coordinate frame
        gt_c2w     = pose_gt[0].cpu()                           # (S, 4, 4)
        orig_rel   = umeyama_align(poses_orig[0].cpu(),   gt_c2w)
        soft_rel   = umeyama_align(poses_soft[0].cpu(),   gt_c2w)
        hard_rel   = umeyama_align(poses_hard[0].cpu(),   gt_c2w)
        camdec_rel = umeyama_align(poses_camdec[0].cpu(), gt_c2w) if poses_camdec is not None else None
        gt_rel     = gt_c2w  # GT stays in its own frame

        c_gt     = cam_centers(gt_rel).numpy()
        c_orig   = cam_centers(orig_rel).numpy()
        c_soft   = cam_centers(soft_rel).numpy()
        c_hard   = cam_centers(hard_rel).numpy()
        c_camdec = cam_centers(camdec_rel).numpy() if camdec_rel is not None else None

        fwd_gt     = cam_forward(gt_rel).numpy()
        fwd_orig   = cam_forward(orig_rel).numpy()
        fwd_soft   = cam_forward(soft_rel).numpy()
        fwd_hard   = cam_forward(hard_rel).numpy()
        fwd_camdec = cam_forward(camdec_rel).numpy() if camdec_rel is not None else None

        # ── Figure: 4 trajectory panels + 2 conf panels ──────────────────
        fig = plt.figure(figsize=(24, 14))
        fig.suptitle(f"{scene_id}  (mirror={mask.float().mean():.2f})", fontsize=13)

        colors = plt.cm.plasma(np.linspace(0, 1, S))

        def plot_traj(ax, centers, forwards, title, color_list):
            ax.set_title(title, fontsize=10)
            # top-down: X vs Z
            ax.plot(centers[:, 0], centers[:, 2], "k--", lw=0.8, alpha=0.4)
            for i in range(S):
                ax.scatter(centers[i, 0], centers[i, 2], color=color_list[i], s=60, zorder=5)
                ax.annotate(str(i), (centers[i, 0], centers[i, 2]),
                            textcoords="offset points", xytext=(4, 4), fontsize=7)
                # forward direction arrow (XZ projection)
                dx, dz = forwards[i, 0] * 0.05, forwards[i, 2] * 0.05
                ax.annotate("", xy=(centers[i, 0]+dx, centers[i, 2]+dz),
                            xytext=(centers[i, 0], centers[i, 2]),
                            arrowprops=dict(arrowstyle="->", color=color_list[i], lw=1.2))
            ax.set_xlabel("X"); ax.set_ylabel("Z")
            ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

        ax1 = fig.add_subplot(2, 4, 1)
        ax2 = fig.add_subplot(2, 4, 2)
        ax3 = fig.add_subplot(2, 4, 3)
        ax4 = fig.add_subplot(2, 4, 4)
        plot_traj(ax1, c_gt,     fwd_gt,   "GT trajectory",                                        colors)
        plot_traj(ax2, c_orig,   fwd_orig, "Ray-pose orig conf (Umeyama-aligned)",                colors)
        plot_traj(ax3, c_soft,   fwd_soft, f"Ray-pose soft ×{args.suppress} (Umeyama-aligned)",   colors)
        plot_traj(ax4, c_hard,   fwd_hard, "Ray-pose hard zero-out (Umeyama-aligned)",             colors)
        # Second row panel 5: cam_dec
        ax_cd = fig.add_subplot(2, 4, 5)
        if c_camdec is not None:
            plot_traj(ax_cd, c_camdec, fwd_camdec, "cam_dec MLP (Umeyama-aligned)", colors)
        else:
            ax_cd.set_title("cam_dec: N/A"); ax_cd.axis("off")

        # ── Panels 6–8: conf maps ─────────────────────────────────────────
        ax6 = fig.add_subplot(2, 4, 6)
        conf_mean = ray_conf[0].mean(0).cpu().numpy()  # (ray_H, ray_W)
        im = ax6.imshow(conf_mean, cmap="hot", origin="upper")
        ax6.set_title(f"ray_conf mean — {ray_H}×{ray_W}", fontsize=10)
        plt.colorbar(im, ax=ax6, fraction=0.046)

        ax7 = fig.add_subplot(2, 4, 7)
        ax7.imshow(mask[0, 0].cpu().numpy(), cmap="gray", origin="upper")
        ax7.set_title("GT mirror mask (frame 0, 504×504)", fontsize=10)

        ax8 = fig.add_subplot(2, 4, 8)
        soft_conf_vis = conf_soft[0, 0].cpu().numpy()  # (ray_H, ray_W)
        im2 = ax8.imshow(soft_conf_vis, cmap="hot", origin="upper")
        ax8.set_title(f"Soft-suppressed conf ×{args.suppress} (frame 0)", fontsize=10)
        plt.colorbar(im2, ax=ax8, fraction=0.046)

        plt.tight_layout()
        save_path = os.path.join(args.save_dir, f"{scene_id}_pose_vis.png")
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved → {save_path}")


if __name__ == "__main__":
    main()
