import argparse
import os
import colorsys
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
import torch.nn.functional as F

import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../external/vggt/'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../'))

from Model.Dataset import Mirror3DDataset
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def make_colors(n):
    colors = []
    for i in range(max(n, 1)):
        h = i / max(n, 1)
        r, g, b = colorsys.hsv_to_rgb(h, 0.9, 1.0)
        colors.append((r, g, b))
    return colors


def to_numpy_image(x):
    if x.ndim == 3 and x.shape[0] == 3:
        x = x.permute(1, 2, 0)
    return np.clip(x.detach().cpu().float().numpy(), 0.0, 1.0)


def normalize_depth_for_vis(depth, mask=None):
    depth = depth.astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid = valid & (mask > 0.5)
    if valid.sum() < 10:
        valid = np.isfinite(depth)
    vals = depth[valid]
    if len(vals) == 0:
        return np.zeros_like(depth)
    lo, hi = np.percentile(vals, 2.0), np.percentile(vals, 98.0)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((depth - lo) / (hi - lo), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Normal computation
# ---------------------------------------------------------------------------

def _finite_diff_3d(pts_pad):
    """
    Compute (dpdx, dpdy) via central differences on a padded point tensor.

    Args:
        pts_pad: (H+2, W+2, 3) — output of replicate-pad with (1,1,1,1)

    Returns:
        dpdx, dpdy: each (H, W, 3)

    Indexing notes (padded size = H+2 rows, W+2 cols):
      original pixel (i,j) lives at padded position (i+1, j+1).
      Central diff at interior j (1..W-2):
        pts_pad[1:-1, j+2] - pts_pad[1:-1, j]  →  slice [1:-1, 3:-1] - [1:-1, 1:-3]
      Forward diff at j=0:  pts_pad[1:-1, 2] - pts_pad[1:-1, 1]
      Backward diff at j=W-1: pts_pad[1:-1, -2] - pts_pad[1:-1, -3]
      (symmetric logic for rows / dpdy)
    """
    H = pts_pad.shape[0] - 2
    W = pts_pad.shape[1] - 2
    device = pts_pad.device

    dpdx = torch.zeros(H, W, 3, device=device)
    dpdy = torch.zeros(H, W, 3, device=device)

    # --- x-gradient (column direction) ---
    dpdx[:, 1:-1] = (pts_pad[1:-1, 3:-1] - pts_pad[1:-1, 1:-3]) / 2.0
    dpdx[:, 0]    =  pts_pad[1:-1, 2]    - pts_pad[1:-1, 1]         # forward
    dpdx[:, -1]   =  pts_pad[1:-1, -2]   - pts_pad[1:-1, -3]        # backward

    # --- y-gradient (row direction) ---
    dpdy[1:-1, :] = (pts_pad[3:-1, 1:-1] - pts_pad[1:-3, 1:-1]) / 2.0
    dpdy[0, :]    =  pts_pad[2, 1:-1]    - pts_pad[1, 1:-1]          # forward
    dpdy[-1, :]   =  pts_pad[-2, 1:-1]   - pts_pad[-3, 1:-1]         # backward

    return dpdx, dpdy


def _pad3d(points):
    """Replicate-pad (H, W, 3) → (H+2, W+2, 3)."""
    return (
        F.pad(points.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode='replicate')
        .squeeze(0).permute(1, 2, 0)
    )


def compute_normals_from_depth(depth, intrinsic, extrinsic=None, mask=None):
    """
    Compute surface normals from a depth map.

    Args:
        depth:     (H, W)   depth in metres (positive)
        intrinsic: (3, 3)   camera intrinsic matrix (pixels)
        extrinsic: (3, 4) or (4, 4)  world-to-camera [R|t] (OpenCV convention).
                   When provided the returned normals are in world space.
        mask:      (H, W)   optional binary validity mask

    Returns:
        normals: (H, W, 3)  unit normals, camera-space or world-space
    """
    if isinstance(depth, np.ndarray):
        depth = torch.from_numpy(depth).float()
    if isinstance(intrinsic, np.ndarray):
        intrinsic = torch.from_numpy(intrinsic).float()

    device = depth.device
    h, w = depth.shape

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    y_g, x_g = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing='ij',
    )

    # Unproject to camera-space 3-D points
    z = depth
    pts = torch.stack([(x_g - cx) * z / fx, (y_g - cy) * z / fy, z], dim=-1)  # (H, W, 3)

    # Zero out invalid depth so it doesn't corrupt gradient neighbours
    valid = (z > 1e-3).float().unsqueeze(-1)
    pts = pts * valid

    dpdx, dpdy = _finite_diff_3d(_pad3d(pts))

    normals = torch.cross(dpdx, dpdy, dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-8)

    if mask is not None:
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float().to(device)
        normals = normals * mask.unsqueeze(-1)

    # Camera-to-world: extrinsic = [R | t] is world-to-camera,
    # so the camera-to-world rotation is R^T.
    if extrinsic is not None:
        if isinstance(extrinsic, np.ndarray):
            extrinsic = torch.from_numpy(extrinsic).float().to(device)
        R_w2c = extrinsic[:3, :3]        # (3, 3)
        R_c2w = R_w2c.T                  # camera → world
        normals = (R_c2w @ normals.reshape(-1, 3).T).T.reshape(h, w, 3)

    return normals.cpu().numpy()


def compute_normals_from_world_points(world_points, mask=None):
    """
    Compute world-space surface normals directly from VGGT world_points output.
    This is more accurate than the depth-unproject path because VGGT predicts
    world_points end-to-end.

    Args:
        world_points: (H, W, 3)  3-D world coordinates per pixel
        mask:         (H, W)     optional binary validity mask

    Returns:
        normals: (H, W, 3)  unit normals in world space
    """
    if isinstance(world_points, np.ndarray):
        world_points = torch.from_numpy(world_points).float()

    dpdx, dpdy = _finite_diff_3d(_pad3d(world_points))

    normals = torch.cross(dpdx, dpdy, dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-8)

    if mask is not None:
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float()
        normals = normals * mask.unsqueeze(-1)

    return normals.numpy()


def visualize_normals(normals, mask=None):
    """Map normals from [-1,1] → [0,1] RGB."""
    vis = np.clip((normals + 1.0) / 2.0, 0.0, 1.0)
    if mask is not None:
        vis = vis * mask[..., None]
    return vis


# ---------------------------------------------------------------------------
# Track visualisation
# ---------------------------------------------------------------------------

def sample_query_points(mask, grid_size):
    """Sample a grid of query points inside the mask."""
    h, w = mask.shape
    ys = np.linspace(0, h - 1, grid_size).round().astype(np.int32)
    xs = np.linspace(0, w - 1, grid_size).round().astype(np.int32)
    points = []
    # for y in ys:
    #     for x in xs:
    #         if mask[y, x] > 0.5:
    #             points.append([float(x), float(y)])
    if len(points) == 0:
        points = [[float(x), float(y)] for y in ys for x in xs]
    return np.array(points, dtype=np.float32)


def draw_tracks_on_frame(rgb, tracks, frame_idx, vis=None, conf=None, radius=4):
    """
    Draw tracking points on one frame with trajectory history.

    For each tracked point, a fading line from frame 0 up to ``frame_idx`` is
    drawn (alpha increases with time), then a filled circle marks the current
    position.

    Args:
        rgb:       (H, W, 3)  background image, float [0,1]
        tracks:    (S, N, 2)  pixel coordinates [x, y] for all frames
        frame_idx: int        current frame index (0-based)
        vis:       (S, N)     visibility scores  (None = all visible)
        conf:      (S, N)     confidence scores  (None = all confident)
        radius:    int        dot radius in pixels

    Returns:
        image: (H, W, 3) float [0,1]
    """
    img_uint8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    h, w = img_uint8.shape[:2]
    num_points = tracks.shape[1]
    colors = make_colors(num_points)

    pil_img = Image.fromarray(img_uint8).convert('RGBA')
    overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for pt_idx in range(num_points):
        cr, cg, cb = (int(c * 255) for c in colors[pt_idx])

        # Collect valid positions from frame 0 up to frame_idx
        history = []
        for fi in range(frame_idx + 1):
            if vis is not None and vis[fi, pt_idx] < 0.5:
                continue
            if conf is not None and conf[fi, pt_idx] < 0.5:
                continue
            x, y = int(round(float(tracks[fi, pt_idx, 0]))), int(round(float(tracks[fi, pt_idx, 1])))
            if 0 <= x < w and 0 <= y < h:
                history.append((fi, x, y))

        n_hist = len(history)
        if n_hist == 0:
            continue

        # Fading trajectory lines: alpha ramps from 60 → 220 as frame increases
        for k in range(n_hist - 1):
            alpha = int(60 + 160 * k / max(n_hist - 1, 1))
            _, x0, y0 = history[k]
            _, x1, y1 = history[k + 1]
            draw.line([(x0, y0), (x1, y1)], fill=(cr, cg, cb, alpha), width=2)

        # Current-frame dot (full opacity)
        _, cx, cy = history[-1]
        draw.ellipse(
            [(cx - radius, cy - radius), (cx + radius, cy + radius)],
            fill=(cr, cg, cb, 255),
            outline=(255, 255, 255, 200),
            width=1,
        )

    result = Image.alpha_composite(pil_img, overlay).convert('RGB')
    return np.array(result).astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_depth_normal_grid(rgb_list, depth_list, normal_list, mask_list, gt_normal_list, save_path, item_name):
    s = len(rgb_list)
    nrows = 4 if gt_normal_list is not None else 3
    fig, axes = plt.subplots(nrows, s, figsize=(4 * s, 4 * nrows))
    if s == 1:
        axes = np.array(axes).reshape(nrows, 1)

    for i in range(s):
        mask = mask_list[i] if mask_list is not None else None

        axes[0, i].imshow(rgb_list[i])
        axes[0, i].set_title(f"RGB {i}")
        axes[0, i].axis("off")

        axes[1, i].imshow(normalize_depth_for_vis(depth_list[i], mask), cmap="viridis")
        axes[1, i].set_title(f"Depth {i}")
        axes[1, i].axis("off")

        axes[2, i].imshow(visualize_normals(normal_list[i], mask))
        axes[2, i].set_title(f"Pred Normals {i}")
        axes[2, i].axis("off")

        if gt_normal_list is not None:
            axes[3, i].imshow(visualize_normals(gt_normal_list[i], mask))
            axes[3, i].set_title(f"GT Normals {i}")
            axes[3, i].axis("off")

    fig.suptitle(f"{item_name} | VGGT Depth & Normals", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_track_visualization(rgb_list, tracks, vis, conf, query_points, save_path, item_name):
    """
    One column per frame; each cell shows the current track positions with
    trajectory history fading back to frame 0.
    """
    s = len(rgb_list)
    fig, axes = plt.subplots(1, s, figsize=(4 * s, 4))
    if s == 1:
        axes = [axes]

    for i in range(s):
        frame_vis = draw_tracks_on_frame(
            rgb=rgb_list[i],
            tracks=tracks,
            frame_idx=i,
            vis=vis,
            conf=conf,
            radius=4,
        )
        axes[i].imshow(frame_vis)
        axes[i].set_title(f"Frame {i}")
        axes[i].axis("off")

    fig.suptitle(f"{item_name} | Tracks ({len(query_points)} pts)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def infer(model, images, query_points=None):
    device = images.device
    dtype = (
        torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16 if device.type == "cuda"
        else torch.float32
    )

    with torch.no_grad():
        ctx = torch.cuda.amp.autocast(dtype=dtype) if device.type == "cuda" else torch.no_grad()
        with ctx:
            predictions = model(images, query_points=query_points)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic   # (B, S, 3, 4)  world-to-camera
    predictions["intrinsic"] = intrinsic   # (B, S, 3, 3)
    return predictions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   type=str, default="/rhf/yl366/Mirror3D/processed_dataset_merged/")
    parser.add_argument("--batch_size",  type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--target_size", type=int, default=336)
    parser.add_argument("--grid_sample", type=int, default=50,
                        help="Grid density for query-point sampling")
    parser.add_argument("--save_dir",    type=str, default="./vggt_vis_enhanced")
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--use_world_points", action="store_true", default=True,
                        help="Use VGGT world_points for normals (more accurate than depth path)")
    parser.add_argument("--world_space_normals", action="store_true",
                        help="Depth path only: output normals in world space instead of camera space")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataset = Mirror3DDataset(args.data_root, target_size=args.target_size, is_train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )

    print("Loading VGGT model...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    print("Model loaded.")

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= args.num_batches:
            break

        print(f"\nBatch {batch_idx + 1}/{args.num_batches}")

        images = batch["rgb_frames"].to(device, non_blocking=True)
        masks  = batch.get("mask", None)
        gt_normals = batch.get("gt_normals", None)
        if masks is not None:
            masks = masks.to(device, non_blocking=True)

        if images.ndim == 4:
            images = images.unsqueeze(0)
        if masks is not None and masks.ndim == 3:
            masks = masks.unsqueeze(0)

        bsz, seq_len, _, h, w = images.shape

        for b in range(bsz):
            obj_names = batch.get("object_name", None)
            item_name = (
                str(obj_names[b]) if isinstance(obj_names, list)
                else f"sample_{batch_idx * args.batch_size + b}"
            )
            print(f"  Item: {item_name}")
            item_dir = os.path.join(args.save_dir, item_name)
            os.makedirs(item_dir, exist_ok=True)

            image_b = images[b:b + 1]
            mask_b  = masks[b:b + 1] if masks is not None else None
            gt_normals_b = gt_normals[b:b + 1] if gt_normals is not None else None


            ref_mask = (
                mask_b[0, 0].detach().cpu().numpy()
                if mask_b is not None
                else np.ones((h, w), dtype=np.float32)
            )
            query_pts_np = sample_query_points(ref_mask, args.grid_sample)
            query_pts    = torch.from_numpy(query_pts_np).to(device)
            print(f"    {len(query_pts_np)} query points")

            print("    Running inference...")
            preds = infer(model, image_b, query_points=query_pts)

            # ---- depth: [B, S, H, W, 1] → [S, H, W] ----
            depth_raw = preds["depth"][0].detach().cpu()   # (S, H, W, 1)
            if depth_raw.shape[-1] == 1:
                depth_raw = depth_raw[..., 0]               # (S, H, W)
            depth_list = [depth_raw[i].numpy() for i in range(seq_len)]

            # ---- world points: [B, S, H, W, 3] → list of (H, W, 3) ----
            wp_raw = preds.get("world_points", None)
            world_pts_list = None
            if wp_raw is not None:
                wp_raw = wp_raw[0].detach().cpu().numpy()   # (S, H, W, 3)
                world_pts_list = [wp_raw[i] for i in range(seq_len)]

            # ---- tracking: [B, S, N, 2], [B, S, N], [B, S, N] ----
            track = preds.get("track", None)
            vis   = preds.get("vis",   None)
            conf  = preds.get("conf",  None)
            if track is not None:
                track = track[0].detach().to(torch.float32).cpu().numpy()  # (S, N, 2)
                vis   = vis[0].detach().to(torch.float32).cpu().numpy()    if vis  is not None else None
                conf  = conf[0].detach().to(torch.float32).cpu().numpy()   if conf is not None else None

            # ---- misc lists ----
            rgb_list  = [to_numpy_image(image_b[0, i]) for i in range(seq_len)]
            mask_list = [
                mask_b[0, i].detach().cpu().numpy() if mask_b is not None else None
                for i in range(seq_len)
            ]

            # gt_normals_b: (1, S, 3, H, W) → list of (H, W, 3) numpy arrays
            gt_normal_list = None
            if gt_normals_b is not None:
                gt_normal_list = [
                    gt_normals_b[0, i].detach().cpu().permute(1, 2, 0).numpy()
                    for i in range(seq_len)
                ]

            # ---- compute normals ----
            print("    Computing normals...")
            normal_list = []
            intrinsics  = preds["intrinsic"][0].detach().to(torch.float32).cpu().numpy()   # (S, 3, 3)
            extrinsics  = preds["extrinsic"][0].detach().to(torch.float32).cpu().numpy()   # (S, 3, 4)

            for i in range(seq_len):
                m = mask_list[i]
                if args.use_world_points and world_pts_list is not None:
                    # Preferred path: use VGGT's direct 3-D world-point predictions
                    n = compute_normals_from_world_points(world_pts_list[i], mask=m)
                else:
                    # Fallback: unproject depth → camera-space 3-D → normals
                    ext = extrinsics[i] if args.world_space_normals else None
                    n = compute_normals_from_depth(
                        depth_list[i], intrinsics[i], extrinsic=ext, mask=m
                    )
                normal_list.append(n)

            # ---- save visualisations ----
            print("    Saving...")

            save_depth_normal_grid(
                rgb_list=rgb_list,
                depth_list=depth_list,
                normal_list=normal_list,
                gt_normal_list=gt_normal_list,
                mask_list=mask_list,
                save_path=os.path.join(item_dir, "depth_normal_grid.png"),
                item_name=item_name,
            )

            if track is not None:
                save_track_visualization(
                    rgb_list=rgb_list,
                    tracks=track,
                    vis=vis,
                    conf=conf,
                    query_points=query_pts_np,
                    save_path=os.path.join(item_dir, "track_visualization.png"),
                    item_name=item_name,
                )
                np.savez_compressed(
                    os.path.join(item_dir, "tracks.npz"),
                    query_points=query_pts_np,
                    track=track,
                    vis=vis,
                    conf=conf,
                )

            np.savez_compressed(
                os.path.join(item_dir, "geometry.npz"),
                depth=preds["depth"][0].detach().cpu().numpy(),
                depth_conf=preds["depth_conf"][0].detach().cpu().numpy(),
                pose_enc=preds["pose_enc"][0].detach().cpu().numpy(),
                extrinsic=extrinsics,
                intrinsic=intrinsics,
                normals=np.stack(normal_list, axis=0),
                **({"world_points": wp_raw} if wp_raw is not None else {}),
            )

            print(f"    ✓ {item_dir}")

    print(f"\n✓ Done. Results in {args.save_dir}")


if __name__ == "__main__":
    main()
