"""
Visualize CoTracker3 point tracking on Mirror3D scenes.

Usage:
    CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 python script/visualize_cotracker.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir /home/yl366/Weingartenmap_patch/track_vis_cotracker \
        --num_samples 3 --num_frames 20 --grid_size 30
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "external/co-tracker"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from Model.Dataset import Mirror3DDataset
import torch
from cotracker.utils.visualizer import Visualizer


def unnorm_rgb(t):
    """(3,H,W) ImageNet-normalised tensor → (H,W,3) uint8."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t.cpu().float() * std + mean).clamp(0, 1) * 255).byte()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   type=str, default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--save_dir",    type=str, default="/home/yl366/Weingartenmap_patch/track_vis_cotracker")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--num_frames",  type=int, default=20)
    parser.add_argument("--grid_size",   type=int, default=30)
    parser.add_argument("--device",      type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading CoTracker3 (offline) via torch.hub...")
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
    model.eval()
    print("Loaded.")

    dataset = Mirror3DDataset(
        args.data_root,
        target_size=(336, 336),
        is_train=False,
        min_frames=args.num_frames,
        max_frames=args.num_frames,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    print(f"Dataset: {len(dataset)} val scenes")

    os.makedirs(args.save_dir, exist_ok=True)

    vis = Visualizer(
        save_dir=args.save_dir,
        fps=8,
        mode="rainbow",
        linewidth=2,
        show_first_frame=5,
        tracks_leave_trace=8,
    )

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_samples:
                break

            scene_id = batch["item_id"][0]
            print(f"\n[{idx+1}/{args.num_samples}] {scene_id}")

            rgb  = batch["rgb_frames"].to(device)   # (1, S, 3, H, W)  ImageNet-normalised
            mask = batch["mask"]                     # (1, S, H, W)
            B, S, C, H, W = rgb.shape

            # CoTracker expects uint8 (B, T, C, H, W) in [0,255]
            frames_uint8 = torch.stack(
                [unnorm_rgb(rgb[0, t]) for t in range(S)], dim=0
            )  # (S, 3, H, W)
            video_tensor = frames_uint8.unsqueeze(0).float().to(device)  # (1, S, 3, H, W)

            # Run CoTracker with a uniform grid on frame 0
            tracks, visibility = model(
                video_tensor,
                grid_size=args.grid_size,
                grid_query_frame=0,
            )
            # tracks:     (1, S, N, 2)  pixel coords [x, y]
            # visibility: (1, S, N)

            tracks_cpu = tracks.float().cpu()
            vis_cpu    = visibility.float().cpu()

            N = tracks_cpu.shape[2]
            print(f"  frames={S}  track_points={N}  vis_mean={vis_cpu.mean():.3f}")

            disp = tracks_cpu - tracks_cpu[:, 0:1]
            flow = disp.norm(dim=-1)
            print(f"  Flow (px): mean={flow.mean():.2f}  max={flow.max():.2f}  "
                  f"p50={flow.median():.2f}  p95={torch.quantile(flow, 0.95):.2f}")

            mask0 = mask[0, 0].numpy()
            tx = tracks_cpu[0, 0, :, 0].long().clamp(0, W - 1).numpy()
            ty = tracks_cpu[0, 0, :, 1].long().clamp(0, H - 1).numpy()
            on_mirror = mask0[ty, tx] > 0.5
            if on_mirror.any():
                flow_on = flow[0, :, on_mirror]
                print(f"  on-mirror flow: mean={flow_on.mean():.2f}  max={flow_on.max():.2f}")

            # segm_mask must be (B, 1, H, W) for the built-in Visualizer
            segm_for_vis = mask[:, 0:1].float()   # (1, 1, H, W)

            vis.visualize(
                video=video_tensor.cpu().clone(),
                tracks=tracks_cpu.clone(),
                visibility=vis_cpu.unsqueeze(-1),  # (B, T, N, 1)
                segm_mask=segm_for_vis,
                filename=f"{scene_id}_cotracker",
                query_frame=0,
            )
            print(f"  Saved → {args.save_dir}/{scene_id}_cotracker.mp4")


if __name__ == "__main__":
    main()
