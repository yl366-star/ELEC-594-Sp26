"""
Visualize VGGT point tracking results on Mirror3D scenes using a
CoTracker3-style Visualizer.

Usage:
    CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 python script/visualize_tracks.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --save_dir /home/yl366/Weingartenmap_patch/track_vis \
        --num_samples 3 --num_frames 20 --grid_size 30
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
from matplotlib import cm
from PIL import Image, ImageDraw
import imageio
from torch.utils.data import DataLoader

from Model.Dataset import Mirror3DDataset
from Model.VGGT import VGGTVisualEncoderWrapper
from vggt.models.vggt import VGGT


# ─────────────────────────────────────────────────────────────────────────────
# Drawing primitives (CoTracker3 style)
# ─────────────────────────────────────────────────────────────────────────────

def draw_circle(img: Image.Image, coord, radius: int, color, visible: bool = True,
                color_alpha: int = 255) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    x, y = int(coord[0]), int(coord[1])
    r = radius
    fill = (int(color[0]), int(color[1]), int(color[2]), color_alpha if visible else color_alpha // 3)
    outline = (255, 255, 255, color_alpha)
    draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=fill, outline=outline, width=1)
    return img


def draw_line(img: Image.Image, coord_a, coord_b, color, width: int = 2) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    draw.line([coord_a, coord_b],
              fill=(int(color[0]), int(color[1]), int(color[2]), 200),
              width=width)
    return img


def add_weighted(src1, alpha, src2, beta, gamma):
    return np.clip(src1 * alpha + src2 * beta + gamma, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# CoTracker3-style Visualizer
# ─────────────────────────────────────────────────────────────────────────────

class Visualizer:
    def __init__(self, save_dir="./results", grayscale=False, pad_value=0,
                 fps=8, mode="rainbow", linewidth=2, show_first_frame=5,
                 tracks_leave_trace=10):
        self.mode = mode
        self.save_dir = save_dir
        self.color_map = cm.get_cmap("gist_rainbow" if mode == "rainbow" else mode)
        self.show_first_frame = show_first_frame
        self.grayscale = grayscale
        self.tracks_leave_trace = tracks_leave_trace
        self.pad_value = pad_value
        self.linewidth = linewidth
        self.fps = fps

    def visualize(self, video, tracks, visibility=None, segm_mask=None,
                  filename="video", query_frame=0, opacity=1.0):
        """
        video      : (B, T, C, H, W)  uint8 or float [0,255]
        tracks     : (B, T, N, 2)     pixel coords [x, y]
        visibility : (B, T, N)        bool/float
        segm_mask  : (B, H, W)        optional binary mask for colouring
        """
        pv = self.pad_value
        video = F.pad(video.float(), (pv, pv, pv, pv), "constant", 255)
        tracks = tracks + pv
        color_alpha = int(opacity * 255)

        res = self.draw_tracks_on_video(video, tracks, visibility, segm_mask,
                                        query_frame, color_alpha)
        self.save_video(res, filename)
        return res

    def save_video(self, video, filename):
        os.makedirs(self.save_dir, exist_ok=True)
        save_path = os.path.join(self.save_dir, f"{filename}.mp4")
        frames = list(video.unbind(1))
        frames = [f[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8) for f in frames]
        writer = imageio.get_writer(save_path, fps=self.fps, macro_block_size=1)
        shown = [frames[0]] * self.show_first_frame + frames[1:]
        for frame in shown:
            writer.append_data(frame)
        writer.close()
        print(f"  Saved → {save_path}")

    def draw_tracks_on_video(self, video, tracks, visibility, segm_mask,
                              query_frame, color_alpha):
        B, T, C, H, W = video.shape
        _, _, N, _ = tracks.shape

        frames_np = video[0].permute(0, 2, 3, 1).byte().detach().cpu().numpy()  # (T,H,W,3)
        tracks_np = tracks[0].long().detach().cpu().numpy()                       # (T,N,2)

        res = [f.copy() for f in frames_np]

        # ── assign colours by initial y-position (rainbow) ──────────────────
        vector_colors = np.zeros((T, N, 3))
        if segm_mask is not None:
            # colour mirror tracks differently from background tracks
            coords = tracks_np[query_frame]                          # (N, 2)
            mask_np = segm_mask[0].cpu().numpy()                     # (H, W)
            xi = np.clip(coords[:, 0], 0, W - 1)
            yi = np.clip(coords[:, 1], 0, H - 1)
            on_mirror = mask_np[yi, xi] > 0.5

            y_min = tracks_np[query_frame, on_mirror, 1].min() if on_mirror.any() else 0
            y_max = tracks_np[query_frame, on_mirror, 1].max() if on_mirror.any() else H
            norm = plt.Normalize(y_min, y_max)
            for n in range(N):
                if on_mirror[n]:
                    color = self.color_map(norm(tracks_np[query_frame, n, 1]))
                    vector_colors[:, n] = np.array(color[:3]) * 255
                else:
                    vector_colors[:, n] = 180   # gray for off-mirror
        else:
            y_min = tracks_np[query_frame, :, 1].min()
            y_max = tracks_np[query_frame, :, 1].max()
            norm = plt.Normalize(y_min, y_max)
            for n in range(N):
                color = self.color_map(norm(tracks_np[query_frame, n, 1]))
                vector_colors[:, n] = np.array(color[:3]) * 255

        # ── draw trailing lines ──────────────────────────────────────────────
        if self.tracks_leave_trace != 0:
            for t in range(query_frame + 1, T):
                first = max(0, t - self.tracks_leave_trace) if self.tracks_leave_trace >= 0 else 0
                curr_tracks = tracks_np[first:t + 1]
                curr_colors = vector_colors[first:t + 1]
                res[t] = self._draw_pred_tracks(res[t], curr_tracks, curr_colors)

        # ── draw dots ────────────────────────────────────────────────────────
        for t in range(T):
            img = Image.fromarray(np.uint8(res[t]))
            for i in range(N):
                coord = (tracks_np[t, i, 0], tracks_np[t, i, 1])
                vis = bool(visibility[0, t, i]) if visibility is not None else True
                if 0 < coord[0] < W and 0 < coord[1] < H:
                    img = draw_circle(img, coord,
                                      radius=self.linewidth * 2,
                                      color=vector_colors[t, i],
                                      visible=vis,
                                      color_alpha=color_alpha)
            res[t] = np.array(img)

        if self.show_first_frame > 0:
            res = [res[0]] * self.show_first_frame + res[1:]

        return torch.from_numpy(np.stack(res)).permute(0, 3, 1, 2)[None].byte()

    def _draw_pred_tracks(self, rgb, tracks, vector_colors):
        """tracks: (trace_len, N, 2); draw fading lines."""
        T, N, _ = tracks.shape
        img = Image.fromarray(np.uint8(rgb))
        for s in range(T - 1):
            alpha = (s / max(T, 1)) ** 2
            original = img.copy()
            for i in range(N):
                a = (int(tracks[s,     i, 0]), int(tracks[s,     i, 1]))
                b = (int(tracks[s + 1, i, 0]), int(tracks[s + 1, i, 1]))
                if a[0] > 0 and a[1] > 0 and b[0] > 0 and b[1] > 0:
                    img = draw_line(img, a, b, vector_colors[s, i], self.linewidth)
            if self.tracks_leave_trace > 0:
                img = Image.fromarray(add_weighted(np.array(img), alpha,
                                                   np.array(original), 1 - alpha, 0))
        return np.array(img)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def unnorm_rgb(t):
    """(3,H,W) ImageNet-normalised tensor → (H,W,3) uint8."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t.cpu().float() * std + mean).clamp(0, 1) * 255).byte()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   type=str, default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--save_dir",    type=str, default="/home/yl366/Weingartenmap_patch/track_vis")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--num_frames",  type=int, default=20)
    parser.add_argument("--grid_size",   type=int, default=30,
                        help="Grid density for VGGT query points (grid_size x grid_size)")
    parser.add_argument("--device",      type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load frozen VGGT encoder only ──────────────────────────────────────
    print("Loading VGGT encoder...")
    encoder = VGGTVisualEncoderWrapper(
        vggt=VGGT.from_pretrained("facebook/VGGT-1B"),
        freeze_encoder=True,
    ).to(device).eval()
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

            rgb   = batch["rgb_frames"].to(device)   # (1, S, 3, H, W)  normalised
            mask  = batch["mask"]                    # (1, S, H, W)
            B, S, C, H, W = rgb.shape

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                enc = encoder(rgb, grid_size=args.grid_size)

            tracks_raw = enc["track"].float().cpu()   # (1, S, N, 2)  pixel coords
            vis_raw    = enc["vis"].float().cpu()      # (1, S, N)
            conf_raw   = enc["conf"].float().cpu()     # (1, S, N)

            N = tracks_raw.shape[2]
            print(f"  frames={S}  track_points={N}  "
                  f"vis_mean={vis_raw.mean():.3f}  conf_mean={conf_raw.mean():.3f}")

            # ── print track stats ────────────────────────────────────────
            disp  = tracks_raw - tracks_raw[:, 0:1]        # displacement from frame 0
            flow  = disp.norm(dim=-1)                       # (1, S, N)
            print(f"  Flow magnitude (px):")
            print(f"    overall  mean={flow.mean():.2f}  max={flow.max():.2f}  "
                  f"p50={flow.median():.2f}  p95={torch.quantile(flow, 0.95):.2f}")

            # on-mirror stats
            mask0   = mask[0, 0].numpy()                   # (H, W)
            tx = tracks_raw[0, 0, :, 0].long().clamp(0, W - 1).numpy()
            ty = tracks_raw[0, 0, :, 1].long().clamp(0, H - 1).numpy()
            on_mirror = mask0[ty, tx] > 0.5
            if on_mirror.any():
                flow_on = flow[0, :, on_mirror]
                print(f"    on-mirror mean={flow_on.mean():.2f}  max={flow_on.max():.2f}")

            # ── build uint8 video tensor (1, S, 3, H, W) ────────────────
            frames_uint8 = torch.stack([unnorm_rgb(rgb[0, t]) for t in range(S)], dim=0)
            video_tensor = frames_uint8.unsqueeze(0).float()   # (1, S, 3, H, W)

            # ── visualize all tracks ─────────────────────────────────────
            vis.visualize(
                video=video_tensor.clone(),
                tracks=tracks_raw.clone(),
                visibility=(vis_raw > 0.5),
                filename=f"{scene_id}_all_tracks",
            )

            # ── visualize mirror-only tracks (coloured) vs background (gray) ──
            segm_for_vis = mask[0, 0].unsqueeze(0)   # (1, H, W)
            vis.visualize(
                video=video_tensor.clone(),
                tracks=tracks_raw.clone(),
                visibility=(vis_raw > 0.5),
                segm_mask=segm_for_vis,
                filename=f"{scene_id}_mirror_vs_bg",
            )

            # ── save a static summary frame (frame 0 with track starts) ──
            img0 = Image.fromarray(frames_uint8[0].permute(1, 2, 0).numpy())
            draw = ImageDraw.Draw(img0, "RGBA")
            for n in range(N):
                x0, y0 = int(tracks_raw[0, 0, n, 0]), int(tracks_raw[0, 0, n, 1])
                xf, yf = int(tracks_raw[0, -1, n, 0]), int(tracks_raw[0, -1, n, 1])
                color = (0, 200, 0, 180) if on_mirror[n] else (180, 180, 180, 100)
                draw.ellipse([(x0-3, y0-3), (x0+3, y0+3)], fill=color)
                draw.line([(x0, y0), (xf, yf)], fill=color, width=1)
            img0.save(os.path.join(args.save_dir, f"{scene_id}_frame0_trails.png"))
            print(f"  Saved frame-0 trail map.")


if __name__ == "__main__":
    main()
