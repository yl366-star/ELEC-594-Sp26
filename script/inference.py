import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "external/RAFT/core"))
sys.path.append(os.path.join(BASE_DIR, ".."))

from Model.model import *


def normals_to_rgb(n_chw):
    n = n_chw.astype(np.float32)
    n = np.clip(n, -1.0, 1.0)
    rgb = (n + 1.0) * 0.5
    rgb = np.transpose(rgb, (1, 2, 0))
    return np.clip(rgb, 0.0, 1.0)


def load_ckpt_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = WholeModel(
        encoder=VGGTVisualEncoderWrapper(
            vggt=VGGT.from_pretrained("facebook/VGGT-1B"),
            freeze_encoder=True,
            unfreeze_camera_head=False,
            unfreeze_point_head=False,
            unfreeze_depth_head=False,
            unfreeze_track_head=False,
        ),
        patch_size=14,
        patch_start_idx=5,
    ).to(device)

    state = ckpt["model"] if "model" in ckpt else ckpt
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def collect_images(data_root):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = [p for p in Path(data_root).iterdir() if p.is_file() and p.suffix.lower() in exts]
    paths = sorted(paths)
    if len(paths) == 0:
        raise ValueError(f"No image files found in {data_root}")
    return paths


def load_all_images_as_sequence(img_paths, target_h, target_w):
    frames = []
    rgb_np_list = []
    for p in img_paths:
        img = Image.open(p).convert("RGB")
        img = img.transpose(Image.ROTATE_270)
        img = img.resize((target_h, target_w), Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) / 255.0
        rgb_np_list.append(arr)
        frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    rgb_frames = torch.stack(frames, dim=0).unsqueeze(0)
    return rgb_frames, rgb_np_list


def save_visualization(ref_rgb, mask_prob, normal_chw, save_path):
    normal_rgb = normals_to_rgb(normal_chw)
    mask_bin = (mask_prob > 0.5).astype(np.float32)
    masked_normal = normal_rgb * mask_bin[..., None]

    fig = plt.figure(figsize=(16, 4))

    ax = fig.add_subplot(1, 4, 1)
    ax.imshow(np.clip(ref_rgb, 0.0, 1.0))
    ax.set_title("Reference RGB")
    ax.axis("off")

    ax = fig.add_subplot(1, 4, 2)
    im = ax.imshow(mask_prob, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title("Mask Prob")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(1, 4, 3)
    ax.imshow(normal_rgb)
    ax.set_title("Normal")
    ax.axis("off")

    ax = fig.add_subplot(1, 4, 4)
    ax.imshow(masked_normal)
    ax.set_title("Masked Normal")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--target_h", type=int, default=336)
    parser.add_argument("--target_w", type=int, default=336)
    parser.add_argument("--ref_index", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_ckpt_model(args.ckpt, device)

    img_paths = collect_images(args.data_root)
    rgb_frames, rgb_np_list = load_all_images_as_sequence(img_paths, args.target_h, args.target_w)

    rgb_frames = rgb_frames.to(device, non_blocking=True)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            prediction = model(rgb_frames, grid_size=50, use_gt_camera=False, gt_camera_params=None)

    pred_normals = prediction["normal"].float()
    mask_logits = prediction["mask_logits"].float()

    pred_normals = F.normalize(pred_normals, p=2, dim=2)
    pred_mask_prob = torch.sigmoid(mask_logits)

    S = rgb_frames.shape[1]
    ref_index = args.ref_index
    if ref_index < 0:
        ref_index = S + ref_index
    ref_index = max(0, min(ref_index, S - 1))

    ref_rgb = rgb_np_list[ref_index]
    pred_normal_ref = pred_normals[0, ref_index].detach().cpu().numpy()
    pred_mask_prob_ref = pred_mask_prob[0, ref_index, 0].detach().cpu().numpy()

    np.save(os.path.join(args.save_dir, "mask_prob.npy"), pred_mask_prob_ref)
    np.save(os.path.join(args.save_dir, "normal.npy"), pred_normal_ref)

    Image.fromarray((np.clip(ref_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
        os.path.join(args.save_dir, "reference_rgb.png")
    )
    Image.fromarray((np.clip(pred_mask_prob_ref, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
        os.path.join(args.save_dir, "mask_prob.png")
    )
    Image.fromarray((normals_to_rgb(pred_normal_ref) * 255.0).astype(np.uint8)).save(
        os.path.join(args.save_dir, "normal.png")
    )

    save_visualization(
        ref_rgb=ref_rgb,
        mask_prob=pred_mask_prob_ref,
        normal_chw=pred_normal_ref,
        save_path=os.path.join(args.save_dir, "vis.png"),
    )


if __name__ == "__main__":
    main()