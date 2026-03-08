import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'external/RAFT/core'))
sys.path.append(os.path.join(BASE_DIR, '..'))

from Model.Dataset import Mirror3DDataset
from Model.model import UNetMultiFrameNormals


def _set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _move_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out

def _normalize_normals_chw(x, eps=1e-6):
    return F.normalize(x, p=2, dim=1, eps=eps)

def _reshape_pred_to_frames(pred_bhwc, num_frames):
    b, h, w, c = pred_bhwc.shape
    if c != 3 * num_frames:
        raise ValueError(f"pred channels={c} does not match 3*num_frames={3*num_frames}")
    pred = pred_bhwc.view(b, h, w, num_frames, 3)
    return pred

def _select_ref_frame(pred_bhwc_or_bhwf3, ref_idx):
    if pred_bhwc_or_bhwf3.dim() == 4:
        return pred_bhwc_or_bhwf3
    return pred_bhwc_or_bhwf3[:, :, :, ref_idx, :]

def _ensure_model_out_channels(model, out_channels):
    if not hasattr(model, "outc"):
        raise ValueError("model must have attribute `outc` (nn.Conv2d)")
    conv = model.outc
    if conv.out_channels == out_channels:
        return model
    new_conv = torch.nn.Conv2d(conv.in_channels, out_channels, kernel_size=1, bias=True).to(conv.weight.device)
    torch.nn.init.kaiming_normal_(new_conv.weight, nonlinearity="linear")
    if new_conv.bias is not None:
        torch.nn.init.zeros_(new_conv.bias)
    model.outc = new_conv
    return model

def _forward_model(model, rgb_frames, mask, pose, flow):
    return model(rgb_frames=rgb_frames, masks=mask, pose=pose, flow=flow)


def flow_to_rgb(flow_hw2, clip_flow=None):
    f = flow_hw2.astype(np.float32)
    fx = f[..., 0]
    fy = f[..., 1]
    mag = np.sqrt(fx * fx + fy * fy)
    ang = np.arctan2(fy, fx)

    valid = np.isfinite(mag)
    if clip_flow is None:
        denom = np.percentile(mag[valid], 99) if np.any(valid) else 1.0
        denom = max(1e-6, float(denom))
    else:
        denom = max(1e-6, float(clip_flow))

    h = (ang + np.pi) / (2.0 * np.pi)
    s = np.clip(mag / denom, 0.0, 1.0)
    v = s

    i = np.floor(h * 6.0).astype(np.int32)
    f_ = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - f_ * s)
    t = v * (1.0 - (1.0 - f_) * s)

    i_mod = i % 6
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    m = i_mod == 0
    r[m], g[m], b[m] = v[m], t[m], p[m]
    m = i_mod == 1
    r[m], g[m], b[m] = q[m], v[m], p[m]
    m = i_mod == 2
    r[m], g[m], b[m] = p[m], v[m], t[m]
    m = i_mod == 3
    r[m], g[m], b[m] = p[m], q[m], v[m]
    m = i_mod == 4
    r[m], g[m], b[m] = t[m], p[m], v[m]
    m = i_mod == 5
    r[m], g[m], b[m] = v[m], p[m], q[m]

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def normals_to_rgb(n_hw3):
    n = n_hw3.astype(np.float32)
    n = np.clip(n, -1.0, 1.0)
    return np.clip((n + 1.0) * 0.5, 0.0, 1.0)


def angular_error_deg(pred_hw3, gt_hw3, mask_hw=None, eps=1e-6):
    p = pred_hw3.astype(np.float32)
    g = gt_hw3.astype(np.float32)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + eps)
    dot = np.sum(p * g, axis=-1)
    dot = np.clip(dot, -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    if mask_hw is not None:
        ang = np.where(mask_hw > 0.5, ang, np.nan)
    return ang


def load_ckpt_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args_in = ckpt.get("args", {})
    num_frames = int(args_in.get("num_frames", 2))
    use_flow = bool(args_in.get("use_flow", False)) and (num_frames > 1)
    use_mask = bool(args_in.get("use_mask", True))
    use_pose = (num_frames > 1)

    print(num_frames, use_flow, use_mask, use_pose)

    model = UNetMultiFrameNormals(
        num_frames=num_frames,
        in_rgb_ch=3,
        use_mask=use_mask,
        use_pose=use_pose,
        pose_dim=6,
        pose_embed_ch=64,
        use_flow=use_flow,
        flow_in_ch=2,
        flow_embed_ch=64,
        base_ch=64,
        bilinear=True,
        norm=True,
        fuse_mask_mode="ref",
    )

    model = _ensure_model_out_channels(model, out_channels=3 * num_frames)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, args_in


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h", type=int, default=336)
    p.add_argument("--target_w", type=int, default=336)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_dir", type=str, default="./eval_vis_onebatch")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--error_vmax", type=float, default=30.0)
    p.add_argument("--clip_flow", type=float, default=None)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, train_args = load_ckpt_model(args.ckpt, device)
    num_frames = int(train_args.get("num_frames", 2))
    use_flow = bool(train_args.get("use_flow", False)) and (num_frames > 1)
    use_mask = bool(train_args.get("use_mask", True))

    ds = Mirror3DDataset(
        DIR=args.data_root,
        target_size=(args.target_h, args.target_w),
        is_train=(args.split == "train"),
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    batch = next(iter(loader))
    rgb = batch["rgb_frames"].to(device, non_blocking=True)
    gt = batch["gt_normals"]
    mask = batch.get("mask", None)
    pose = batch.get("pose", None)
    flow = batch.get("flow", None)

    if num_frames == 1:
        rgb_in = rgb[:, :3]
        pose_in = None
        flow_in = None
    else:
        rgb_in = rgb[:, : (3 * num_frames)]
        pose_in = pose.to(device, non_blocking=True) if pose is not None else None
        flow_in = flow.to(device, non_blocking=True) if (use_flow and flow is not None) else None

    mask_in = None
    if use_mask:
        if mask is None:
            raise ValueError("mask required but missing in batch")
    if mask.dim() == 3:
        mask_in = mask.unsqueeze(1)
    else:
        mask_in = mask
    mask_in = mask_in.to(device, non_blocking=True)

    with torch.no_grad():
        pred_bhwc = model(rgb_frames=rgb_in, masks=mask_in, pose=pose_in, flow=flow_in)

    b, h, w, c = pred_bhwc.shape
    if c == 3:
        pred_ref = pred_bhwc
    else:
        if c != 3 * num_frames:
            raise ValueError(f"Unexpected pred channels: {c}, expected 3 or {3*num_frames}")
        pred_ref = pred_bhwc.view(b, h, w, num_frames, 3)[:, :, :, num_frames - 1, :]

    if gt.dim() == 4 and gt.shape[1] == 3:
        gt_bhwc = gt.permute(0, 2, 3, 1).contiguous()
    elif gt.dim() == 4 and gt.shape[-1] == 3:
        gt_bhwc = gt.contiguous()
    else:
        raise ValueError(f"gt_normals must be (B,3,H,W) or (B,H,W,3), got {tuple(gt.shape)}")

    pred_np = pred_ref.detach().float().cpu().numpy()
    gt_np = gt_bhwc.detach().float().cpu().numpy()

    mask_np = None
    if mask is not None:
        m = mask.detach().float().cpu().numpy()
        if m.ndim == 4 and m.shape[1] == 1:
            m = m[:, 0]
        mask_np = m

    flow_np = None
    if flow is not None:
        f = flow.detach().float().cpu().numpy()
        flow_np = np.transpose(f, (0, 2, 3, 1))

    rgb_np = rgb.detach().float().cpu().numpy()
    rgb_ref_np = []
    for i in range(b):
        if rgb_np.shape[1] >= 3 * num_frames:
            ref = rgb_np[i, 3 * (num_frames - 1) : 3 * num_frames]
        else:
            ref = rgb_np[i, :3]
        rgb_ref_np.append(np.transpose(ref, (1, 2, 0)))
    rgb_ref_np = np.stack(rgb_ref_np, axis=0)
    rgb_ref_np = np.clip(rgb_ref_np, 0.0, 1.0)

    nrows = b
    ncols = 5
    fig = plt.figure(figsize=(5 * ncols, 4 * nrows))

    mae_list = []
    for i in range(b):
        gt_i = gt_np[i]
        pred_i = pred_np[i]
        m_i = mask_np[i] if mask_np is not None else None
        err = angular_error_deg(pred_i, gt_i, m_i)
        mae = float(np.nanmean(err))
        mae_list.append(mae)

        rgb_i = rgb_ref_np[i]
        flow_i_rgb = None
        if flow_np is not None:
            fi = flow_np[i]
            if m_i is not None:
                fi = np.where(m_i[..., None] > 0.5, fi, np.nan)
            flow_i_rgb = flow_to_rgb(fi, clip_flow=args.clip_flow)

        gt_rgb = normals_to_rgb(gt_i)
        pred_rgb = normals_to_rgb(pred_i)

        ax = fig.add_subplot(nrows, ncols, i * ncols + 1)
        ax.imshow(rgb_i)
        ax.set_title(f"RGB ref [{i}]")
        ax.axis("off")

        ax = fig.add_subplot(nrows, ncols, i * ncols + 2)
        if flow_i_rgb is None:
            ax.text(0.5, 0.5, "No flow", ha="center", va="center")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        else:
            ax.imshow(flow_i_rgb)
        ax.set_title("Flow")
        ax.axis("off")

        ax = fig.add_subplot(nrows, ncols, i * ncols + 3)
        ax.imshow(gt_rgb)
        ax.set_title("Normal GT")
        ax.axis("off")

        ax = fig.add_subplot(nrows, ncols, i * ncols + 4)
        ax.imshow(pred_rgb)
        ax.set_title("Normal Pred")
        ax.axis("off")

        ax = fig.add_subplot(nrows, ncols, i * ncols + 5)
        im = ax.imshow(err, vmin=0.0, vmax=args.error_vmax)
        ax.set_title(f"Error (deg)\nMAE={mae:.3f}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path = os.path.join(args.save_dir, "one_batch_vis.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    with open(os.path.join(args.save_dir, "one_batch_summary.txt"), "w") as f:
        f.write(f"ckpt: {args.ckpt}\n")
        f.write(f"data_root: {args.data_root}\n")
        f.write(f"split: {args.split}\n")
        f.write(f"batch_size: {args.batch_size}\n")
        f.write(f"num_frames: {num_frames}\n")
        f.write(f"use_mask: {use_mask}\n")
        f.write(f"use_flow: {use_flow}\n")
        f.write(f"mean_MAE_deg(one_batch): {float(np.mean(mae_list)):.6f}\n")
        f.write(f"median_MAE_deg(one_batch): {float(np.median(mae_list)):.6f}\n")


if __name__ == "__main__":
    main()