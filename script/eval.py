import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import sys
import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'external/RAFT/core'))
sys.path.append(os.path.join(BASE_DIR, '..'))

from Model.Dataset import Mirror3DDataset
from Model.model import *

def _set_seed(seed):
    import random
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

def normals_to_rgb(n_chw):
    n = n_chw.astype(np.float32)
    n = np.clip(n, -1.0, 1.0)
    rgb = (n + 1.0) * 0.5
    rgb = np.transpose(rgb, (1, 2, 0))
    return np.clip(rgb, 0.0, 1.0)

def angular_error_deg(pred_nchw, gt_nchw, mask_n1hw=None, eps=1e-6):
    p = pred_nchw.astype(np.float32)
    g = gt_nchw.astype(np.float32)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    dot = np.sum(p * g, axis=1, keepdims=True)
    dot = np.clip(dot, -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    if mask_n1hw is not None:
        ang = np.where(mask_n1hw > 0.5, ang, np.nan)
    return ang

def load_ckpt_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = WholeModel(
        encoder=VGGTVisualEncoderWrapper(
            vggt=VGGT.from_pretrained("facebook/VGGT-1B"),
            freeze_encoder=True,
            unfreeze_camera_head=True,
            unfreeze_point_head=True,
            unfreeze_depth_head=True,
            unfreeze_track_head=True,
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

def evaluate(model, dataloader, device, save_dir, error_vmax, visualize=False):
    model.eval()
    normal_errors = []
    mask_iou = []

    with torch.no_grad():
        for batch_idx, batch in tqdm.tqdm(enumerate(dataloader), total=len(dataloader), desc="Evaluating"):
            batch = _move_to_device(batch, device)
            
            rgb = batch["rgb_frames"]
            gt = batch["gt_normals"]
            mask = batch["mask"] 
            pose_in = batch.get("pose", None)

            B, S, C, H, W = rgb.shape

            gt = gt.view(B, S, 3, H, W)
            mask = mask.view(B, S, 1, H, W)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                prediction = model(rgb, grid_size=50, use_gt_camera=(pose_in is not None), gt_camera_params=pose_in)

            pred_normals = prediction["normal"].float().view(B * S, 3, H, W)
            mask_logits = prediction["mask_logits"].float().view(B * S, 1, H, W)
            gt_n = gt.view(B * S, 3, H, W)
            gt_m = mask.view(B * S, 1, H, W)
            rgb_flat = rgb.view(B * S, 3, H, W)

            pred_n = F.normalize(pred_normals, p=2, dim=1)
            gt_n = F.normalize(gt_n, p=2, dim=1)

            pred_n_np = pred_n.cpu().numpy()
            gt_n_np = gt_n.cpu().numpy()
            gt_m_np = gt_m.cpu().numpy()

            ang = angular_error_deg(pred_n_np, gt_n_np, gt_m_np)
            normal_errors.append(ang.reshape(ang.shape[0], -1))

            pred_m_bin = (torch.sigmoid(mask_logits) > 0.5).float()
            gt_m_bin = (gt_m > 0.5).float()
            inter = (pred_m_bin * gt_m_bin).sum(dim=[1,2,3])
            union = (pred_m_bin + gt_m_bin - pred_m_bin * gt_m_bin).sum(dim=[1,2,3]) + 1e-6
            iou = inter / union
            mask_iou.append(iou.cpu().numpy())

            if visualize and batch_idx == 0:
                N_vis = min(4, B * S)
                fig = plt.figure(figsize=(16, N_vis * 4))
                
                rgb_vis_np = rgb_flat[:N_vis].cpu().numpy()
                gt_n_vis = gt_n_np[:N_vis]
                pred_n_vis = pred_n_np[:N_vis]
                mask_vis = gt_m_np[:N_vis]
                ang_vis = ang[:N_vis]

                for i in range(N_vis):
                    mae = float(np.nanmean(ang_vis[i]))
                    
                    rgb_i = np.transpose(rgb_vis_np[i], (1, 2, 0))
                    rgb_i = np.clip(rgb_i, 0.0, 1.0)
                    gt_rgb = normals_to_rgb(gt_n_vis[i])
                    pred_rgb = normals_to_rgb(pred_n_vis[i])
                    err_img = ang_vis[i, 0]

                    ax = fig.add_subplot(N_vis, 4, i * 4 + 1)
                    ax.imshow(rgb_i)
                    ax.set_title(f"RGB [{i}]")
                    ax.axis("off")

                    ax = fig.add_subplot(N_vis, 4, i * 4 + 2)
                    ax.imshow(gt_rgb)
                    ax.set_title("Normal GT")
                    ax.axis("off")

                    ax = fig.add_subplot(N_vis, 4, i * 4 + 3)
                    ax.imshow(pred_rgb)
                    ax.set_title("Normal Pred")
                    ax.axis("off")

                    ax = fig.add_subplot(N_vis, 4, i * 4 + 4)
                    im = ax.imshow(err_img, vmin=0.0, vmax=error_vmax)
                    ax.set_title(f"Error (deg)\nMAE={mae:.3f}")
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                fig.tight_layout()
                out_path = os.path.join(save_dir, "eval_vis.png")
                fig.savefig(out_path, dpi=200)
                plt.close(fig)

    normal_errors = np.concatenate(normal_errors)
    results = {
        "normal_mae": float(np.nanmean(normal_errors)),
        "normal_rmse": float(np.sqrt(np.nanmean(normal_errors**2))),
    }

    if len(mask_iou) > 0:
        mask_iou = np.concatenate(mask_iou)
        results["mask_iou"] = float(np.mean(mask_iou))

    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data_root", type=str, default="/rhf/yl366/Mirror3D/")
    p.add_argument("--split", type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h", type=int, default=336)
    p.add_argument("--target_w", type=int, default=336)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--max_frames", type=int, default=20)
    p.add_argument("--min_frames", type=int, default=2)
    p.add_argument("--save_dir", type=str, default="/home/yl366/eval_results/")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--error_vmax", type=float, default=30.0)
    p.add_argument("--visualize", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = load_ckpt_model(args.ckpt, device)

    ds = Mirror3DDataset(
        processed_dir=args.data_root,
        target_size=(args.target_h, args.target_w),
        is_train=(args.split == "train"),
        max_frames=args.max_frames,
        min_frames=args.min_frames
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    results = evaluate(model, loader, device, args.save_dir, args.error_vmax, args.visualize)
    print("\nEvaluation Results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()