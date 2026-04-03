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
from Model.model import *
from Model.Loss import *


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



def normals_to_rgb(n_chw):
    n = n_chw.astype(np.float32)
    n = np.clip(n, -1.0, 1.0)
    rgb = (n + 1.0) * 0.5
    rgb = np.transpose(rgb, (1, 2, 0))
    return np.clip(rgb, 0.0, 1.0)


def angular_error_deg(pred_chw, gt_chw, mask_hw=None, eps=1e-6):
    p = pred_chw.astype(np.float32)
    g = gt_chw.astype(np.float32)

    p = p / (np.linalg.norm(p, axis=0, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=0, keepdims=True) + eps)

    dot = np.sum(p * g, axis=0)
    dot = np.clip(dot, -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))

    if mask_hw is not None:
        ang = np.where(mask_hw > 0.5, ang, np.nan)
    return ang


def load_ckpt_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model =  MultiTaskMirrorNet(
        backbone_hf_name="depth-anything/da3-large",
        device=device,
        export_feat_layers=(5, 11, 17, 23),
        use_camera_tokens=False,
        ref_view_strategy="saddle_balanced",
    ).to(device)

    state = ckpt["model"] if "model" in ckpt else ckpt
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

def evaluate(model, dataloader, device, visualize=False):
    model.eval()

    normal_errors = []
    mask_iou = []
    pose_rot_err = []
    pose_trans_err = []

    with torch.no_grad():
        for batch in dataloader:
            batch = _move_to_device(batch, device)

            out = model(batch["rgb_frames"])

            pred_n = F.normalize(out["normal"], dim=1)
            gt_n = F.normalize(batch["gt_normals"], dim=1)

            gt_n = gt_n[:, :3, :, :]

            pred_mask = out["mask_logits"]
            gt_mask = batch["mask"]

            gt_mask = gt_mask[:, :1, :, :]


            ang = angular_error_deg(pred_n.cpu().numpy(), gt_n.cpu().numpy(), gt_mask.cpu().numpy())
            print(f"Batch normal MAE: {np.mean(ang):.4f} deg")

            normal_errors.append(ang.reshape(ang.shape[0], -1))

            pred_m = (torch.sigmoid(pred_mask) > 0.5).float()
            gt_m = (gt_mask > 0.5).float()

            inter = (pred_m * gt_m).sum(dim=[1,2,3])
            union = (pred_m + gt_m - pred_m * gt_m).sum(dim=[1,2,3]) + 1e-6
            iou = inter / union
            mask_iou.append(iou.detach().cpu().numpy())

            pred_pose = out["poses"]
            gt_pose = batch["pose"]

            pred_q = pred_pose[..., :4]
            pred_t = pred_pose[..., 4:]

            R_pred = quaternion_to_matrix_wxyz(pred_q)
            R_gt = gt_pose[..., :3, :3]
            t_gt = gt_pose[..., :3, 3]

            R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
            trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
            cos = ((trace - 1.0) / 2.0).clamp(-1 + 1e-6, 1 - 1e-6)
            rot_err = torch.rad2deg(torch.acos(cos))

            trans_err = torch.norm(pred_t - t_gt, dim=-1)

            pose_rot_err.append(rot_err.detach().cpu().numpy())
            pose_trans_err.append(trans_err.detach().cpu().numpy())

            out = out.cpu().numpy()
            # save out 

            if visualize:
                # visualize one batch
                b = batch["rgb_frames"].shape[0]
                nrows = b
                ncols = 4
                fig = plt.figure(figsize=(ncols * 4, nrows * 4))

                rgb_ref_np = batch["rgb_frames"][:, -3:, :, :].cpu().numpy()

                gt_np = gt_n.cpu().numpy()
                pred_np = pred_n.cpu().numpy()
                mask_np = gt_mask.cpu().numpy()

                for i in range(b):
                    gt_i = gt_np[i]
                    pred_i = pred_np[i]
                    m_i = mask_np[i] if mask_np is not None else None
                    err = angular_error_deg(pred_i, gt_i, m_i)
                    mae = float(np.nanmean(err))

                    rgb_i = rgb_ref_np[i]
                    
                    gt_rgb = normals_to_rgb(gt_i)
                    pred_rgb = normals_to_rgb(pred_i)

                    ax = fig.add_subplot(nrows, ncols, i * ncols + 1)
                    ax.imshow(rgb_i)
                    ax.set_title(f"RGB ref [{i}]")
                    ax.axis("off")

                    ax = fig.add_subplot(nrows, ncols, i * ncols + 3)
                    ax.imshow(gt_rgb)
                    ax.set_title("Normal GT")
                    ax.axis("off")

                    ax = fig.add_subplot(nrows, ncols, i * ncols + 4)
                    ax.imshow(pred_rgb)
                    ax.set_title("Normal Pred")
                    ax.axis("off")

                    ax = fig.add_subplot(nrows, ncols, i * ncols + 2)
                    im = ax.imshow(err, vmin=0.0, vmax=30.0)
                    ax.set_title(f"Error (deg)\nMAE={mae:.3f}")
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                fig.tight_layout()
                out_path = os.path.join(args.save_dir, f"batch_vis_{i}.png")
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

    if len(pose_rot_err) > 0:
        pose_rot_err = np.concatenate(pose_rot_err)
        pose_trans_err = np.concatenate(pose_trans_err)

        results["pose_rot_deg"] = float(np.nanmean(pose_rot_err))
        results["pose_trans_l2"] = float(np.nanmean(pose_trans_err))

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h", type=int, default=336)
    p.add_argument("--target_w", type=int, default=336)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_dir", type=str, default="./rhf/yl366/eval_results/MirrorNormal")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--error_vmax", type=float, default=30.0)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = load_ckpt_model(args.ckpt, device)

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

    results = evaluate(model, loader, device)
    print("Evaluation Results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")




if __name__ == "__main__":
    main()



    # for i in range(b):
    #     gt_i = gt_np[i]
    #     pred_i = pred_np[i]
    #     m_i = mask_np[i] if mask_np is not None else None
    #     err = angular_error_deg(pred_i, gt_i, m_i)
    #     mae = float(np.nanmean(err))
    #     mae_list.append(mae)

    #     rgb_i = rgb_ref_np[i]
        
    #     gt_rgb = normals_to_rgb(gt_i)
    #     pred_rgb = normals_to_rgb(pred_i)

    #     ax = fig.add_subplot(nrows, ncols, i * ncols + 1)
    #     ax.imshow(rgb_i)
    #     ax.set_title(f"RGB ref [{i}]")
    #     ax.axis("off")

    #     ax = fig.add_subplot(nrows, ncols, i * ncols + 3)
    #     ax.imshow(gt_rgb)
    #     ax.set_title("Normal GT")
    #     ax.axis("off")

    #     ax = fig.add_subplot(nrows, ncols, i * ncols + 4)
    #     ax.imshow(pred_rgb)
    #     ax.set_title("Normal Pred")
    #     ax.axis("off")

    #     ax = fig.add_subplot(nrows, ncols, i * ncols + 2)
    #     im = ax.imshow(err, vmin=0.0, vmax=args.error_vmax)
    #     ax.set_title(f"Error (deg)\nMAE={mae:.3f}")
    #     ax.axis("off")
    #     fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # fig.tight_layout()
    # out_path = os.path.join(args.save_dir, "one_batch_vis.png")
    # fig.savefig(out_path, dpi=200)
    # plt.close(fig)