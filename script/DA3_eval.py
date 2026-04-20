import argparse
import os
import json
import sys
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, ".."))

from Model.Dataset import Mirror3DDataset
from depth_anything_3.api import DepthAnything3

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import cv2

def setup_ddp():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_ddp():
    dist.destroy_process_group()


def _set_seed(seed):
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


def _to_numpy_image(img_chw):
    x = img_chw.detach().cpu().float()
    if x.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape={tuple(x.shape)}")
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    x = x.permute(1, 2, 0).numpy()
    if x.max() <= 1.0 + 1e-6:
        x = (x * 255.0).clip(0, 255).astype(np.uint8)
    else:
        x = x.clip(0, 255).astype(np.uint8)
    return x


def _ensure_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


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


def quaternion_to_matrix_wxyz(q):
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q.unbind(dim=-1)

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    m00 = ww + xx - yy - zz
    m01 = 2 * (xy - wz)
    m02 = 2 * (xz + wy)

    m10 = 2 * (xy + wz)
    m11 = ww - xx + yy - zz
    m12 = 2 * (yz - wx)

    m20 = 2 * (xz - wy)
    m21 = 2 * (yz + wx)
    m22 = ww - xx - yy + zz

    mat = torch.stack(
        [m00, m01, m02, m10, m11, m12, m20, m21, m22],
        dim=-1
    ).reshape(q.shape[:-1] + (3, 3))
    return mat


def depth_to_points(depth_hw, K, eps=1e-8):
    h, w = depth_hw.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    pix = np.stack([xs, ys, np.ones_like(xs)], axis=-1).astype(np.float32)
    K_inv = np.linalg.inv(K.astype(np.float32))
    rays = pix @ K_inv.T
    pts = rays * depth_hw[..., None].astype(np.float32)
    return pts


def points_to_normals(points_hw3, mask_hw=None, cross_order="dxdy", eps=1e-8):
    h, w, _ = points_hw3.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)

    dx = points_hw3[:, 2:, :] - points_hw3[:, :-2, :]
    dy = points_hw3[2:, :, :] - points_hw3[:-2, :, :]

    dx = dx[1:-1, :, :]
    dy = dy[:, 1:-1, :]

    if cross_order == "dxdy":
        n = np.cross(dx, dy)
    elif cross_order == "dydx":
        n = np.cross(dy, dx)
    else:
        raise ValueError(f"Unknown cross_order: {cross_order}")

    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + eps)
    normals[1:-1, 1:-1, :] = n

    if mask_hw is not None:
        valid = (mask_hw > 0.5).astype(np.float32)
        if normals.shape[:2] != valid.shape[:2]:
            normals = cv2.resize(normals, (valid.shape[1], valid.shape[0]), interpolation=cv2.INTER_NEAREST)
        normals = normals * valid[..., None]

    return normals


def orient_normals_to_camera(normals_hw3, points_hw3):
    view = -points_hw3
    if normals_hw3.shape != view.shape:
        view = cv2.resize(view, (normals_hw3.shape[1], normals_hw3.shape[0]), interpolation=cv2.INTER_NEAREST)
    dot = np.sum(normals_hw3 * view, axis=-1, keepdims=True)
    flip = np.where(dot < 0.0, -1.0, 1.0).astype(np.float32)
    return normals_hw3 * flip


def depth_to_normal(depth_hw, K, mask_hw=None, cross_order="dxdy", orient_to_camera=True):
    pts = depth_to_points(depth_hw, K)
    n = points_to_normals(pts, mask_hw=mask_hw, cross_order=cross_order)
    if orient_to_camera:
        n = orient_normals_to_camera(n, pts)
    return np.transpose(n, (2, 0, 1)).astype(np.float32)


def load_da3_model(model_name, device, lora_ckpt=None):
    model = DepthAnything3.from_pretrained(model_name)
    if lora_ckpt is not None:
        state_dict = torch.load(lora_ckpt, map_location="cpu")
        model = _load_lora_state_dict(model, state_dict)
    model = model.to(device)
    model.eval()
    return model


def _load_lora_state_dict(base_model, state_dict):
    """Manually merge LoRA weights into the base model, bypassing PEFT version issues.

    Handles three key patterns in the saved state dict:
      - base_layer.*       : original pre-LoRA weight (used as W_base)
      - lora_A/lora_B.*   : low-rank adapter (delta = lora_B @ lora_A)
      - modules_to_save.* : full copy of a saved module (replace base weights directly)
      - original_module.* : frozen original copy (skip — same as pretrained)
    """
    import re
    new_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

    PREFIX = "base_model.model."  # PEFT wrapping prefix to strip

    lora_data = {}  # model_key_stem -> {"base": tensor, "lora_A": tensor, "lora_B": tensor}

    for ck, cv in state_dict.items():
        if not ck.startswith(PREFIX):
            continue
        rel = ck[len(PREFIX):]  # e.g. "model.backbone...qkv.lora_A.default.weight"

        if ".original_module." in rel:
            continue  # frozen copy identical to pretrained — skip

        if ".modules_to_save.default." in rel:
            model_key = rel.replace(".modules_to_save.default.", ".")
            if model_key in new_sd:
                new_sd[model_key] = cv
            continue

        if ".base_layer." in rel:
            # e.g. "model.backbone...qkv.base_layer.weight" -> stem = "model.backbone...qkv"
            m = re.match(r"(.+)\.base_layer\.(\w+)$", rel)
            if m:
                stem, param = m.group(1), m.group(2)
                lora_data.setdefault(stem, {})[f"base_{param}"] = cv
            continue

        if ".lora_A." in rel:
            stem = rel[:rel.index(".lora_A.")]
            lora_data.setdefault(stem, {})["lora_A"] = cv
            continue

        if ".lora_B." in rel:
            stem = rel[:rel.index(".lora_B.")]
            lora_data.setdefault(stem, {})["lora_B"] = cv
            continue

        # Plain weight (not LoRA-modified)
        if rel in new_sd:
            new_sd[rel] = cv

    # Merge: W_merged = W_base + lora_B @ lora_A  (assume lora_alpha == r so scale = 1)
    for stem, info in lora_data.items():
        base_w = info.get("base_weight")
        lora_A = info.get("lora_A")
        lora_B = info.get("lora_B")
        model_key = f"{stem}.weight"
        if base_w is None or lora_A is None or lora_B is None:
            continue
        delta = (lora_B.float() @ lora_A.float()).to(base_w.dtype)
        new_sd[model_key] = base_w + delta

    missing = [k for k in base_model.state_dict() if k not in new_sd]
    base_model.load_state_dict(new_sd, strict=True)
    if missing:
        print(f"[LoRA load] missing keys after merge ({len(missing)}): {missing[:5]}")
    else:
        print("[LoRA load] all weights merged successfully")
    return base_model


def _extract_rgb_views(batch, view_indices=None):
    rgb = batch["rgb_frames"]
    if rgb.ndim != 5:
        raise ValueError(f'Expected batch["rgb_frames"] shape [B,V,C,H,W], got {tuple(rgb.shape)}')
    if rgb.shape[0] != 1:
        raise ValueError("This script assumes batch_size=1 for DA3 multi-view inference.")
    views = rgb[0]
    v = views.shape[0]

    if view_indices is None:
        idxs = list(range(v))
    else:
        idxs = [i for i in view_indices if 0 <= i < v]
        if len(idxs) == 0:
            raise ValueError("No valid view indices selected.")

    images = [_to_numpy_image(views[i]) for i in idxs]
    return images, idxs


def _extract_gt_pose(batch, view_indices):
    if "pose" not in batch:
        return None
    pose = batch["pose"]
    if pose.ndim == 4:
        pose = pose[0]
    pose = pose[view_indices]
    return pose.detach().cpu().float().numpy()


def _extract_gt_normals(batch, ref_idx):
    gt_n = batch["gt_normals"]
    if gt_n.ndim == 5:
        gt_n = gt_n[0, ref_idx]
    elif gt_n.ndim == 4:
        gt_n = gt_n[ref_idx]
    else:
        raise ValueError(f'Unexpected gt_normals shape: {tuple(gt_n.shape)}')
    gt_n = gt_n[:3].detach().cpu().numpy().astype(np.float32)
    return gt_n


def _extract_gt_mask(batch, ref_idx):
    m = batch["mask"]
    if m.ndim == 5:
        m = m[0, ref_idx]
    elif m.ndim == 4:
        m = m[ref_idx]
    else:
        raise ValueError(f'Unexpected mask shape: {tuple(m.shape)}')
    if m.shape[0] == 1:
        m = m[0]
    else:
        m = m[0]
    return m.detach().cpu().numpy().astype(np.float32)


def _extract_scene_name(batch, fallback_idx):
    for k in ["scene_name", "scene_id", "name", "sample_name", "uid", "item_id"]:
        if k in batch:
            v = batch[k]
            if isinstance(v, (list, tuple)) and len(v) > 0:
                return str(v[0])
            return str(v)
    return f"scene_{fallback_idx:05d}"


def _get_ref_index(batch, default_ref=0):
    for k in ["ref_idx", "ref_index", "reference_idx"]:
        if k in batch:
            v = batch[k]
            if torch.is_tensor(v):
                return int(v.reshape(-1)[0].item())
            if isinstance(v, (list, tuple, np.ndarray)):
                return int(np.asarray(v).reshape(-1)[0])
            return int(v)
    return int(default_ref)


def load_scene_intrinsics(scene_name: str, raw_roots: dict, target_h: int, target_w: int):
    """Load cam_K for a scene by searching all raw roots, scaled to target resolution.

    scene_name: bare name like "B000S6N026" (prefix already stripped by Dataset.py)
    """
    import glob as _glob, h5py as _h5py, json as _json
    for root in raw_roots.values():
        frame_files = sorted(_glob.glob(os.path.join(root, scene_name, "*.hdf5")))
        if not frame_files:
            continue
        try:
            with _h5py.File(frame_files[0], "r") as h:
                cs = h["cam_states"][()]
                if isinstance(cs, bytes):
                    cs = cs.decode()
                cs = _json.loads(cs)
                K = np.array(cs["cam_K"], dtype=np.float32)
                K[0, 0] *= target_w / 512.0; K[0, 2] *= target_w / 512.0
                K[1, 1] *= target_h / 512.0; K[1, 2] *= target_h / 512.0
                return K
        except Exception:
            pass
    return None


def _da3_predict(model, images, gt_pose=None, gt_K=None):
    kwargs = {}
    if gt_pose is not None:
        kwargs["extrinsics"] = gt_pose
        kwargs["process_res"] = 336
        kwargs["process_res_method"] = "upper_bound_resize"
        if gt_K is not None:
            n = len(images)
            kwargs["intrinsics"] = np.tile(gt_K[None], (n, 1, 1))
    pred = model.inference(images, **kwargs)
    depth = _ensure_numpy(pred.depth).astype(np.float32)
    intrinsics = _ensure_numpy(pred.intrinsics).astype(np.float32)
    extrinsics = _ensure_numpy(pred.extrinsics).astype(np.float32) if hasattr(pred, "extrinsics") else None

    if extrinsics is not None and extrinsics.shape[-2:] == (3, 4):
        bottom = np.tile(np.array([0, 0, 0, 1], dtype=np.float32)[None, None, :], (extrinsics.shape[0], 1, 1))
        extrinsics = np.concatenate([extrinsics, bottom], axis=1)

    return depth, intrinsics, extrinsics


def _normal_to_rgb(n_chw):
    """Convert (3,H,W) unit normal in [-1,1] to uint8 RGB image."""
    n = np.transpose(n_chw, (1, 2, 0))  # HWC
    return ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)


def _save_vis(save_dir, scene_name, sample_idx, batch, ref_local_idx, pred_n, gt_n, gt_m, ang):
    vis_dir = os.path.join(save_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    # RGB — undo ImageNet normalisation
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb_t = batch["rgb_frames"][0, ref_local_idx].cpu().float().numpy()  # (3,H,W)
    rgb = np.transpose(rgb_t * std[:, None, None] + mean[:, None, None], (1, 2, 0))
    rgb = (rgb * 255).clip(0, 255).astype(np.uint8)

    # Normal maps
    pred_rgb = _normal_to_rgb(pred_n)
    gt_rgb   = _normal_to_rgb(gt_n)

    # Error heatmap (mirror region only, 0-90° mapped to blue-red)
    err = np.where(gt_m > 0.5, np.nan_to_num(ang, nan=0.0), 0.0).astype(np.float32)
    err_norm = (err / 90.0).clip(0, 1)
    err_color = cv2.applyColorMap((err_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    err_color = cv2.cvtColor(err_color, cv2.COLOR_BGR2RGB)
    # zero out non-mirror region
    err_color[gt_m < 0.5] = 0

    # Mirror mask overlay
    mask_vis = (gt_m[..., None] * 255).astype(np.uint8).repeat(3, axis=-1)

    H, W = rgb.shape[:2]
    for img in [pred_rgb, gt_rgb, err_color, mask_vis]:
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H))

    strip = np.concatenate([rgb, gt_rgb, pred_rgb, err_color, mask_vis], axis=1)
    fname = f"{sample_idx:04d}_{scene_name}.png"
    cv2.imwrite(os.path.join(vis_dir, fname), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def evaluate_da3(
    model,
    dataloader,
    device,
    save_dir,
    use_gt_pose=False,
    raw_roots=None,
    target_h=504,
    target_w=504,
    view_indices=None,
    ref_view=None,
    cross_order="dxdy",
    orient_to_camera=True,
):
    os.makedirs(save_dir, exist_ok=True)

    normal_errors = []
    pose_rot_err = []
    pose_trans_err = []
    per_scene = []

    with torch.no_grad():
        for sample_idx, batch in enumerate(dataloader):
            batch = _move_to_device(batch, device)

            images, idxs = _extract_rgb_views(batch, view_indices=view_indices)
            gt_pose = _extract_gt_pose(batch, idxs) if use_gt_pose else None

            gt_K = None
            if use_gt_pose and raw_roots is not None:
                scene_id = _extract_scene_name(batch, sample_idx)
                gt_K = load_scene_intrinsics(scene_id, raw_roots, target_h, target_w)

            pred_depth, pred_K, pred_ext = _da3_predict(model, images, gt_pose=gt_pose, gt_K=gt_K)

            if ref_view is None:
                local_ref = _get_ref_index(batch, default_ref=0)
                if local_ref not in idxs:
                    local_ref = 0
                ref_local_idx = idxs.index(local_ref)
            else:
                if ref_view not in idxs:
                    raise ValueError(f"ref_view={ref_view} not in selected view indices {idxs}")
                ref_local_idx = idxs.index(ref_view)
                local_ref = ref_view

            gt_n = _extract_gt_normals(batch, local_ref)
            gt_m = _extract_gt_mask(batch, local_ref)

            pred_n = depth_to_normal(
                pred_depth[ref_local_idx],
                pred_K[ref_local_idx],
                mask_hw=gt_m,
                cross_order=cross_order,
                orient_to_camera=orient_to_camera,
            )

            ang = angular_error_deg(pred_n, gt_n, gt_m)
            mae = float(np.nanmean(ang))
            rmse = float(np.sqrt(np.nanmean(ang ** 2)))

            normal_errors.append(ang.reshape(-1))

            record = {
                "scene_name": _extract_scene_name(batch, sample_idx),
                "sample_idx": int(sample_idx),
                "ref_view": int(local_ref),
                "normal_mae": mae,
                "normal_rmse": rmse,
            }

            if pred_ext is not None and "pose" in batch:
                gt_pose_all = batch["pose"]
                if gt_pose_all.ndim == 4:
                    gt_pose_all = gt_pose_all[0]
                gt_pose_sel = gt_pose_all[idxs].detach().cpu().float()

                pred_pose_sel = torch.from_numpy(pred_ext[:, :3, :4]).float()

                R_pred = pred_pose_sel[..., :3, :3]
                t_pred = pred_pose_sel[..., :3, 3]
                R_gt = gt_pose_sel[..., :3, :3]
                t_gt = gt_pose_sel[..., :3, 3]

                R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
                trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
                cos = ((trace - 1.0) / 2.0).clamp(-1 + 1e-6, 1 - 1e-6)
                rot_err = torch.rad2deg(torch.acos(cos))
                trans_err = torch.norm(t_pred - t_gt, dim=-1)

                pose_rot_err.append(rot_err.cpu().numpy())
                pose_trans_err.append(trans_err.cpu().numpy())

                record["pose_rot_deg"] = float(rot_err.mean().item())
                record["pose_trans_l2"] = float(trans_err.mean().item())

            per_scene.append(record)
            print(
                f"[{sample_idx:04d}] {record['scene_name']} | "
                f"ref={record['ref_view']} | "
                f"normal_mae={record['normal_mae']:.4f} | "
                f"normal_rmse={record['normal_rmse']:.4f}"
            )

            _save_vis(save_dir, record['scene_name'], sample_idx,
                      batch, ref_local_idx, pred_n, gt_n, gt_m, ang)

    normal_errors = np.concatenate(normal_errors)
    results = {
        "normal_mae": float(np.nanmean(normal_errors)),
        "normal_rmse": float(np.sqrt(np.nanmean(normal_errors ** 2))),
    }

    if len(pose_rot_err) > 0:
        pose_rot_err = np.concatenate(pose_rot_err)
        pose_trans_err = np.concatenate(pose_trans_err)
        results["pose_rot_deg"] = float(np.nanmean(pose_rot_err))
        results["pose_trans_l2"] = float(np.nanmean(pose_trans_err))

    with open(os.path.join(save_dir, "metrics_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(save_dir, "metrics_per_scene.json"), "w") as f:
        json.dump(per_scene, f, indent=2)

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val"])
    p.add_argument("--target_h", type=int, default=504)
    p.add_argument("--target_w", type=int, default=504)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--da3_model", type=str, default="depth-anything/da3-large")
    p.add_argument("--lora_ckpt", type=str, default=None, help="Path to a LoRA .pt state dict to load on top of da3_model")
    p.add_argument("--use_gt_pose", action="store_true")
    p.add_argument("--ds1_root", type=str, default="/shared/yl366/Mirror3D/3dmodels/output/")
    p.add_argument("--ds2_root", type=str, default="/shared/yl366/Mirror3D/3dmodels/output_2/")
    p.add_argument("--ref_view", type=int, default=None)
    p.add_argument("--view_indices", type=int, nargs="*", default=None)
    p.add_argument("--cross_order", type=str, default="dxdy", choices=["dxdy", "dydx"])
    p.add_argument("--no_orient_to_camera", action="store_true")
    args = p.parse_args()

    _set_seed(args.seed)
    local_rank = "0"
    device = torch.device(f"cuda:{local_rank}")
    os.makedirs(args.save_dir, exist_ok=True)

    model = load_da3_model(args.da3_model, device, lora_ckpt=args.lora_ckpt)

    raw_roots = {"ds1": args.ds1_root, "ds2": args.ds2_root} if args.use_gt_pose else None

    ds = Mirror3DDataset(
        processed_dir=args.data_root,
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

    results = evaluate_da3(
        model=model,
        dataloader=loader,
        device=device,
        save_dir=args.save_dir,
        use_gt_pose=args.use_gt_pose,
        raw_roots=raw_roots,
        target_h=args.target_h,
        target_w=args.target_w,
        view_indices=args.view_indices,
        ref_view=args.ref_view,
        cross_order=args.cross_order,
        orient_to_camera=not args.no_orient_to_camera,
    )

    print("Evaluation Results:")
    for k, v in results.items():
        print(f"{k}: {v:.6f}")


if __name__ == "__main__":
    main()