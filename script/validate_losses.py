"""
Sanity-check physics losses with GT inputs.

For each loss, we test three conditions:
  (A) GT normals       → should be ~0 if the physics assumption holds in the data
  (B) Negated normals  → should be higher (curvature sign flipped)
  (C) Random normals   → should be highest (no correlation)

Usage:
    CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 python script/validate_losses.py \
        --data_root /home/yl366/temp_dataset/processed_dataset_merged/ \
        --num_scenes 10 --num_frames 10
"""

import argparse, os, sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "external/Depth-Anything-3/src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Model.Dataset import Mirror3DDataset
from Model.Loss import curvature_flow_ranking_loss, flow_divergence_sign_loss

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def unnorm(images):
    mean = _IMAGENET_MEAN.to(images.device, images.dtype)
    std  = _IMAGENET_STD.to(images.device, images.dtype)
    return ((images * std + mean).clamp(0, 1) * 255)


def load_cotracker(device):
    ct = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline", verbose=False)
    return ct.to(device).eval()


def run_cotracker(ct, rgb, grid_size=20):
    """rgb: (B, S, 3, H, W) ImageNet-normed → tracks (B, S, N, 2), vis (B, S, N)"""
    with torch.no_grad():
        video = unnorm(rgb)
        tracks, vis = ct(video, grid_size=grid_size, grid_query_frame=0)
    return tracks, vis


def eval_losses(normals, tracks, vis, mask, curv_margin=0.01, flow_margin_curv=1.0,
                flow_margin_div=0.5, neighborhood=50.0):
    """normals: (B, S, 3, H, W), returns dict of scalar losses."""
    l_curv = curvature_flow_ranking_loss(
        normals, tracks, mask, track_vis=vis,
        flow_margin=flow_margin_curv, curv_margin=curv_margin, neighborhood=neighborhood,
    ).item()
    l_div = flow_divergence_sign_loss(
        normals, tracks, mask, track_vis=vis,
        flow_margin=flow_margin_div, curv_margin=curv_margin, neighborhood=neighborhood,
    ).item()
    return {"curvature_ranking": l_curv, "flow_divergence": l_div}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",  default="/home/yl366/temp_dataset/processed_dataset_merged/")
    parser.add_argument("--num_scenes", type=int, default=10)
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--grid_size",  type=int, default=20)
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--sweep",      action="store_true",
                        help="Sweep hyperparameter combinations instead of single run")
    args = parser.parse_args()

    device = torch.device(args.device)

    print("Loading CoTracker3...")
    ct = load_cotracker(device)

    dataset = Mirror3DDataset(
        args.data_root, target_size=(504, 504), is_train=False,
        min_frames=args.num_frames, max_frames=args.num_frames,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Pre-collect all batches (tracks are expensive)
    print("Collecting tracks for all scenes...")
    scenes = []
    for idx, batch in enumerate(loader):
        if idx >= args.num_scenes:
            break
        rgb     = batch["rgb_frames"].to(device)
        mask    = batch["mask"].to(device)
        normals = batch["gt_normals"].to(device)
        mask5d  = mask.unsqueeze(2).float()
        tracks, vis = run_cotracker(ct, rgb, grid_size=args.grid_size)
        rand_n  = F.normalize(torch.randn_like(normals), dim=2)
        scenes.append(dict(
            scene_id=batch["item_id"][0],
            mirror_frac=mask.float().mean().item(),
            normals=normals.float(),
            rand_n=rand_n.float(),
            tracks=tracks, vis=vis, mask5d=mask5d,
        ))
        print(f"  [{idx+1}] {batch['item_id'][0]}  mirror={mask.float().mean():.2f}")

    configs = [
        dict(curv_margin=0.01, flow_margin_curv=1.0,  flow_margin_div=0.5,  neighborhood=50.0),
        dict(curv_margin=0.00, flow_margin_curv=1.0,  flow_margin_div=0.5,  neighborhood=50.0),
        dict(curv_margin=0.00, flow_margin_curv=0.5,  flow_margin_div=0.3,  neighborhood=50.0),
        dict(curv_margin=0.00, flow_margin_curv=0.3,  flow_margin_div=0.1,  neighborhood=30.0),
        dict(curv_margin=0.00, flow_margin_curv=0.1,  flow_margin_div=0.05, neighborhood=30.0),
    ] if args.sweep else [
        dict(curv_margin=0.01, flow_margin_curv=1.0,  flow_margin_div=0.5,  neighborhood=50.0),
    ]

    print("\n" + "=" * 75)
    header = f"{'config':<50s}  {'GT curv':>8}  {'RND curv':>9}  {'ratio':>6}  {'GT div':>7}  {'RND div':>8}  {'ratio':>6}"
    print(header)
    print("-" * 75)

    for cfg in configs:
        gt_curv, gt_div, rnd_curv, rnd_div = [], [], [], []
        for sc in scenes:
            lg = eval_losses(sc["normals"], sc["tracks"], sc["vis"], sc["mask5d"], **cfg)
            lr = eval_losses(sc["rand_n"],  sc["tracks"], sc["vis"], sc["mask5d"], **cfg)
            gt_curv.append(lg["curvature_ranking"])
            gt_div.append(lg["flow_divergence"])
            rnd_curv.append(lr["curvature_ranking"])
            rnd_div.append(lr["flow_divergence"])

        gc, rc = np.mean(gt_curv), np.mean(rnd_curv)
        gd, rd = np.mean(gt_div),  np.mean(rnd_div)
        cfg_str = (f"cm={cfg['curv_margin']}  fm_c={cfg['flow_margin_curv']}"
                   f"  fm_d={cfg['flow_margin_div']}  nb={cfg['neighborhood']}")
        print(f"{cfg_str:<50s}  {gc:8.4f}  {rc:9.4f}  {rc/max(gc,1e-9):6.1f}x"
              f"  {gd:7.4f}  {rd:8.4f}  {rd/max(gd,1e-9):6.1f}x")

    print("=" * 75)


if __name__ == "__main__":
    main()
