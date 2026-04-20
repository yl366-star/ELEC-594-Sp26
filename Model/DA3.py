import os
import sys
import torch
import torch.nn as nn
from typing import Optional, Tuple, Union

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "external/Depth-Anything-3/src"))

from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY

from Model.geometry_utils import matrix_to_quaternion_wxyz


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def _unnorm_to_uint8(images: torch.Tensor) -> torch.Tensor:
    """(B, S, 3, H, W) ImageNet-normalised float → float [0,255] for CoTracker."""
    mean = _IMAGENET_MEAN.to(images.device, images.dtype)
    std  = _IMAGENET_STD.to(images.device, images.dtype)
    return ((images * std + mean).clamp(0, 1) * 255)


def _c2w_to_pose7d(extrinsics: torch.Tensor) -> torch.Tensor:
    """
    Convert cam-to-world extrinsics [B, S, 3, 4] → 7D pose [qw,qx,qy,qz,tx,ty,tz].
    DA3 ray-pose output is already c2w after affine_inverse().
    """
    R = extrinsics[..., :3, :3]   # (B, S, 3, 3)
    t = extrinsics[..., :3, 3]    # (B, S, 3)
    q = matrix_to_quaternion_wxyz(R)
    return torch.cat([q, t], dim=-1)   # (B, S, 7)


class DA3VisualEncoderWrapper(nn.Module):
    """
    Frozen DepthAnything-V3 backbone (da3-large: ViT-Large, dim=2048) as visual encoder,
    paired with frozen CoTracker3 (offline) for point trajectory estimation.

    Camera pose options:
      - use_ray_pose=False (default, training):  pose_pred=None, caller supplies GT cameras.
      - use_ray_pose=True  (inference):           runs the DualDPT ray head and solves for
                                                   c2w extrinsics geometrically via get_extrinsic_from_camray.

    forward() returns:
        feat_maps  : list of 4 tensors [B*S, 2048, H//14, W//14]
        tracks     : [B, S, N, 2]   pixel coords (x, y) from CoTracker3
        vis        : [B, S, N]      visibility in [0, 1]
        pose_pred  : [B, S, 7]  c2w [qw,qx,qy,qz,tx,ty,tz]  (None when use_ray_pose=False)
    """

    def __init__(
        self,
        model_name: str = "da3-large",
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
    ):
        super().__init__()

        # ── DA3 (full net kept so we can run the ray head for poses) ────────
        config = load_config(MODEL_REGISTRY[model_name])
        self.net = create_object(config)          # DepthAnything3Net
        self.backbone = self.net.backbone         # DinoV2  (feature extraction)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if unfreeze_last_n_blocks > 0:
                blocks = self.backbone.pretrained.blocks
                for block in blocks[-unfreeze_last_n_blocks:]:
                    for p in block.parameters():
                        p.requires_grad = True
                for p in self.backbone.pretrained.norm.parameters():
                    p.requires_grad = True

        # Head and camera modules are frozen: used for pose prediction only.
        for p in self.net.head.parameters():
            p.requires_grad = False
        if self.net.cam_enc is not None:
            for p in self.net.cam_enc.parameters():
                p.requires_grad = False
        if self.net.cam_dec is not None:
            for p in self.net.cam_dec.parameters():
                p.requires_grad = False

        # ── CoTracker3 (offline, frozen) ────────────────────────────────────
        self.cotracker = torch.hub.load(
            "facebookresearch/co-tracker", "cotracker3_offline", verbose=False
        )
        for p in self.cotracker.parameters():
            p.requires_grad = False

    def _run_backbone(self, images: torch.Tensor):
        """
        Returns:
            feat_maps : list of 4 [B*S, C, H//14, W//14]
            feats     : raw backbone output (needed for ray pose)
        """
        B, S, _, H, W = images.shape
        hp, wp = H // 14, W // 14

        feats, _ = self.backbone(images)
        # feats: 4-tuple of (patch_tokens [B*S, N_patch, C], cam_tokens [B, S, C])

        feat_maps = []
        for layer_feats in feats:
            patch_tokens = layer_feats[0]     # [B*S, N_patch, C]
            feat_map = (
                patch_tokens
                .reshape(B * S, hp, wp, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
            )                                 # [B*S, C, hp, wp]
            feat_maps.append(feat_map)
        return feat_maps, feats

    def _run_ray_pose(self, feats, H: int, W: int) -> torch.Tensor:
        """
        Runs the DualDPT ray head on pre-computed backbone features, then
        solves for camera extrinsics geometrically from the predicted ray map.

        Returns pose_pred [B, S, 7] c2w  [qw, qx, qy, qz, tx, ty, tz].
        """
        with torch.autocast(device_type="cuda", enabled=False):
            output = self.net._process_depth_head(feats, H, W)
            output = self.net._process_ray_pose_estimation(output, H, W)
        # output.extrinsics: [B, S, 3, 4] c2w  (affine_inverse already applied)
        return _c2w_to_pose7d(output.extrinsics)   # [B, S, 7]

    def _run_cotracker(self, images: torch.Tensor, grid_size: int):
        """Returns tracks (B, S, N, 2) and visibility (B, S, N)."""
        video = _unnorm_to_uint8(images).contiguous()
        tracks, vis = self.cotracker(video, grid_size=grid_size, grid_query_frame=0)
        return tracks, vis

    def forward(
        self,
        images: torch.Tensor,
        grid_size: Union[int, Tuple[int, int]] = 50,
        use_ray_pose: bool = False,
    ):
        """
        images: (B, S, 3, H, W) ImageNet-normalised float.
        use_ray_pose: if True, runs the ray head to predict camera poses.
                      Set False during training when GT cameras are available.
        """
        _, _, _, H, W = images.shape

        feat_maps, feats = self._run_backbone(images)

        pose_pred = self._run_ray_pose(feats, H, W) if use_ray_pose else None

        with torch.no_grad():
            tracks, vis = self._run_cotracker(images, grid_size)

        return {
            "feat_maps": feat_maps,   # list of 4 [B*S, 2048, H//14, W//14]
            "tracks": tracks,         # [B, S, N, 2]
            "vis": vis,               # [B, S, N]
            "pose_pred": pose_pred,   # [B, S, 7] c2w  or  None
        }
