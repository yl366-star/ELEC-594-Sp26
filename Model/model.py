import torch
import torch.nn as nn
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# print(f"Base directory: {BASE_DIR}")
sys.path.append(os.path.join(BASE_DIR, "external/vggt"))

from Model.geometry_utils import *
import torch.nn.functional as F
from Model.blocks import *
from Model.Normal import *
from Model.VGGT import *
from Model.Mask import *
from vggt.models.vggt import VGGT
from Model.fusion import FusionModule
from Model.track_encoder import TrajectoryTokenEncoder, RelPoseEmbed
from typing import List, Optional, Tuple, Union


class WholeModel(nn.Module):
    def __init__(
        self,
        encoder,
        patch_size=14,
        patch_start_idx=5,
        mask_in_dim=(2048, 2048, 2048, 2048),
        normal_in_dims=(2048, 2048, 2048, 2048),
        pose_in_dim=7,
        pose_embed_dim=128,
        track_embed_dim=128,
        out_channels: List[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: List[int] = [4, 11, 17, 23],
    ):
        super().__init__()
        self.encoder = encoder
        self.patch_size = patch_size
        self.patch_start_idx = patch_start_idx
        self.intermediate_layer_idx = intermediate_layer_idx
        self.out_channels = out_channels

        self.mask_head = MaskDecoderHead(
            in_dims=mask_in_dim,
            hidden_dim=512,
            num_groups=8,
        )
        self.normal_head = DPTNormalHead(
            in_dims=normal_in_dims,
            hidden_dim=256,
        )
        self.fusion_block = nn.ModuleList([
            FusionModule(
                num_blocks=2,
                image_dim=2048,
                track_dim=track_embed_dim,
                embed_dim=256,
                num_heads=8,
                ff_dim=1024,
                out_dim=2048,
                dropout=0.0,
            )
            for _ in intermediate_layer_idx
        ])

        self.track_encoder = TrajectoryTokenEncoder(
            pose_dim=pose_embed_dim,
            embed_dim=track_embed_dim,
        )
        self.pose_embed = RelPoseEmbed(
            in_dim=pose_in_dim,
            embed_dim=pose_embed_dim,
        )

    def _prepare_pose_params(self, pose_params):
        if pose_params is None:
            return None
        # print(f"Original pose params shape: {pose_params.shape}")
        if pose_params.shape[-2:] == (4, 4):
            pose_params = matrix_4x4_to_pose_7d(pose_params)
            # print(f"Converted 4x4 pose to 7D: new shape {pose_params.shape}")
        if pose_params.size(-1) < 7:
            raise ValueError(f"pose params last dim must be >= 7, got {pose_params.shape}")
        if pose_params.size(-1) > 7:
            pose_params = pose_params[..., :7]
        
        if pose_params.dim() == 2:
            pose_params = pose_params.unsqueeze(0)
        return pose_params

    def _relative_pose(self, pose_params):
        ref_t = pose_params[:, :1, :3]
        ref_q = pose_params[:, :1, 3:7]

        rel_t = pose_params[:, :, :3] - ref_t
        rel_q = pose_params[:, :, 3:7]
        rel_q = rel_q / (rel_q.norm(dim=-1, keepdim=True) + 1e-8)

        return torch.cat([rel_t, rel_q], dim=-1)

    def _tokens_to_map(self, tokens, img_h, img_w):
        if isinstance(tokens, (tuple, list)):
            tokens = tokens[0]
        if tokens.dim() != 4:
            raise ValueError(f"Expected [B, S, T, C], got {tokens.shape}")

        b, s, t, c = tokens.shape
        hp = img_h // self.patch_size
        wp = img_w // self.patch_size
        num_patch = hp * wp
        needed = self.patch_start_idx + num_patch

        if img_h % self.patch_size != 0 or img_w % self.patch_size != 0:
            raise ValueError(
                f"Input resolution ({img_h}, {img_w}) must be divisible by patch_size={self.patch_size}"
            )
        if t < needed:
            raise ValueError(
                f"Token length mismatch: got T={t}, but need at least {needed} "
                f"(patch_start_idx={self.patch_start_idx}, num_patch={num_patch})"
            )


        x = tokens[:, :, self.patch_start_idx:self.patch_start_idx + num_patch, :]
        x = x.reshape(b*s, hp, wp, c).permute(0, 3, 1, 2).contiguous()
        return x, hp, wp

    def _build_multiscale_feats(self, aggregated_tokens_list, img_h, img_w):
        selected = [aggregated_tokens_list[idx] for idx in self.intermediate_layer_idx]
        # print(f"Selected aggregated tokens shapes: {[t.shape for t in selected]}")  
        feat_maps = []

        for feat in selected:
            fmap, hp, wp = self._tokens_to_map(feat, img_h, img_w)
            feat_maps.append(fmap)

        return feat_maps, (hp, wp)

    def forward(self, x, grid_size=20, use_gt_camera=False, gt_camera_params=None):
        b, s, _, h_img, w_img = x.shape

        with torch.no_grad():
            encoder_outputs = self.encoder(x, grid_size=grid_size)

        aggregated_tokens_list = encoder_outputs["aggregated_tokens_list"]
        tracks = encoder_outputs["track"]
        vis = encoder_outputs["vis"]
        conf = encoder_outputs["conf"]
        pose_pred = encoder_outputs["pose_enc"]

        if use_gt_camera:
            pose_params = self._prepare_pose_params(gt_camera_params)
            if pose_params is None:
                raise ValueError("gt_camera_params must be provided when use_gt_camera=True")
        else:
            pose_params = self._prepare_pose_params(pose_pred)

        # pose_feat = self.pose_embed(rel_pose)
        print(f"Pose params shape after preparation: {pose_params.shape}")
        rel_psoe = self._relative_pose(pose_params)
        print(f"Relative pose shape: {rel_psoe.shape}")

        track_tokens = self.track_encoder(
            tracks=tracks,
            vis=vis,
            conf=conf,
            pose_7d = rel_psoe,
        )

        multiscale_feats, patch_hw = self._build_multiscale_feats(
            aggregated_tokens_list,
            img_h=h_img,
            img_w=w_img,
        )

        # print(f"multiscale_feats lengths: {[f.shape for f in multiscale_feats]}")


        # print(f"Multiscale feature shapes: {[f.shape for f in multiscale_feats]}")
        # print(f"Track token shape: {track_tokens.shape}")

        feat_fused = []

        for i, fusion in enumerate(self.fusion_block):
            fused = fusion(
                image_features=multiscale_feats[i],
                track_tokens=track_tokens,
            )
            feat_fused.append(fused)

        # print(f"Fused feature shapes: {[f.shape for f in feat_fused]}")

        mask_logits = self.mask_head(feat_fused)

        # print(mask_logits.shape)

        if mask_logits.shape[-2:] != (h_img, w_img):
            mask_logits = F.interpolate(
                mask_logits,
                size=(h_img, w_img),
                mode="bilinear",
                align_corners=False,
            )
        mask_prob = torch.sigmoid(mask_logits)

        # print(f"Fused feature shape: {feat_fused.shape}, Mask logits shape: {mask_logits.shape}")

        normal = self.normal_head(
            feats = feat_fused,
            mask_logits = mask_logits,
            out_hw = (h_img, w_img),
        )
        if normal.shape[-2:] != (h_img, w_img):
            normal = F.interpolate(
                normal,
                size=(h_img, w_img),
                mode="bilinear",
                align_corners=False,
            )
        normal = F.normalize(normal, dim=1, eps=1e-6)

        mask_logits = mask_logits.view(b, s, 1, h_img, w_img)
        mask_prob = mask_prob.view(b, s, 1, h_img, w_img)
        normal = normal.view(b, s, 3, h_img, w_img)

        return {
            "mask_logits": mask_logits,
            "mask_prob": mask_prob,
            "normal": normal,
            "track_tokens": track_tokens,
            "raw_pose_pred": pose_pred,
            "tracks": tracks,
        }





if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    model.eval()

    x = torch.randn(1, 20, 3, 336, 336).to(device)
    gt_camera_pose = torch.randn(20, 4, 4).to(device)

    outputs = model(x, grid_size=50, use_gt_camera=True, gt_camera_params=gt_camera_pose)

    print("=== output keys ===")
    for k in outputs.keys():
        if torch.is_tensor(outputs[k]):
            print(k, outputs[k].shape)
        else:
            print(k, outputs[k])

    print("\n=== detailed shapes ===")
    print("mask_logits:", outputs["mask_logits"].shape)
    print("mask_prob:", outputs["mask_prob"].shape)
    print("normal:", outputs["normal"].shape)
    print("raw_pose_pred:", outputs["raw_pose_pred"].shape)
    print("tracks", outputs["tracks"].shape)


