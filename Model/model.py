import torch
import torch.nn as nn
from depth_anything_3.api import DepthAnything3
from geometry_utils import *
from DPT import *
import torch.nn.functional as F
from blocks import *


class FPNDecoder(nn.Module):
    def __init__(self, in_dims, out_dim=256):
        super().__init__()
        self.lats = nn.ModuleList([nn.Conv2d(d, out_dim, 1) for d in in_dims])
        self.smooth = nn.ModuleList([ConvGNAct(out_dim, out_dim) for _ in in_dims])

    def forward(self, feats_2d):
        xs = [lat(f) for lat, f in zip(self.lats, feats_2d)]
        y = xs[-1]
        outs = [None] * len(xs)
        outs[-1] = self.smooth[-1](y)
        for i in range(len(xs) - 2, -1, -1):
            y = F.interpolate(y, size=xs[i].shape[-2:], mode="bilinear", align_corners=False) + xs[i]
            outs[i] = self.smooth[i](y)
        return outs


class MaskHead(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=128):
        super().__init__()
        self.head = nn.Sequential(
            ConvGNAct(feat_dim, hidden_dim),
            ConvGNAct(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, 1, 1),
        )

    def forward(self, feat, out_hw):
        x = self.head(feat)
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return x



class PoseHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, pose_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pose_dim),
        )

    def forward(self, x):
        y = self.net(x)
        q = F.normalize(y[..., :4], p=2, dim=-1, eps=1e-6)
        t = y[..., 4:]
        return torch.cat([q, t], dim=-1)


class RelPoseEmbed(nn.Module):
    def __init__(self, in_dim=7, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, rel_pose_7d):
        return self.net(rel_pose_7d)





class MultiTaskMirrorNet(nn.Module):
    def __init__(
        self,
        backbone_hf_name="depth-anything/da3-large",
        export_feat_layers=(5, 11, 17, 23),
        device="cuda",
        use_camera_tokens=False,
        ref_view_strategy="saddle_balanced",
        patch_size=14,
        token_dims=(256, 512, 1024, 1024),
        fpn_dim=256,
        pose_token_dim=None,
        rel_pose_embed_dim=128, 
        ref_index=-1,
    ):
        super().__init__()
        self.encoder = FrozenDA3Encoder(
            hf_name=backbone_hf_name,
            device=device,
            export_feat_layers=export_feat_layers,
            use_camera_tokens=use_camera_tokens,
            ref_view_strategy=ref_view_strategy,
        )
        self.patch_size = patch_size
        self.ref_index = ref_index
        self.fpn = FPNDecoder(token_dims, out_dim=fpn_dim)
        pose_in_dim = pose_token_dim if pose_token_dim is not None else token_dims[-1]
        self.pose_head = PoseHead(pose_in_dim, hidden_dim=512, pose_dim=7)
        self.rel_pose_embed = RelPoseEmbed(in_dim=7, embed_dim=rel_pose_embed_dim)
        self.mask_head = MaskHead(feat_dim=fpn_dim, hidden_dim=128)
        self.normal_head = DPTNormalHead(feat_dim=fpn_dim, pose_dim=rel_pose_embed_dim, hidden_dim=192)

    def _tokens_to_map(self, x, h, w):
        if x.dim() == 4:
            return x
        b, l, c = x.shape
        hp, wp = h // self.patch_size, w // self.patch_size
        return x.transpose(1, 2).reshape(b, c, hp, wp)

    def forward(self, images, extrinsics=None, intrinsics=None):
        feats, aux_feats = self.encoder(x, extrinsics=extrinsics, intrinsics=intrinsics, return_aux=True)
        print(f"Encoder output feature shapes: {[f.shape for f in feats]}")

        patch_feats = []
        cam_tokens = None
        for f in feats:
            if isinstance(f, tuple):
                patch, global_token = f
                patch_feats.append(patch)           # [B, N, L, C]
                cam_tokens = global_token           # [B, N, C] (take last)
            else:
                patch_feats.append(f)
        

        feats_maps = []
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        for x in patch_feats:
            # x: [B, N, L, C]
            x = x.reshape(B, N, Hp, Wp, -1)         # [B, N, Hp, Wp, C]
            x = x.permute(0, 1, 4, 2, 3).contiguous()  # [B, N, C, Hp, Wp]
            feats_maps.append(x)
        

        if cam_tokens is None:
        # fallback: GAP on patch tokens
            pose_feat = patch_feats[-1].mean(dim=2)     # [B, N, C]
        else:
            pose_feat = cam_tokens                      # [B, N, C]

        poses = self.pose_head(pose_feat) 

        ref_pose = poses[:, self.ref_index]             # [B, pose_dim]

        ref_pose_expand = ref_pose.unsqueeze(1).expand_as(poses)
        rel_poses = relative_pose(ref_pose_expand, poses)  

        mask = torch.ones(N, device=poses.device)
        mask[self.ref_index] = 0
        mask = mask.view(1, N, 1)
        rel_pose_used = (rel_poses * mask).sum(dim=1) / (N - 1)

        rel_pose_embed = self.rel_pose_embed(rel_pose_used)

        feats_ref = [f[:, self.ref_index] for f in feats_maps]
        fpn_feats = self.fpn(feats_ref)
        mask_logits = self.mask_head(fpn_feats[0], out_hw=(H, W))
        normals = self.normal_head(
        fpn_feats,
        mask_logits,
        rel_pose_embed,
        out_hw=(H, W),
        )

        return {
            "mask_logits": mask_logits,
            "normal": normals,
            "poses": poses,
            "ref_pose": ref_pose,
            "rel_poses": rel_poses,
            "rel_pose_embed": rel_pose_embed,
        }
        

        poses = self.pose_head(pose_feat)
        ref_pose = poses[:, self.ref_index]
        rel_poses = relative_pose(ref_pose.unsqueeze(1).expand_as(poses), poses)
        rel_pose_ref = rel_poses[:, self.ref_index]
        rel_pose_embed = self.rel_pose_embed(rel_pose_ref)

        feats_ref = [f.reshape(b, n, f.shape[1], f.shape[2], f.shape[3])[:, self.ref_index] for f in feats_by_scale]
        fpn_feats = self.fpn(feats_ref)
        dec_feat = fpn_feats[0]

        mask_logits = self.mask_head(dec_feat, out_hw=(h, w))
        normals = self.normal_head(dec_feat, mask_logits, rel_pose_embed, out_hw=(h, w))

        return {
            "mask_logits": mask_logits,
            "normal": normals,
            "poses": poses,
            "ref_pose": ref_pose,
            "rel_poses": rel_poses,
            "rel_pose_embed": rel_pose_embed,
        }







class DA3SameResDecoder(nn.Module):
    def __init__(
        self,
        token_dim=2048,
        cam_dim=2048,
        inner_dim=256,
        num_scales=4,
        out_ch=3,
    ):
        super().__init__()
        self.num_scales = num_scales

        self.projectors = nn.ModuleList([
            TokenMapProjector(token_dim, inner_dim) for _ in range(num_scales)
        ])
        self.frame_fusers = nn.ModuleList([
            CameraWeightedFusion(cam_dim, inner_dim) for _ in range(num_scales)
        ])
        self.films = nn.ModuleList([
            CameraFiLM(inner_dim, inner_dim) for _ in range(num_scales)
        ])
        self.refine_per_scale = nn.ModuleList([
            nn.Sequential(
                ConvGNAct(inner_dim, inner_dim, 3, 1, 1),
                ResBlock(inner_dim),
            )
            for _ in range(num_scales)
        ])

        self.scale_fusion = ScaleFusion(num_scales=num_scales, dim=inner_dim)
        self.head = UpsampleHead(in_dim=inner_dim, mid_dim=128, out_ch=out_ch)

    def _tokens_to_map(self, patch_tokens):
        b, n, l, c = patch_tokens.shape
        s = int(math.sqrt(l))
        if s * s != l:
            raise ValueError(f"patch token length {l} is not a square number")
        x = patch_tokens.view(b * n, s, s, c).permute(0, 3, 1, 2).contiguous()
        return x, b, n, s

    def _process_one_scale(self, feat_tuple, scale_idx, ref_idx=0):
        patch_tokens, cam_tokens = feat_tuple
        x, b, n, s = self._tokens_to_map(patch_tokens)
        x = self.projectors[scale_idx](x)
        c = x.shape[1]
        x = x.view(b, n, c, s, s)
        x, cam_ctx, frame_weights = self.frame_fusers[scale_idx](x, cam_tokens, ref_idx=ref_idx)
        x = self.films[scale_idx](x, cam_ctx)
        x = self.refine_per_scale[scale_idx](x)
        return x, cam_ctx, frame_weights

    def forward(self, feats, out_size=None, ref_idx=0, return_aux=False):
        if len(feats) < self.num_scales:
            raise ValueError(f"expected at least {self.num_scales} scales, got {len(feats)}")

        per_scale_feats = []
        per_scale_cam_ctxs = []
        per_scale_frame_weights = []

        for i in range(self.num_scales):
            x, cam_ctx, frame_weights = self._process_one_scale(feats[i], i, ref_idx=ref_idx)
            per_scale_feats.append(x)
            per_scale_cam_ctxs.append(cam_ctx)
            per_scale_frame_weights.append(frame_weights)

        fused, scale_weights = self.scale_fusion(per_scale_feats, per_scale_cam_ctxs)
        pred = self.head(fused, out_size=out_size)

        if return_aux:
            return {
                "pred": pred,
                "fused_feat": fused,
                "scale_weights": scale_weights,
                "frame_weights": per_scale_frame_weights,
                "per_scale_feats": per_scale_feats,
            }
        return pred

class FrozenDA3Encoder(nn.Module):
    PATCH_SIZE = 14

    def __init__(
        self,
        hf_name="depth-anything/da3-large",
        device="cuda",
        export_feat_layers=(5, 11, 17, 23),
        use_camera_tokens=False,
        ref_view_strategy="saddle_balanced",
    ):
        super().__init__()

        full_model = DepthAnything3.from_pretrained(hf_name)
        net = full_model.model

        self.backbone = net.backbone
        self.cam_enc = net.cam_enc if use_camera_tokens else None

        del net
        del full_model

        self.export_feat_layers = list(export_feat_layers)
        self.use_camera_tokens = use_camera_tokens
        self.ref_view_strategy = ref_view_strategy

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.cam_enc is not None:
            self.cam_enc.eval()
            for p in self.cam_enc.parameters():
                p.requires_grad = False

        self.to(device)

    @torch.no_grad()
    def forward(
        self,
        x,
        extrinsics=None,
        intrinsics=None,
        return_aux=True,
    ):
        cam_token = None

        if self.use_camera_tokens:
            assert extrinsics is not None and intrinsics is not None
            with torch.autocast(device_type=x.device.type, enabled=False):
                cam_token = self.cam_enc(extrinsics, intrinsics, x.shape[-2:])

        feats, aux_feats = self.backbone(
            x,
            cam_token=cam_token,
            export_feat_layers=self.export_feat_layers,
            ref_view_strategy=self.ref_view_strategy,
        )

        if return_aux:
            return feats, aux_feats
        return feats




def tokens_to_spatial_map(feat, H, W, patch_size=14):
    if feat.dim() == 5:
        B, N, L, C = feat.shape
        h = H // patch_size
        w = W // patch_size
        feat = feat.reshape(B, N, h, w, C)
        return feat

    if feat.dim() == 4:
        B, L, C1, C2 = feat.shape
        raise ValueError(f"Unexpected feature shape: {feat.shape}")

    if feat.dim() == 3:
        B, L, C = feat.shape
        h = H // patch_size
        w = W // patch_size
        feat = feat.reshape(B, h, w, C)
        return feat

    raise ValueError(f"Unsupported feature shape: {feat.shape}")

class NormalEstimationModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = FrozenDA3Encoder(**kwargs)
        self.decoder = DA3SameResDecoder(
            token_dim=2048,
            cam_dim=2048,
            inner_dim=256,
            num_scales=4,
            out_ch=3,
        )

    def forward(self, x, extrinsics=None, intrinsics=None):
        feats, aux_feats = self.encoder(x, extrinsics=extrinsics, intrinsics=intrinsics, return_aux=True)
        pred = self.decoder(feats, out_size=x.shape[-2:], ref_idx=0, return_aux=False)
        return pred


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = FrozenDA3Encoder(
        hf_name="depth-anything/da3-large",
        device=device,
        export_feat_layers=(5, 11, 17, 23),
        use_camera_tokens=False,
        ref_view_strategy="saddle_balanced",
    )

    x = torch.randn(2, 2, 3, 336, 336).to(device)

    decoder = DA3SameResDecoder(
        token_dim=2048,
        cam_dim=2048,
        inner_dim=256,
        num_scales=4,
        out_ch=3,
    ).to(device)

    feats, aux_feats = encoder(x)
    feat = [item for t in feats for item in t]
    print(f"Extracted features shapes: {[f.shape for f in feat]}")
    print(f"Auxiliary features shapes: {[f.shape for f in aux_feats]}")

    pred = decoder(feats, out_size=x.shape[-2:], ref_idx=0, return_aux=True)
    print(pred["pred"].shape)   

    x = torch.randn(2, 2, 3, 336, 336).to(device)


    test_model = NormalEstimationModel(
        hf_name="depth-anything/da3-large",
        device=device,
        export_feat_layers=(5, 11, 17, 23),
        use_camera_tokens=False,
        ref_view_strategy="saddle_balanced",
    ).to(device)
    pred = test_model(x)
    print(pred.shape)

