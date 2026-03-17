import torch
import torch.nn as nn
from depth_anything_3.api import DepthAnything3



import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, ch, groups=8):
        super().__init__()
        g = min(groups, ch)
        while ch % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(g, ch)
        self.act = nn.GELU()

    def forward(self, x):
        y = self.conv1(x)
        y = self.norm1(y)
        y = self.act(y)
        y = self.conv2(y)
        y = self.norm2(y)
        return self.act(x + y)


class CameraWeightedFusion(nn.Module):
    def __init__(self, cam_dim, feat_dim):
        super().__init__()
        self.q_proj = nn.Linear(cam_dim, feat_dim)
        self.k_proj = nn.Linear(cam_dim, feat_dim)
        self.v_proj = nn.Linear(cam_dim, feat_dim)
        self.out_proj = nn.Linear(feat_dim, feat_dim)
        self.scale = feat_dim ** -0.5

    def forward(self, x, cam_tokens, ref_idx=0):
        b, n, c, h, w = x.shape
        ref_cam = cam_tokens[:, ref_idx]
        q = self.q_proj(ref_cam).unsqueeze(1)
        k = self.k_proj(cam_tokens)
        v = self.v_proj(cam_tokens)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        weights = attn.squeeze(1)
        x_fused = (x * weights[:, :, None, None, None]).sum(dim=1)
        cam_ctx = torch.matmul(attn, v).squeeze(1)
        cam_ctx = self.out_proj(cam_ctx)
        return x_fused, cam_ctx, weights


class CameraFiLM(nn.Module):
    def __init__(self, cam_dim, feat_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cam_dim, feat_dim * 2),
            nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim * 2),
        )

    def forward(self, x, cam_ctx):
        gamma, beta = self.mlp(cam_ctx).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class TokenMapProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 1, bias=False),
            nn.GroupNorm(8 if out_dim % 8 == 0 else 1, out_dim),
            nn.GELU(),
            ResBlock(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ScaleFusion(nn.Module):
    def __init__(self, num_scales, dim):
        super().__init__()
        self.weight_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.post = nn.Sequential(
            ConvGNAct(dim, dim, 3, 1, 1),
            ResBlock(dim),
        )
        self.num_scales = num_scales
        self.dim = dim

    def forward(self, feats, cam_ctxs):
        score_list = []
        for ctx in cam_ctxs:
            score_list.append(self.weight_mlp(ctx))
        scores = torch.cat(score_list, dim=1)
        weights = torch.softmax(scores, dim=1)
        fused = 0.0
        for i, feat in enumerate(feats):
            fused = fused + feat * weights[:, i].view(-1, 1, 1, 1)
        fused = self.post(fused)
        return fused, weights


class UpsampleHead(nn.Module):
    def __init__(self, in_dim, mid_dim=128, out_ch=3):
        super().__init__()
        self.block24 = nn.Sequential(
            ConvGNAct(in_dim, in_dim, 3, 1, 1),
            ResBlock(in_dim),
        )
        self.block48 = nn.Sequential(
            ConvGNAct(in_dim, mid_dim, 3, 1, 1),
            ResBlock(mid_dim),
        )
        self.block96 = nn.Sequential(
            ConvGNAct(mid_dim, mid_dim, 3, 1, 1),
            ResBlock(mid_dim),
        )
        self.block192 = nn.Sequential(
            ConvGNAct(mid_dim, mid_dim // 2, 3, 1, 1),
            ResBlock(mid_dim // 2),
        )
        self.out_conv = nn.Conv2d(mid_dim // 2, out_ch, 1)

    def forward(self, x, out_size=None):
        x = self.block24(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block48(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block96(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block192(x)
        if out_size is not None:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        x = self.out_conv(x)
        x = F.normalize(x, dim=1)
        return x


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
    print(x.shape)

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

