import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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