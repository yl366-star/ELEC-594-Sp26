import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvUnit(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class FeatureFusionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.res1 = ResidualConvUnit(dim)
        self.res2 = ResidualConvUnit(dim)

    def forward(self, x, skip=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + skip
        x = self.res1(x)
        x = self.res2(x)
        return x


class DPTNormalHead(nn.Module):
    def __init__(
        self,
        in_dims=(1536, 1536, 1536, 1536),
        pose_dim=128,
        hidden_dim=256,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.frame_score = nn.Sequential(
            nn.Linear(pose_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
                nn.GroupNorm(16, hidden_dim),
            )
            for in_dim in in_dims
        ])

        self.pose_proj = nn.Sequential(
            nn.Linear(pose_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.mask_proj = nn.Sequential(
            nn.Conv2d(1, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )

        self.scratch_refine4 = FeatureFusionBlock(hidden_dim)
        self.scratch_refine3 = FeatureFusionBlock(hidden_dim)
        self.scratch_refine2 = FeatureFusionBlock(hidden_dim)
        self.scratch_refine1 = FeatureFusionBlock(hidden_dim)

        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 3, 1),
        )

    def _fuse_multiframe(self, feat, rel_pose_embed, ref_index, proj_layer):
        B, N, C, H, W = feat.shape

        feat = feat.view(B * N, C, H, W)
        feat = proj_layer(feat)
        feat = feat.view(B, N, self.hidden_dim, H, W)

        pose_feat = self.pose_proj(rel_pose_embed)
        feat = feat + pose_feat.unsqueeze(-1).unsqueeze(-1)

        score = self.frame_score(rel_pose_embed).squeeze(-1)
        attn = torch.softmax(score, dim=1)

        fused = (feat * attn[:, :, None, None, None]).sum(dim=1)
        fused = fused + feat[:, ref_index]

        return fused

    def forward(self, feats, mask_logits, rel_pose_embed, out_hw, ref_index=0):
        assert isinstance(feats, (list, tuple)) and len(feats) == 4

        f1, f2, f3, f4 = feats

        f1 = self._fuse_multiframe(f1, rel_pose_embed, ref_index, self.proj[0])
        f2 = self._fuse_multiframe(f2, rel_pose_embed, ref_index, self.proj[1])
        f3 = self._fuse_multiframe(f3, rel_pose_embed, ref_index, self.proj[2])
        f4 = self._fuse_multiframe(f4, rel_pose_embed, ref_index, self.proj[3])

        m4 = F.interpolate(mask_logits, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        m3 = F.interpolate(mask_logits, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        m2 = F.interpolate(mask_logits, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        m1 = F.interpolate(mask_logits, size=f1.shape[-2:], mode="bilinear", align_corners=False)

        f4 = f4 + self.mask_proj(torch.sigmoid(m4))
        f3 = f3 + self.mask_proj(torch.sigmoid(m3))
        f2 = f2 + self.mask_proj(torch.sigmoid(m2))
        f1 = f1 + self.mask_proj(torch.sigmoid(m1))

        path4 = self.scratch_refine4(f4)
        path3 = self.scratch_refine3(path4, f3)
        path2 = self.scratch_refine2(path3, f2)
        path1 = self.scratch_refine1(path2, f1)

        out = self.out_conv(path1)
        out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=False)
        out = F.normalize(out, p=2, dim=1, eps=1e-6)
        return out

