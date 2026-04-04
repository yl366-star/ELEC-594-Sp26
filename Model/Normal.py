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
        in_dims=(2048, 2048, 2048, 2048),
        hidden_dim=256,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
                nn.GroupNorm(16, hidden_dim),
            )
            for in_dim in in_dims
        ])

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

    def _proj_feat(self, feat, proj_layer):
        B, Fm, C, H, W = feat.shape
        feat = feat.reshape(B * Fm, C, H, W)
        feat = proj_layer(feat)
        feat = feat.reshape(B, Fm, self.hidden_dim, H, W)
        return feat

    def forward(self, feats, mask_logits, out_hw):
        assert isinstance(feats, (list, tuple)) and len(feats) == 4

        feats = [feat if feat.dim() == 5 else feat.unsqueeze(0) for feat in feats]
        f1, f2, f3, f4 = feats

        f1 = self._proj_feat(f1, self.proj[0])
        f2 = self._proj_feat(f2, self.proj[1])
        f3 = self._proj_feat(f3, self.proj[2])
        f4 = self._proj_feat(f4, self.proj[3])

        B, Fm, _, _, _ = f1.shape

        def resize_mask(mask, size):
            if mask.dim() == 4:
                mask = mask.unsqueeze(0)
            mask = mask.reshape(B * Fm, 1, mask.shape[-2], mask.shape[-1])
            mask = F.interpolate(mask, size=size, mode="bilinear", align_corners=False)
            return mask.reshape(B, Fm, 1, size[0], size[1])

        m4 = resize_mask(mask_logits, f4.shape[-2:])
        m3 = resize_mask(mask_logits, f3.shape[-2:])
        m2 = resize_mask(mask_logits, f2.shape[-2:])
        m1 = resize_mask(mask_logits, f1.shape[-2:])

        def add_mask(feat, mask):
            B, Fm, C, H, W = feat.shape
            feat = feat.reshape(B * Fm, C, H, W)
            mask = mask.reshape(B * Fm, 1, H, W)
            feat = feat + self.mask_proj(torch.sigmoid(mask))
            return feat.reshape(B, Fm, C, H, W)

        f4 = add_mask(f4, m4)
        f3 = add_mask(f3, m3)
        f2 = add_mask(f2, m2)
        f1 = add_mask(f1, m1)

        def flatten_bt(x):
            B, Fm, C, H, W = x.shape
            return x.reshape(B * Fm, C, H, W)

        f4 = flatten_bt(f4)
        f3 = flatten_bt(f3)
        f2 = flatten_bt(f2)
        f1 = flatten_bt(f1)

        path4 = self.scratch_refine4(f4)
        path3 = self.scratch_refine3(path4, f3)
        path2 = self.scratch_refine2(path3, f2)
        path1 = self.scratch_refine1(path2, f1)

        out = self.out_conv(path1)
        out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=False)
        out = F.normalize(out, p=2, dim=1, eps=1e-6)
        out = out.reshape(B, Fm, 3, out_hw[0], out_hw[1])

        return out