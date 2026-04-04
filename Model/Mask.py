import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, num_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels, hidden_channels=None, num_groups=8):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = channels
        self.conv1 = ConvGNAct(channels, hidden_channels, 3, 1, 1, num_groups=num_groups)
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(num_groups, channels), num_channels=channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class FeatureFusionBlock(nn.Module):
    def __init__(self, dim, num_groups=8):
        super().__init__()
        self.res1 = ResidualConvBlock(dim, num_groups=num_groups)
        self.res2 = ResidualConvBlock(dim, num_groups=num_groups)

    def forward(self, x, skip=None, size=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + skip
        x = self.res1(x)
        x = self.res2(x)
        if size is not None and x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x


class MaskDecoderHead(nn.Module):
    def __init__(
        self,
        in_dims=(2048, 2048, 2048, 2048),
        hidden_dim=256,
        num_groups=8,
    ):
        super().__init__()

        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(min(num_groups, hidden_dim), hidden_dim),
            )
            for in_dim in in_dims
        ])

        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
        ])

        self.refine4 = FeatureFusionBlock(hidden_dim, num_groups)
        self.refine3 = FeatureFusionBlock(hidden_dim, num_groups)
        self.refine2 = FeatureFusionBlock(hidden_dim, num_groups)
        self.refine1 = FeatureFusionBlock(hidden_dim, num_groups)

        self.out_conv = nn.Sequential(
            ConvGNAct(hidden_dim, hidden_dim // 2, 3, 1, 1, num_groups=num_groups),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

    def _reshape_proj_resize(self, x, proj, resize):
        x = proj(x)
        x = resize(x)
        return x

    def forward(self, feats, out_size=None, return_logits=True):
        assert isinstance(feats, (list, tuple)) and len(feats) == 4

        f1, f2, f3, f4 = feats

        f1 = self._reshape_proj_resize(f1, self.proj[0], self.resize_layers[0])
        f2 = self._reshape_proj_resize(f2, self.proj[1], self.resize_layers[1])
        f3 = self._reshape_proj_resize(f3, self.proj[2], self.resize_layers[2])
        f4 = self._reshape_proj_resize(f4, self.proj[3], self.resize_layers[3])

        path4 = self.refine4(f4, size=f3.shape[-2:])
        path3 = self.refine3(path4, f3, size=f2.shape[-2:])
        path2 = self.refine2(path3, f2, size=f1.shape[-2:])
        path1 = self.refine1(path2, f1)

        logits = self.out_conv(path1)

        if out_size is not None:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)

        if return_logits:
            return logits
        return torch.sigmoid(logits)