import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(in_ch, out_ch, norm=norm)

    def forward(self, x):
        return self.block(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, norm=True, bilinear=True):
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.conv = ConvBlock(in_ch + skip_ch, out_ch, norm=norm)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
            self.conv = ConvBlock(in_ch + skip_ch, out_ch, norm=norm)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class PoseMLP(nn.Module):
    def __init__(self, in_dim=6, out_dim=64, num_frames=4):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
        )

        self.net2 = nn.Sequential(
            nn.Linear(num_frames, num_frames * 2),
            nn.ReLU(inplace=True),
            nn.Linear(num_frames * 2, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, pose):
        B, N, D = pose.shape
        p = pose.reshape(B*N, D)
        p = self.net1(p)  
        p = p.reshape(B, N, -1)
        p = p.permute(0, 2, 1)
        p = self.net2(p)
        p = p.squeeze(-1)
        return p

class FlowEncoder(nn.Module):
    def __init__(self, in_ch=2, out_ch=64, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, flow):
        return self.net(flow)

class UNetMultiFrameNormals(nn.Module):
    def __init__(
        self,
        num_frames=4,
        in_rgb_ch=3,
        use_mask=True,
        use_pose=False,
        pose_embed_ch=64,
        use_flow=False,
        flow_embed_ch=64,
        base_ch=64,
        bilinear=True,
        norm=True,
        fuse_mask_mode="ref",  # "ref" or "union"
    ):
        super().__init__()
        assert num_frames >= 1
        assert fuse_mask_mode in ["ref", "union"]
        self.num_frames = num_frames
        self.use_mask = use_mask
        self.use_pose = use_pose
        self.use_flow = use_flow
        self.fuse_mask_mode = fuse_mask_mode

        pose_dim = 6  # assuming 6-DoF pose for each frame

        in_ch = in_rgb_ch * num_frames + (num_frames if use_mask else 0)

        self.inc = ConvBlock(in_ch, base_ch, norm=norm)
        self.down1 = Down(base_ch, base_ch * 2, norm=norm)
        self.down2 = Down(base_ch * 2, base_ch * 4, norm=norm)
        self.down3 = Down(base_ch * 4, base_ch * 8, norm=norm)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_ch * 8, (base_ch * 16) // factor, norm=norm)
        self.pose_embed_ch = pose_embed_ch

        bottleneck_ch = (base_ch * 16) // factor
        extra_ch = 0

        if use_pose:
            self.pose_mlp = PoseMLP(in_dim=pose_dim, out_dim=pose_embed_ch)
            extra_ch += pose_embed_ch 

        flow_in_ch = 2 * (num_frames - 1)

        if use_flow:
            self.flow_enc = FlowEncoder(in_ch=flow_in_ch, out_ch=flow_embed_ch, norm=norm)
            extra_ch += flow_embed_ch

        if use_mask:
            extra_ch += num_frames

        self.bottleneck_fuse = ConvBlock(bottleneck_ch + extra_ch, bottleneck_ch, norm=norm)

        self.up1 = Up(bottleneck_ch, base_ch * 8, base_ch * 8 // factor, norm=norm, bilinear=bilinear)
        self.up2 = Up(base_ch * 8 // factor, base_ch * 4, base_ch * 4 // factor, norm=norm, bilinear=bilinear)
        self.up3 = Up(base_ch * 4 // factor, base_ch * 2, base_ch * 2 // factor, norm=norm, bilinear=bilinear)
        self.up4 = Up(base_ch * 2 // factor, base_ch, base_ch, norm=norm, bilinear=bilinear)

        self.outc = nn.Conv2d(base_ch, 3, 1)

    def _to_1ch(self, m):
        if m.dim() == 3:
            return m.unsqueeze(1)
        if m.dim() == 4 and m.shape[1] == 1:
            return m
        return m

    def _downsample_to(self, x, size_hw):
        return F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)

    def _pack_frames(self, frames):
        if isinstance(frames, (list, tuple)):
            return torch.cat(frames, dim=1)
        return frames

    def _pack_masks(self, masks, rgb_shape_hw):
        if masks is None:
            raise ValueError("masks is required when use_mask=True")

        if isinstance(masks, (list, tuple)):
            assert len(masks) == self.num_frames
            ms = [self._to_1ch(m.float()) for m in masks]
            ms = [F.interpolate(m, size=rgb_shape_hw, mode="nearest") if m.shape[-2:] != rgb_shape_hw else m for m in ms]
            mcat = torch.cat(ms, dim=1)  # (B, num_frames, H, W)
            return mcat
        else:
            m = masks
            if m.dim() == 3:
                m = m.unsqueeze(1)
            if m.dim() != 4:
                raise ValueError("masks must be list/tuple of (B,1,H,W) or a tensor (B,num_frames,H,W)/(B,1,H,W)")
            if m.shape[-2:] != rgb_shape_hw:
                m = F.interpolate(m.float(), size=rgb_shape_hw, mode="nearest")
            if m.shape[1] == 1:
                if self.num_frames > 1:
                    m = m.repeat(1, self.num_frames, 1, 1)
            else:
                assert m.shape[1] == self.num_frames
            return m.float()

    def _fuse_mask_for_bottleneck(self, mcat):
        if self.fuse_mask_mode == "ref":
            return mcat[:, 0:1, ...]
        return torch.clamp(mcat.max(dim=1, keepdim=True).values, 0.0, 1.0)

    def forward(self, rgb_frames, masks=None, pose=None, flow=None):
        x = rgb_frames  # (B, 3*num_frames, H, W)
        H, W = x.shape[-2], x.shape[-1]

        if self.use_mask:
            mcat = masks  # (B, num_frames, H, W)
            x = torch.cat([x, mcat], dim=1)

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        fuse_list = [x5]
        

        if self.use_pose:
            if pose is None:
                raise ValueError("pose is required when use_pose=True")
            
            p = self.pose_mlp(pose)  # (B, pose_embed_ch, num_frames-1)
            p = p.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x5.shape[-2], x5.shape[-1])
            fuse_list.append(p)

        if self.use_flow:
            if flow is None:
                raise ValueError("flow is required when use_flow=True")
            if flow.shape[-2:] != (H, W):
                flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
            f = self.flow_enc(flow)
            if f.shape[-2:] != x5.shape[-2:]:
                f = self._downsample_to(f, x5.shape[-2:])
            fuse_list.append(f)

        if self.use_mask:
            mb = mcat
            if mb.shape[-2:] != x5.shape[-2:]:
                mb = self._downsample_to(mb, x5.shape[-2:])
            fuse_list.append(mb)

        # for i in range(0, len(fuse_list)):
        #     print(f"fuse_list[{i}] shape: {fuse_list[i].shape}")

        xb = torch.cat(fuse_list, dim=1)
        xb = self.bottleneck_fuse(xb)

        x = self.up1(xb, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        out = self.outc(x)
        out = F.normalize(out, p=2, dim=1, eps=1e-6)
        out = out.permute(0, 2, 3, 1)
        return out