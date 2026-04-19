import torch
import torch.nn as nn
import torch.nn.functional as F

from Model.geometry_utils import calculate_rel_pose, se3_log_map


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


class TrajectoryEmbedding(nn.Module):
    def __init__(self, in_dim, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class TrajectoryTokenEncoder(nn.Module):
    def __init__(self, pose_dim=128, embed_dim=128, img_size=336, num_temporal_heads=4):
        super().__init__()
        self.img_size = img_size

        self.embed = TrajectoryEmbedding(
            in_dim=2 + 2 + 1 + 1 + pose_dim,
            embed_dim=embed_dim,
        )
        self.rel_pose_embed = RelPoseEmbed(
            in_dim=6,   # se(3) Lie algebra: 3 rotation (axis-angle) + 3 translation
            embed_dim=pose_dim,
        )

        # Spatial position encoding: sinusoidal (x, y) → embed_dim.
        # Encodes WHERE in the image each track point is so that image patches
        # can learn to attend to spatially nearby tracks.
        self.pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),   # input: [sin(πx), cos(πx), sin(πy), cos(πy)]
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Temporal self-attention across the frame dimension.
        # Each track point attends to its own trajectory across all F frames,
        # so each token carries full cross-frame context before entering fusion.
        # Operates on (B*P, F, C) — cheap: B*P sequences of length F.
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_temporal_heads,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(embed_dim)

    def forward(self, tracks, vis, pose_7d, conf, return_pairwise=False):
        B, F, P, _ = tracks.shape

        ref_tracks = tracks[:, :, None, :, :]
        obs_tracks = tracks[:, None, :, :, :]
        dx = obs_tracks - ref_tracks

        ref_pose = pose_7d[:, :, None, :].expand(B, F, F, 7)
        obs_pose = pose_7d[:, None, :, :].expand(B, F, F, 7)
        rel_pose_7d  = calculate_rel_pose(ref_pose, obs_pose)  # (B, F, F, 7)
        rel_pose_lie = se3_log_map(rel_pose_7d)               # (B, F, F, 6)

        rel_pose_embed = self.rel_pose_embed(rel_pose_lie)    # (B, F, F, 128)
        rel_pose_expand = rel_pose_embed[:, :, :, None, :].expand(B, F, F, P, rel_pose_embed.shape[-1])

        obs_tracks_expand = obs_tracks.expand(B, F, F, P, 2)
        vis_expand  = vis[:, None, :, :].expand(B, F, F, P).unsqueeze(-1).float()
        conf_expand = conf[:, None, :, :].expand(B, F, F, P).unsqueeze(-1).float()
        feat = torch.cat(
            [
                obs_tracks_expand,
                dx,
                vis_expand,
                conf_expand,
                rel_pose_expand,
            ],
            dim=-1,
        )

        feat = self.embed(feat)

        weight = (vis[:, None, :, :] * conf[:, None, :, :]).unsqueeze(-1).float()
        weight_sum = weight.sum(dim=2) + 1e-6
        z_traj = (feat * weight).sum(dim=2) / weight_sum   # (B, F, P, embed_dim)

        # ── Spatial position encoding ────────────────────────────────────────
        # Encode the pixel location of each track point so the cross-attention
        # in FusionModule can learn spatial proximity (image patch ↔ nearby track).
        pos_norm = tracks / self.img_size                   # (B, F, P, 2) in [0, 1]
        pos_enc  = torch.cat([
            torch.sin(pos_norm * torch.pi),
            torch.cos(pos_norm * torch.pi),
        ], dim=-1)                                          # (B, F, P, 4)
        z_traj = z_traj + self.pos_embed(pos_enc)

        # ── Temporal self-attention ──────────────────────────────────────────
        # Each track point attends across all F frames independently.
        # Reshape (B, F, P, C) → (B*P, F, C) so MHA sees F-length sequences.
        C = z_traj.shape[-1]
        z_t = z_traj.permute(0, 2, 1, 3).reshape(B * P, F, C)   # (B*P, F, C)
        attn_out, _ = self.temporal_attn(z_t, z_t, z_t, need_weights=False)
        z_t = self.temporal_norm(z_t + attn_out)
        z_traj = z_t.reshape(B, P, F, C).permute(0, 2, 1, 3)    # (B, F, P, C)

        if return_pairwise:
            return z_traj, feat, rel_pose_7d

        return z_traj
