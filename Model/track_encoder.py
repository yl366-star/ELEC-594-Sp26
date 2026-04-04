import torch
import torch.nn as nn
import torch.nn.functional as F

from Model.geometry_utils import calculate_rel_pose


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
    def __init__(self, pose_dim=128, embed_dim=128):
        super().__init__()
        self.embed = TrajectoryEmbedding(
            in_dim=2 + 2 + 1 + 1 + pose_dim,
            embed_dim=embed_dim,
        )
        self.rel_pose_embed = RelPoseEmbed(
            in_dim=7,
            embed_dim=pose_dim,
        )

    def forward(self, tracks, vis, pose_7d, conf, return_pairwise=False):
        B, F, P, _ = tracks.shape

        ref_tracks = tracks[:, :, None, :, :]
        obs_tracks = tracks[:, None, :, :, :]
        dx = obs_tracks - ref_tracks

        ref_pose = pose_7d[:, :, None, :].expand(B, F, F, 7)
        obs_pose = pose_7d[:, None, :, :].expand(B, F, F, 7)
        rel_pose_7d = calculate_rel_pose(ref_pose, obs_pose)

        # print(f"ref_pose shape: {ref_pose.shape}, obs_pose shape: {obs_pose.shape}, rel_pose_7d shape: {rel_pose_7d.shape}")

        rel_pose_embed = self.rel_pose_embed(rel_pose_7d)
        rel_pose_expand = rel_pose_embed[:, :, :, None, :].expand(B, F, F, P, rel_pose_embed.shape[-1])

        obs_tracks_expand = obs_tracks.expand(B, F, F, P, 2)
        vis_expand = vis[:, None, :, :].expand(B, F, F, P).unsqueeze(-1).float()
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
        z_traj = (feat * weight).sum(dim=2) / weight_sum


        if return_pairwise:
            return z_traj, feat, rel_pose_7d

        return z_traj