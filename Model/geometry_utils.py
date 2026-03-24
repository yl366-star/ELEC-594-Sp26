import torch
import torch.nn.functional as F
import math
import numpy as np


def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_rotate(q, v):
    qv = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def pose_inverse(pose_7d):
    q = pose_7d[..., :4]
    t = pose_7d[..., 4:]
    q_inv = quat_conj(q)
    t_inv = -quat_rotate(q_inv, t)
    return torch.cat([q_inv, t_inv], dim=-1)


def pose_compose(p1, p2):
    q1, t1 = p1[..., :4], p1[..., 4:]
    q2, t2 = p2[..., :4], p2[..., 4:]
    q = quat_mul(q1, q2)
    t = quat_rotate(q1, t2) + t1
    return torch.cat([F.normalize(q, p=2, dim=-1, eps=1e-6), t], dim=-1)


def relative_pose(ref_pose, tgt_pose):
    return pose_compose(pose_inverse(ref_pose), tgt_pose)