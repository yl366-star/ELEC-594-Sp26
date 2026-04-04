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
    q = F.normalize(q, dim=-1, eps=1e-6)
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


def matrix_to_quaternion_wxyz(R, eps=1e-8):
    m00 = R[..., 0, 0]
    m01 = R[..., 0, 1]
    m02 = R[..., 0, 2]
    m10 = R[..., 1, 0]
    m11 = R[..., 1, 1]
    m12 = R[..., 1, 2]
    m20 = R[..., 2, 0]
    m21 = R[..., 2, 1]
    m22 = R[..., 2, 2]

    trace = m00 + m11 + m22

    qw = torch.empty_like(trace)
    qx = torch.empty_like(trace)
    qy = torch.empty_like(trace)
    qz = torch.empty_like(trace)

    mask = trace > 0.0
    s = torch.sqrt(torch.clamp(trace[mask] + 1.0, min=eps)) * 2.0
    qw[mask] = 0.25 * s
    qx[mask] = (m21[mask] - m12[mask]) / s
    qy[mask] = (m02[mask] - m20[mask]) / s
    qz[mask] = (m10[mask] - m01[mask]) / s

    mask1 = (~mask) & (m00 > m11) & (m00 > m22)
    s = torch.sqrt(torch.clamp(1.0 + m00[mask1] - m11[mask1] - m22[mask1], min=eps)) * 2.0
    qw[mask1] = (m21[mask1] - m12[mask1]) / s
    qx[mask1] = 0.25 * s
    qy[mask1] = (m01[mask1] + m10[mask1]) / s
    qz[mask1] = (m02[mask1] + m20[mask1]) / s

    mask2 = (~mask) & (~mask1) & (m11 > m22)
    s = torch.sqrt(torch.clamp(1.0 + m11[mask2] - m00[mask2] - m22[mask2], min=eps)) * 2.0
    qw[mask2] = (m02[mask2] - m20[mask2]) / s
    qx[mask2] = (m01[mask2] + m10[mask2]) / s
    qy[mask2] = 0.25 * s
    qz[mask2] = (m12[mask2] + m21[mask2]) / s

    mask3 = (~mask) & (~mask1) & (~mask2)
    s = torch.sqrt(torch.clamp(1.0 + m22[mask3] - m00[mask3] - m11[mask3], min=eps)) * 2.0
    qw[mask3] = (m10[mask3] - m01[mask3]) / s
    qx[mask3] = (m02[mask3] + m20[mask3]) / s
    qy[mask3] = (m12[mask3] + m21[mask3]) / s
    qz[mask3] = 0.25 * s

    q = torch.stack([qw, qx, qy, qz], dim=-1)
    q = F.normalize(q, dim=-1)
    return q



def quaternion_to_matrix_wxyz(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z

    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    R = torch.stack([
        ww + xx - yy - zz, 2 * (xy - wz),       2 * (xz + wy),
        2 * (xy + wz),       ww - xx + yy - zz, 2 * (yz - wx),
        2 * (xz - wy),       2 * (yz + wx),     ww - xx - yy + zz
    ], dim=-1)

    return R.view(q.shape[:-1] + (3, 3))

def calculate_rel_pose(ref_pose, tgt_pose):
    q_ref = ref_pose[..., :4]
    t_ref = ref_pose[..., 4:]
    q_tgt = tgt_pose[..., :4]
    t_tgt = tgt_pose[..., 4:]

    q_rel = quat_mul(quat_conj(q_ref), q_tgt)
    t_rel = quat_rotate(quat_conj(q_ref), t_tgt - t_ref)

    return torch.cat([q_rel, t_rel], dim=-1)

