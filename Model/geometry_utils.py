import torch
import torch.nn.functional as F

def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)

def quat_rotate(q, v):
    q = F.normalize(q, p=2, dim=-1, eps=1e-6)
    qv = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]

def pose_inverse(pose_7d):
    q, t = pose_7d[..., :4], pose_7d[..., 4:]
    q_inv = quat_conj(q)
    t_inv = -quat_rotate(q_inv, t)
    return torch.cat([q_inv, t_inv], dim=-1)

def pose_compose(p1, p2):
    q1, t1 = p1[..., :4], p1[..., 4:]
    q2, t2 = p2[..., :4], p2[..., 4:]
    q = F.normalize(quat_mul(q1, q2), p=2, dim=-1, eps=1e-6)
    t = quat_rotate(q1, t2) + t1
    return torch.cat([q, t], dim=-1)

def relative_pose(ref_pose, tgt_pose):
    return pose_compose(pose_inverse(ref_pose), tgt_pose)

def calculate_rel_pose(ref_pose, tgt_pose):
    q_ref, t_ref = ref_pose[..., :4], ref_pose[..., 4:]
    q_tgt, t_tgt = tgt_pose[..., :4], tgt_pose[..., 4:]
    
    q_inv = quat_conj(q_ref)
    q_rel = F.normalize(quat_mul(q_inv, q_tgt), p=2, dim=-1, eps=1e-6)
    t_rel = quat_rotate(q_inv, t_tgt - t_ref)
    
    return torch.cat([q_rel, t_rel], dim=-1)

def matrix_to_quaternion_wxyz(R, eps=1e-8):
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = m00 + m11 + m22

    def safe_sqrt(x):
        return torch.sqrt(torch.clamp(x, min=0.0))

    qw = safe_sqrt(1.0 + trace) / 2.0
    qx = safe_sqrt(1.0 + m00 - m11 - m22) / 2.0
    qy = safe_sqrt(1.0 - m00 + m11 - m22) / 2.0
    qz = safe_sqrt(1.0 - m00 - m11 + m22) / 2.0

    qx = torch.where(m21 < m12, -qx, qx)
    qy = torch.where(m02 < m20, -qy, qy)
    qz = torch.where(m10 < m01, -qz, qz)

    q = torch.stack([qw, qx, qy, qz], dim=-1)
    return F.normalize(q, p=2, dim=-1, eps=eps)

def quaternion_to_matrix_wxyz(q):
    q = F.normalize(q, p=2, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)

    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    R = torch.stack([
        ww + xx - yy - zz, 2 * (xy - wz),       2 * (xz + wy),
        2 * (xy + wz),       ww - xx + yy - zz, 2 * (yz - wx),
        2 * (xz - wy),       2 * (yz + wx),     ww - xx - yy + zz
    ], dim=-1)

    return R.view(q.shape[:-1] + (3, 3))

def matrix_4x4_to_pose_7d(matrix):
    R = matrix[..., :3, :3]
    t = matrix[..., :3, 3]
    q = matrix_to_quaternion_wxyz(R)
    return torch.cat([q, t], dim=-1)

def pose_7d_to_matrix_4x4(pose_7d):
    q, t = pose_7d[..., :4], pose_7d[..., 4:]
    R = quaternion_to_matrix_wxyz(q)
    
    matrix = torch.eye(4, dtype=pose_7d.dtype, device=pose_7d.device)
    matrix = matrix.expand(pose_7d.shape[:-1] + (4, 4)).clone()
    
    matrix[..., :3, :3] = R
    matrix[..., :3, 3] = t
    return matrix

def skew_symmetric(omega):
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix [omega]_x"""
    x, y, z = omega.unbind(-1)
    zeros = torch.zeros_like(x)
    rows = [
        torch.stack([zeros,    -z,  y], dim=-1),
        torch.stack([z,  zeros,    -x], dim=-1),
        torch.stack([-y,     x, zeros], dim=-1),
    ]
    return torch.stack(rows, dim=-2)  # (..., 3, 3)


def so3_log_map(R):
    """
    SO(3) log map: rotation matrix -> axis-angle vector omega.
    (..., 3, 3) -> (..., 3)
    omega direction = rotation axis, ||omega|| = rotation angle theta.
    """
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)  # (...,)

    # (R - R^T)/2 = sin(theta) * [n]_x  =>  [n]_x entries give sin(theta)*axis components
    skew = (R - R.transpose(-1, -2)) / 2.0  # (..., 3, 3)
    omega_unnorm = torch.stack(
        [skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1
    )  # (..., 3)  =  sin(theta) * axis

    # Scale by theta / sin(theta) to recover axis*theta; limit -> 1 as theta -> 0
    sin_t = torch.sin(theta)
    coeff = torch.where(
        theta < 1e-6,
        torch.ones_like(theta),
        theta / sin_t.clamp(min=1e-8),
    )
    return omega_unnorm * coeff.unsqueeze(-1)  # (..., 3)


def se3_log_map(pose_7d):
    """
    SE(3) log map: 7D pose [qw,qx,qy,qz,tx,ty,tz] -> 6D twist [omega(3), v(3)].
    (..., 7) -> (..., 6)

    omega = SO(3) log of R  (axis-angle, no unit constraint)
    v     = V^{-1} t        (translational component in se(3))

    V^{-1} = I - 1/2 [omega]_x + c2 * [omega]_x^2
    where c2 = 1/theta^2 - (1+cos theta)/(2*theta*sin theta),  c2 -> 1/12 as theta -> 0

    Shapes (example with pairwise poses):
        pose_7d : (B, F, F, 7)
        omega   : (B, F, F, 3)
        V_inv   : (B, F, F, 3, 3)
        v       : (B, F, F, 3)
        return  : (B, F, F, 6)
    """
    q = F.normalize(pose_7d[..., :4], p=2, dim=-1, eps=1e-8)
    t = pose_7d[..., 4:]  # (..., 3)

    R = quaternion_to_matrix_wxyz(q)          # (..., 3, 3)
    omega = so3_log_map(R)                    # (..., 3)
    theta = omega.norm(dim=-1)                # (...,)

    omega_x  = skew_symmetric(omega)          # (..., 3, 3)
    omega_x2 = torch.matmul(omega_x, omega_x) # (..., 3, 3)

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    # c2 = 1/theta^2 - (1+cos)/(2*theta*sin),  Taylor limit at theta=0 is 1/12
    c2 = torch.where(
        theta < 1e-6,
        torch.full_like(theta, 1.0 / 12.0),
        1.0 / theta.clamp(min=1e-8).pow(2)
        - (1.0 + cos_t) / (2.0 * theta.clamp(min=1e-8) * sin_t.clamp(min=1e-8)),
    )  # (...,)

    # I broadcasts from (3,3) to (..., 3, 3)
    I = torch.eye(3, device=omega.device, dtype=omega.dtype)
    V_inv = I - 0.5 * omega_x + c2[..., None, None] * omega_x2  # (..., 3, 3)

    v = torch.matmul(V_inv, t.unsqueeze(-1)).squeeze(-1)  # (..., 3)

    return torch.cat([omega, v], dim=-1)  # (..., 6)


def convert_4x4_to_relative_7d(poses_4x4):
    ref_pose_inv = torch.linalg.inv(poses_4x4[:, 0:1, ...])
    rel_poses_4x4 = torch.matmul(ref_pose_inv, poses_4x4)
    return matrix_4x4_to_pose_7d(rel_poses_4x4)