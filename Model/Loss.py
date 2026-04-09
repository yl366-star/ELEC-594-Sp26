import torch
import torch.nn.functional as F
from Model.geometry_utils import matrix_to_quaternion_wxyz


def _normalize_normals(n, eps=1e-6):
    return F.normalize(n, p=2, dim=1, eps=eps)


def _erode_mask(mask, k=1):
    if mask is None:
        return None
    m = mask.float()
    for _ in range(max(0, int(k))):
        m = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
    return (m > 0.5).float()


def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)


def mask_bce_dice_loss(mask_logits, mask_gt):
    if mask_gt.dim() == 3:
        mask_gt = mask_gt.unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(mask_logits, mask_gt)
    prob = torch.sigmoid(mask_logits)
    inter = (prob * mask_gt).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1e-6) / (union + 1e-6)).mean()
    return bce + dice


def rotation_geodesic_loss(R_pred, R_gt, eps=1e-6):
    R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos = ((trace - 1.0) / 2.0).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(cos)
    return theta


def pose_loss_matrix(pred_pose, gt_pose, rot_w=1.0, trans_w=1.0):
    pred_q = pred_pose[..., :4]
    pred_t = pred_pose[..., 4:]

    R_pred = quaternion_to_matrix_wxyz(pred_q)
    R_gt = gt_pose[..., :3, :3]
    t_gt = gt_pose[..., :3, 3]

    rot = rotation_geodesic_loss(R_pred, R_gt)
    trans = F.l1_loss(pred_t, t_gt, reduction="none").sum(dim=-1)

    return rot_w * rot.mean() + trans_w * trans.mean()



def pose_loss_qt(pred_pose, gt_pose, rot_w=1.0, trans_w=1.0):
    
    # TODO: shape
    pred_q = F.normalize(pred_pose[..., :4], dim=-1)
    pred_t = pred_pose[..., 4:]

    gt_R = gt_pose[..., :3, :3]
    gt_t = gt_pose[..., :3, 3]
    gt_q = matrix_to_quaternion_wxyz(gt_R)

    qdot = (pred_q * gt_q).sum(dim=-1).abs().clamp(0.0, 1.0)
    rot = 1.0 - qdot

    trans = F.l1_loss(pred_t, gt_t, reduction="none").sum(dim=-1)

    return rot_w * rot.mean() + trans_w * trans.mean()

def normal_cosine_loss(pred_normals, gt_normals, valid_mask=None):
    pred = _normalize_normals(pred_normals)
    gt = _normalize_normals(gt_normals)

    cos = torch.sum(pred * gt, dim=1, keepdim=True)
    cos = torch.clamp(cos, -1.0, 1.0)
    loss = (1 - cos) + 0.1 * (1 - cos**2)

    if valid_mask is not None:
        vm = valid_mask.float()
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)


def _compute_weingarten(normals):
    normals = _normalize_normals(normals)

    nx = 0.5 * (normals[:, :, 1:-1, 2:] - normals[:, :, 1:-1, :-2])
    ny = 0.5 * (normals[:, :, 2:, 1:-1] - normals[:, :, :-2, 1:-1])
    n = normals[:, :, 1:-1, 1:-1]

    n = n.permute(0, 2, 3, 1).unsqueeze(-1)
    nx = nx.permute(0, 2, 3, 1).unsqueeze(-1)
    ny = ny.permute(0, 2, 3, 1).unsqueeze(-1)

    I = torch.eye(3, device=normals.device, dtype=normals.dtype).view(1, 1, 1, 3, 3)
    proj = I - torch.matmul(n, n.transpose(-1, -2))

    nx_t = torch.matmul(proj, nx).squeeze(-1)
    ny_t = torch.matmul(proj, ny).squeeze(-1)
    nx = nx.squeeze(-1)
    ny = ny.squeeze(-1)

    W11 = -torch.sum(nx_t * nx, dim=-1)
    W12 = -torch.sum(nx_t * ny, dim=-1)
    W21 = -torch.sum(ny_t * nx, dim=-1)
    W22 = -torch.sum(ny_t * ny, dim=-1)

    W = torch.stack(
        [
            torch.stack([W11, W12], dim=-1),
            torch.stack([W21, W22], dim=-1),
        ],
        dim=-2,
    )
    return W


def weingarten_loss(pred_normals, gt_normals, valid_mask=None, eps=1e-3, erode_k=1):
    pred = _normalize_normals(pred_normals)
    gt = _normalize_normals(gt_normals)

    Wp = _compute_weingarten(pred)
    Wg = _compute_weingarten(gt)

    diff = Wp - Wg
    loss = charbonnier(diff, eps=eps).sum(dim=(-1, -2)).unsqueeze(1)

    if valid_mask is not None:
        vm = _erode_mask(valid_mask, k=erode_k)
        vm = vm[:, :, 1:-1, 1:-1]
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)


def integrability_loss(pred_normals, valid_mask=None, eps=1e-3, erode_k=1):
    n = _normalize_normals(pred_normals)

    n_x = n[:, 0:1]
    n_y = n[:, 1:2]

    dx_ny = 0.5 * (n_y[:, :, 1:-1, 2:] - n_y[:, :, 1:-1, :-2])
    dy_nx = 0.5 * (n_x[:, :, 2:, 1:-1] - n_x[:, :, :-2, 1:-1])

    resid = dx_ny - dy_nx
    loss = charbonnier(resid, eps=eps)

    if valid_mask is not None:
        vm = _erode_mask(valid_mask, k=erode_k)
        vm = vm[:, :, 1:-1, 1:-1]
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)

def curvature_flow_ranking_loss(pred_normals, tracks, track_vis=None, flow_margin=1.0, curv_margin=0.01):
    B, S, N, _ = tracks.shape
    _, _, _, H, W = pred_normals.shape

    ref_normals = pred_normals[:, 0]
    W_map = _compute_weingarten(ref_normals)
    
    W11 = W_map[..., 0, 0]
    W12 = W_map[..., 0, 1]
    W21 = W_map[..., 1, 0]
    W22 = W_map[..., 1, 1]
    curv_map = torch.sqrt(W11**2 + W12**2 + W21**2 + W22**2 + 1e-6)
    
    curv_map = F.pad(curv_map, (1, 1, 1, 1), mode='replicate').unsqueeze(1)

    disp = tracks - tracks[:, 0:1, :, :]
    flow_mag = torch.norm(disp, dim=-1).mean(dim=1)

    ref_tracks = tracks[:, 0, :, :]
    grid_x = 2.0 * ref_tracks[..., 0] / max(W - 1, 1) - 1.0
    grid_y = 2.0 * ref_tracks[..., 1] / max(H - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(1)

    sampled_curv = F.grid_sample(curv_map, grid, mode='bilinear', padding_mode='border', align_corners=True)
    sampled_curv = sampled_curv.squeeze(1).squeeze(1)

    loss = torch.tensor(0.0, device=pred_normals.device)
    valid_batches = 0

    if track_vis is not None:
        mask = (track_vis[:, 0] > 0) & (track_vis.sum(dim=1) > 1) 
    else:
        mask = torch.ones((B, N), dtype=torch.bool, device=pred_normals.device)

    for b in range(B):
        v_mask = mask[b]
        if v_mask.sum() < 2:
            continue

        f_val = flow_mag[b, v_mask]
        c_val = sampled_curv[b, v_mask]

        f_diff = f_val.unsqueeze(1) - f_val.unsqueeze(0)
        c_diff = c_val.unsqueeze(1) - c_val.unsqueeze(0)

        valid_pairs = torch.abs(f_diff) > flow_margin
        
        if valid_pairs.sum() > 0:
            target_sign = torch.sign(f_diff[valid_pairs])
            ranking_loss = F.margin_ranking_loss(
                c_diff[valid_pairs],
                torch.zeros_like(c_diff[valid_pairs]),
                target_sign,
                margin=curv_margin
            )
            loss += ranking_loss
            valid_batches += 1

    if valid_batches > 0:
        return loss / valid_batches
    return loss

def flow_divergence_sign_loss(pred_normals, tracks, track_vis=None, neighborhood=50.0, flow_margin=0.5, curv_margin=0.01):
    B, S, N, _ = tracks.shape
    _, _, _, H, W = pred_normals.shape

    ref_normals = pred_normals[:, 0]
    W_map = _compute_weingarten(ref_normals)

    trace = W_map[..., 0, 0] + W_map[..., 1, 1]
    trace = F.pad(trace, (1, 1, 1, 1), mode='replicate').unsqueeze(1)

    ref_tracks = tracks[:, 0, :, :]
    grid_x = 2.0 * ref_tracks[..., 0] / max(W - 1, 1) - 1.0
    grid_y = 2.0 * ref_tracks[..., 1] / max(H - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(1)

    sampled_trace = F.grid_sample(trace, grid, mode='bilinear', padding_mode='border', align_corners=True)
    sampled_trace = sampled_trace.squeeze(1).squeeze(1)

    loss = torch.tensor(0.0, device=pred_normals.device)
    valid_batches = 0

    if track_vis is not None:
        mask = (track_vis[:, 0] > 0) & (track_vis.sum(dim=1) > 1)
    else:
        mask = torch.ones((B, N), dtype=torch.bool, device=pred_normals.device)

    for b in range(B):
        v_mask = mask[b]
        if v_mask.sum() < 2:
            continue

        pts = tracks[b, :, v_mask, :]
        c_val = sampled_trace[b, v_mask]

        d0 = torch.cdist(pts[0], pts[0])
        d_t_sum = torch.zeros_like(d0)
        for t in range(1, S):
            d_t_sum += torch.cdist(pts[t], pts[t])
        d_t_mean = d_t_sum / max(S - 1, 1)

        delta_d = d_t_mean - d0
        c_pair = c_val.unsqueeze(1) + c_val.unsqueeze(0)

        valid_pairs = (d0 > 0.1) & (d0 < neighborhood) & (torch.abs(delta_d) > flow_margin)

        if valid_pairs.sum() > 0:
            target_sign = torch.sign(delta_d[valid_pairs])
            div_loss = F.margin_ranking_loss(
                c_pair[valid_pairs],
                torch.zeros_like(c_pair[valid_pairs]),
                target_sign,
                margin=curv_margin
            )
            loss += div_loss
            valid_batches += 1

    if valid_batches > 0:
        return loss / valid_batches
    return loss


def combined_mirror_geometry_loss(
    pred_normals,
    gt_normals,
    pred_mask,
    gt_mask,
    tracks,
    pred_pose = None,
    gt_pose = None,
    track_vis=None,
    w_normal=1.0,
    w_weingarten=0.0,
    w_integrability=0.0,
    w_pose=1.0,
    w_mask=1.0,
    w_physics=0.5,
    w_divergence=0.5,
    weingarten_eps=1e-3,
    integrability_eps=1e-3,
    mask_erode_k=1,
    flow_margin=1.0,
    div_neighborhood=50.0,
    div_flow_margin=0.5,
):
    B, S = pred_normals.shape[:2]
    
    pred_normals_flat = pred_normals.view(B * S, 3, *pred_normals.shape[-2:])
    gt_normals_flat = gt_normals.view(B * S, 3, *gt_normals.shape[-2:])
    pred_mask_flat = pred_mask.view(B * S, 1, *pred_mask.shape[-2:])
    gt_mask_flat = gt_mask.view(B * S, 1, *gt_mask.shape[-2:])

    ln = normal_cosine_loss(pred_normals_flat, gt_normals_flat, valid_mask=gt_mask_flat)
    
    if w_weingarten > 0:
        lw = weingarten_loss(
            pred_normals_flat, gt_normals_flat, valid_mask=gt_mask_flat, 
            eps=weingarten_eps, erode_k=mask_erode_k
        )
    else:
        lw = torch.tensor(0.0, device=pred_normals.device)

    if w_integrability > 0:
        li = integrability_loss(
            pred_normals_flat, valid_mask=gt_mask_flat, 
            eps=integrability_eps, erode_k=mask_erode_k
        )
    else:
        li = torch.tensor(0.0, device=pred_normals.device)
    
    if w_pose > 0:
        l_pose = pose_loss_qt(pred_pose, gt_pose)
    else:
        l_pose = torch.tensor(0.0, device=pred_normals.device)
    
    if w_mask > 0:
        l_mask = mask_bce_dice_loss(pred_mask_flat, gt_mask_flat)
    else:
        l_mask = torch.tensor(0.0, device=pred_normals.device)

    l_physics = torch.tensor(0.0, device=pred_normals.device)
    if w_physics > 0:
        l_physics = curvature_flow_ranking_loss(
            pred_normals, tracks, track_vis=track_vis, 
            flow_margin=flow_margin
        )

    l_divergence = torch.tensor(0.0, device=pred_normals.device)
    if w_divergence > 0:
        l_divergence = flow_divergence_sign_loss(
            pred_normals, tracks, track_vis=track_vis,
            neighborhood=div_neighborhood, flow_margin=div_flow_margin
        )

    total = (w_normal * ln + 
             w_weingarten * lw + 
             w_integrability * li + 
             w_pose * l_pose + 
             w_mask * l_mask + 
             w_physics * l_physics +
             w_divergence * l_divergence)
             
    return total, {
        "normal": ln, 
        "weingarten": lw, 
        "integrability": li, 
        "pose": l_pose, 
        "mask": l_mask, 
        "physics": l_physics,
        "divergence": l_divergence
    }