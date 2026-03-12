import torch
import torch.nn.functional as F


def _normalize_normals(n, eps=1e-6):
    B, H, W, NC = n.shape
    n = n.reshape(B, H, W, -1, 3)
    n = F.normalize(n, p=2, dim=-1, eps=eps)
    return n.reshape(B, H, W, NC)


def _erode_mask(mask, k=1):
    if mask is None:
        return None
    m = mask.permute(0, 3, 1, 2).float()
    for _ in range(max(0, int(k))):
        m = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
    m = (m > 0.5).float()
    return m.permute(0, 2, 3, 1)


def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)


def normal_cosine_loss(pred_normals, gt_normals, valid_mask=None):
    pred = _normalize_normals(pred_normals).reshape(pred_normals.shape[0], pred_normals.shape[1], pred_normals.shape[2], -1, 3)
    gt = _normalize_normals(gt_normals).reshape(gt_normals.shape[0], gt_normals.shape[1], gt_normals.shape[2], -1, 3)

    cos = torch.sum(pred * gt, dim=-1)
    loss = 1.0 - cos

    if valid_mask is not None:
        vm = valid_mask.float()
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)


def _compute_weingarten(normals):
    B, H, W, NC = normals.shape
    normals = normals.reshape(B, H, W, -1, 3)

    nx = 0.5 * (normals[:, 1:-1, 2:, :, :] - normals[:, 1:-1, :-2, :, :])
    ny = 0.5 * (normals[:, 2:, 1:-1, :, :] - normals[:, :-2, 1:-1, :, :])
    n = normals[:, 1:-1, 1:-1, :, :]

    I = torch.eye(3, device=normals.device, dtype=normals.dtype).view(1, 1, 1, 1, 3, 3)
    n_vec = n.unsqueeze(-1)
    proj = I - torch.matmul(n_vec, n_vec.transpose(-1, -2))

    nx_t = torch.matmul(proj, nx.unsqueeze(-1)).squeeze(-1)
    ny_t = torch.matmul(proj, ny.unsqueeze(-1)).squeeze(-1)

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
    loss = charbonnier(diff, eps=eps).sum(dim=(-1, -2))

    if valid_mask is not None:
        vm = _erode_mask(valid_mask, k=erode_k)
        vm = vm[:, 1:-1, 1:-1, :]
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)


def integrability_loss(pred_normals, valid_mask=None, eps=1e-3, erode_k=1):
    n = _normalize_normals(pred_normals).reshape(pred_normals.shape[0], pred_normals.shape[1], pred_normals.shape[2], -1, 3)

    n_x = n[..., 0]
    n_y = n[..., 1]

    dx_ny = 0.5 * (n_y[:, 1:-1, 2:, :] - n_y[:, 1:-1, :-2, :])
    dy_nx = 0.5 * (n_x[:, 2:, 1:-1, :] - n_x[:, :-2, 1:-1, :])

    resid = dx_ny - dy_nx
    loss = charbonnier(resid, eps=eps)

    if valid_mask is not None:
        vm = _erode_mask(valid_mask, k=erode_k)
        vm = vm[:, 1:-1, 1:-1, :]
        return torch.sum(loss * vm) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)


def combined_mirror_geometry_loss(
    pred_normals,
    gt_normals,
    valid_mask=None,
    w_normal=1.0,
    w_weingarten=0.0,
    w_integrability=0.0,
    weingarten_eps=1e-3,
    integrability_eps=1e-3,
    mask_erode_k=1,
):
    if valid_mask is not None:
        vm3 = valid_mask.unsqueeze(-1)
        pred_normals = pred_normals.reshape(pred_normals.shape[0], pred_normals.shape[1], pred_normals.shape[2], -1, 3)
        gt_normals = gt_normals.reshape(gt_normals.shape[0], gt_normals.shape[1], gt_normals.shape[2], -1, 3)

        pred_normals = (pred_normals * vm3).reshape(pred_normals.shape[0], pred_normals.shape[1], pred_normals.shape[2], -1)
        gt_normals = (gt_normals * vm3).reshape(gt_normals.shape[0], gt_normals.shape[1], gt_normals.shape[2], -1)

    ln = normal_cosine_loss(pred_normals, gt_normals, valid_mask=valid_mask)
    lw = weingarten_loss(pred_normals, gt_normals, valid_mask=valid_mask, eps=weingarten_eps, erode_k=mask_erode_k)
    li = integrability_loss(pred_normals, valid_mask=valid_mask, eps=integrability_eps, erode_k=mask_erode_k)

    total = w_normal * ln + w_weingarten * lw + w_integrability * li
    return total, {"normal": ln, "weingarten": lw, "integrability": li}