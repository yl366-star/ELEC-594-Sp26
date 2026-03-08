import torch
import torch.nn.functional as F

def _normalize_normals(n):
    return F.normalize(n, p=2, dim=-1, eps=1e-6)

def _erode_mask(mask, k=1):
    if mask is None:
        return None
    m = mask
    if m.dim() == 3:
        m = m.unsqueeze(1)
    m = m.float()
    for _ in range(max(0, int(k))):
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        m = 1.0 - m
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        m = 1.0 - m
    m = (m > 0.5).float()
    m = m.squeeze(1)
    return m

def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)

def normal_cosine_loss(pred_normals, gt_normals, valid_mask=None, border=1):
    pred_normals = _normalize_normals(pred_normals)
    gt_normals = _normalize_normals(gt_normals)
    if border > 0:
        pred_normals = pred_normals[:, border:-border, border:-border, :]
        gt_normals = gt_normals[:, border:-border, border:-border, :]
        if valid_mask is not None:
            valid_mask = valid_mask[:, border:-border, border:-border]

    cos = torch.sum(pred_normals * gt_normals, dim=-1).clamp(-1.0, 1.0)
    loss = 1.0 - cos

    if valid_mask is not None:
        loss = loss * valid_mask
        return torch.sum(loss) / (torch.sum(valid_mask) + 1e-6)
    return torch.mean(loss)

def _compute_weingarten(normals):
    nx = (normals[:, 1:-1, 2:, :] - normals[:, 1:-1, :-2, :]) * 0.5
    ny = (normals[:, 2:, 1:-1, :] - normals[:, :-2, 1:-1, :]) * 0.5
    n = normals[:, 1:-1, 1:-1, :]

    I = torch.eye(3, device=normals.device, dtype=normals.dtype).view(1, 1, 1, 3, 3)
    n_vec = n.unsqueeze(-1)
    proj = I - torch.matmul(n_vec, n_vec.transpose(-1, -2))

    nx_t = torch.matmul(proj, nx.unsqueeze(-1)).squeeze(-1)
    ny_t = torch.matmul(proj, ny.unsqueeze(-1)).squeeze(-1)

    W11 = -torch.sum(nx_t * nx, dim=-1)
    W12 = -torch.sum(nx_t * ny, dim=-1)
    W21 = -torch.sum(ny_t * nx, dim=-1)
    W22 = -torch.sum(ny_t * ny, dim=-1)

    W = torch.stack([torch.stack([W11, W12], dim=-1),
                     torch.stack([W21, W22], dim=-1)], dim=-2)
    return W

def weingarten_loss(pred_normals, gt_normals, valid_mask=None, eps=1e-3, erode_k=1):
    pred_normals = _normalize_normals(pred_normals)
    gt_normals = _normalize_normals(gt_normals)

    Wp = _compute_weingarten(pred_normals)
    Wg = _compute_weingarten(gt_normals)

    diff = Wp - Wg
    loss = charbonnier(diff, eps=eps).sum(dim=(-1, -2))

    if valid_mask is not None:
        vm = valid_mask
        # print(loss.shape, vm.shape)
        vm = _erode_mask(vm, k=erode_k)
        # print(loss.shape, vm.shape)
        vm = vm[:, 1:-1, 1:-1]
        loss = loss * vm
        return torch.sum(loss) / (torch.sum(vm) + 1e-6)
    return torch.mean(loss)

def integrability_loss(pred_normals, valid_mask=None, eps=1e-3, erode_k=1):
    n = _normalize_normals(pred_normals)

    n_x = n[..., 0]
    n_y = n[..., 1]

    dx_ny = (n_y[:, 1:-1, 2:] - n_y[:, 1:-1, :-2]) * 0.5
    dy_nx = (n_x[:, 2:, 1:-1] - n_x[:, :-2, 1:-1]) * 0.5

    resid = dx_ny - dy_nx
    loss = charbonnier(resid, eps=eps)

    if valid_mask is not None:
        vm = valid_mask
        vm = _erode_mask(vm, k=erode_k)
        # print(loss.shape, vm.shape)
        vm = vm[:, 1:-1, 1:-1]
        loss = loss * vm
        return torch.sum(loss) / (torch.sum(vm) + 1e-6)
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
    mask_erode_k=1
):
    ln = normal_cosine_loss(pred_normals, gt_normals, valid_mask=valid_mask, border=1)
    lw = weingarten_loss(pred_normals, gt_normals, valid_mask=valid_mask, eps=weingarten_eps, erode_k=mask_erode_k)
    li = integrability_loss(pred_normals, valid_mask=valid_mask, eps=integrability_eps, erode_k=mask_erode_k)

    total = w_normal * ln + w_weingarten * lw + w_integrability * li
    return total, {"normal": ln, "weingarten": lw, "integrability": li}