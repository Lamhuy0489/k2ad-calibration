"""PolarReg (Das & Chaudhari, arXiv:2611.31216), cài lại từ mô tả trong bài báo.
Chưa có mã gốc công khai, nên bản này là cài đặt độc lập theo:
  Eq. (1)  alignment  = 1/(b v d) * sum ||u_i^v - m_i||^2
  Eq. (8)  rho*_i^v   = rho_i^v + eta_rho (q_i^v - rho_i^v),  q = phân vị chi_d theo hạng
  Eq. (9)  u*_i^v     = rho*_i^v (u_i^v + d_i) / ||u_i^v + d_i||,  d_i = ||m_i|| m̂*_i - m_i
           m̂*_i ∝ m̂_i + eta_u * alpha * g_i  (Sec. B.5.1: một bước Riemann/Newton theo g)
  Eq. (10) Omega      = 1/(b v d) * sum ||u_i^v - stopgrad(u*_i^v)||^2
Mặc định eta_u = 2, eta_rho = 3 (như bài báo). Phân vị dùng điểm giữa (r - 1/2)/n (Eq. 3).
"""
import numpy as np
import torch
from scipy import stats

_QCACHE = {}


def chi_quantiles(n, d):
    key = ("chi", n, d)
    if key not in _QCACHE:
        _QCACHE[key] = torch.tensor(stats.chi.ppf((np.arange(1, n + 1) - 0.5) / n, d), dtype=torch.float32)
    return _QCACHE[key]


def cd_quantiles(n, d):
    """Phân vị của C_d: tích vô hướng của 2 hướng đều trên mặt cầu; (1+s)/2 ~ Beta((d-1)/2, (d-1)/2)."""
    key = ("cd", n, d)
    if key not in _QCACHE:
        b = (d - 1) / 2
        _QCACHE[key] = torch.tensor(2 * stats.beta.ppf((np.arange(1, n + 1) - 0.5) / n, b, b) - 1,
                                    dtype=torch.float32)
    return _QCACHE[key]


def _assign_by_rank(x, q):
    out = torch.empty_like(x)
    out[torch.argsort(x)] = q.to(x.device, x.dtype)
    return out


@torch.no_grad()
def polarreg_targets(u, eta_rho=3.0, eta_u=2.0, eps=1e-8):
    """u: (b, v, d) -> mục tiêu u* (b, v, d), không có gradient."""
    b, v, d = u.shape
    u = u.float()
    rho = u.norm(dim=-1).reshape(-1)
    q = _assign_by_rank(rho, chi_quantiles(b * v, d))
    rho_star = (rho + eta_rho * (q - rho)).clamp_min(eps).reshape(b, v, 1)

    m = u.mean(1)
    mn = m.norm(dim=-1, keepdim=True).clamp_min(eps)
    mh = m / mn
    if b > 1:
        iu = torch.triu_indices(b, b, 1, device=u.device)
        S = mh @ mh.T
        s = S[iu[0], iu[1]]
        qs = _assign_by_rank(s, cd_quantiles(s.numel(), d))
        D = torch.zeros(b, b, device=u.device)
        D[iu[0], iu[1]] = qs - s
        D = D + D.T
        r = D @ mh                                       # sum_j delta_ij m̂_j
        g = r - (r * mh).sum(-1, keepdim=True) * mh       # chiếu lên mặt phẳng tiếp xúc
        C = g @ mh.T
        c = (C + C.T)[iu[0], iu[1]]
        delta = D[iu[0], iu[1]]
        alpha = (c @ delta) / (c @ c).clamp_min(eps)
        mh_star = torch.nn.functional.normalize(mh + eta_u * alpha * g, dim=-1)
    else:
        mh_star = mh
    dvec = mn * mh_star - m
    w = u + dvec[:, None, :]
    return rho_star * w / w.norm(dim=-1, keepdim=True).clamp_min(eps)


def alignment_loss(u):
    b, v, d = u.shape
    return ((u - u.mean(1, keepdim=True)) ** 2).sum() / (b * v * d)


def polarreg_loss(u, eta_rho=3.0, eta_u=2.0):
    b, v, d = u.shape
    t = polarreg_targets(u, eta_rho, eta_u)
    return ((u - t) ** 2).sum() / (b * v * d)


def lejepa_polarreg_loss(u, **kw):
    """Mục tiêu đầy đủ: alignment (Eq. 1) + Omega_PolarReg (Eq. 10)."""
    a, r = alignment_loss(u), polarreg_loss(u, **kw)
    return a + r, dict(align=float(a), polarreg=float(r))


def magnitude_pvalue_chi(rho, d):
    """p-value đuôi dưới theo chi_d lý thuyết, như Sec. D.1 của bài báo (không cần dữ liệu calib)."""
    return stats.chi.cdf(np.asarray(rho, dtype=np.float64), d)
