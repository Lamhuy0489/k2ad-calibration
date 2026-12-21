"""Kiểm tra tính chất của bản cài PolarReg (chạy trên CPU): python3 -m pytest -q test_polarreg.py"""
import numpy as np
import torch
from scipy import stats

from polarreg import (cd_quantiles, chi_quantiles, lejepa_polarreg_loss, polarreg_loss,
                      polarreg_targets)


def test_quantiles():
    q = chi_quantiles(1000, 64)
    assert abs(float(q.mean()) - stats.chi.mean(64)) < 0.02
    c = cd_quantiles(5000, 64)
    assert abs(float(c.mean())) < 1e-3 and abs(float((c ** 2).mean()) - 1 / 64) < 1e-3


def test_target_magnitudes_match_quantiles_with_eta1():
    torch.manual_seed(0)
    u = torch.randn(32, 2, 16) * 3
    t = polarreg_targets(u, eta_rho=1.0, eta_u=0.0)
    got = torch.sort(t.norm(dim=-1).reshape(-1)).values
    assert torch.allclose(got, chi_quantiles(64, 16), atol=1e-4)


def test_direction_step_keeps_mean_magnitude_and_offsets():
    torch.manual_seed(1)
    u = torch.randn(16, 4, 8)
    t = polarreg_targets(u, eta_rho=0.0, eta_u=2.0)  # chỉ đổi hướng, giữ độ lớn từng view
    assert torch.allclose(t.norm(dim=-1), u.norm(dim=-1), atol=1e-5)


def test_angular_step_reduces_angular_w2():
    torch.manual_seed(2)
    b, d = 64, 16
    base = torch.randn(1, d)
    u = (torch.randn(b, 1, d) + 2 * base[:, None]).repeat(1, 2, 1)  # hướng tập trung, không đều

    def w2(x):
        mh = torch.nn.functional.normalize(x.mean(1), dim=-1)
        iu = torch.triu_indices(b, b, 1)
        s = torch.sort((mh @ mh.T)[iu[0], iu[1]]).values
        return float(((s - cd_quantiles(s.numel(), d)) ** 2).sum())

    t = polarreg_targets(u, eta_rho=0.0, eta_u=1.0)
    assert w2(t) < w2(u)


def test_gaussian_is_near_fixed_point_and_gradients_flow():
    torch.manual_seed(3)
    u = torch.randn(256, 2, 32, requires_grad=True)
    loss = polarreg_loss(u)
    loss.backward()
    assert float(loss) < 0.05 and u.grad is not None and torch.isfinite(u.grad).all()
    collapsed = torch.randn(256, 2, 32) * 0.1
    assert float(polarreg_loss(collapsed)) > 10 * float(loss)


def test_training_toy_reaches_chi_distribution():
    torch.manual_seed(4)
    d = 16
    W = torch.nn.Linear(8, d)
    opt = torch.optim.Adam(W.parameters(), 1e-2)
    for _ in range(400):
        x = torch.randn(128, 8)
        views = torch.stack([W(x + 0.1 * torch.randn_like(x)) for _ in range(2)], 1)
        loss, _ = lejepa_polarreg_loss(views)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        rho = W(torch.randn(4000, 8)).norm(dim=-1).numpy()
    ks = stats.kstest(rho, stats.chi(d).cdf).statistic
    assert ks < 0.15, ks
