import math

import numpy as np
import pytest
import torch

from coil_geometry_learning.bound import (
    GELU_LIP,
    block_norms,
    jacobian_exact,
    jacobian_mlp,
    max_block_lipschitz,
    nearest_training,
    paper_covering,
    paper_L_mlp,
    paper_Lg,
    project_to_region,
    r_min,
    region_radii,
    sample_with_boundary,
    scale_bound,
)
from coil_geometry_learning.dataset import A_NN, REGIONS
from coil_geometry_learning.model import CoilMLP


def test_paper_covering_reproduces_table_I():
    table = {"S_A": (0.66e-3, 14.10e-3), "S_B": (3.24e-3, 21.08e-3), "S_C": (16.38e-3, 35.45e-3)}
    for region, (rho_r, rho_phi) in table.items():
        got = paper_covering(region, int(REGIONS[region][2]))
        assert got[0] == pytest.approx(rho_r, rel=0.02)
        assert got[1] == pytest.approx(rho_phi, rel=0.01)


def test_paper_Lg_pattern():
    rmin = r_min("S_A")
    assert rmin == pytest.approx(2 * A_NN * 0.0005)
    L = paper_Lg(A_NN, rmin)
    L0 = 2 * (2 * math.pi * A_NN) ** 2 / rmin**3
    assert L[0, 0] == pytest.approx(L0)
    assert L[1, 1] == pytest.approx(L0 * A_NN * (A_NN + rmin))


def test_paper_L_mlp_matches_manual_product():
    torch.manual_seed(0)
    m = CoilMLP()
    m.set_normalization(torch.randn(100, 4) * 3, torch.randn(100, 6) * 2)
    W1, W2, W3 = (lin.weight.detach().double() for lin in m.linear_layers())
    xs, ys = m.x_std.double(), m.y_std.double()
    L = paper_L_mlp(m)
    s = torch.linalg.matrix_norm
    manual = GELU_LIP**2 * s(W2, 2) * s(ys[3:, None] * W3[3:], 2) * s(W1[:, :2] / xs[:2], 2)
    assert L[1, 0] == pytest.approx(manual.item())
    full = GELU_LIP**2 * s(W1 / xs, 2) * s(W2, 2) * s(ys[:, None] * W3, 2)
    assert L.max() <= full.item() * (1 + 1e-12)


def test_block_norms():
    J = torch.zeros(1, 6, 4, dtype=torch.float64)
    J[0, 0, 0], J[0, 4, 3], J[0, 1, 2], J[0, 2, 2] = 3.0, -2.0, 1.0, 1.0
    nb = block_norms(J)[0]
    assert torch.allclose(nb, torch.tensor([[3.0, math.sqrt(2)], [0.0, 2.0]], dtype=torch.float64))


def test_jacobian_mlp_matches_finite_differences():
    torch.manual_seed(1)
    m = CoilMLP()
    m.set_normalization(torch.rand(100, 4), torch.randn(100, 6))
    x = torch.rand(5, 4, dtype=torch.float64)
    J = jacobian_mlp(m, x)
    md = CoilMLP()
    md.load_state_dict(m.state_dict())
    md = md.double()
    h = 1e-6
    for i in range(4):
        e = torch.zeros(4, dtype=torch.float64)
        e[i] = h
        with torch.no_grad():
            fd = (md(x + e) - md(x - e)) / (2 * h)
        assert torch.allclose(J[:, :, i], fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("region", ["S_A", "S_B"])
def test_jacobian_exact_step_independent(region):
    gen = torch.Generator().manual_seed(2)
    x = sample_with_boundary(20, region, gen)
    J1, J2 = jacobian_exact(x, h=1e-6), jacobian_exact(x, h=3e-6)
    rel = (J1 - J2).norm(dim=(1, 2)) / J1.norm(dim=(1, 2))
    assert rel.max() < 1e-4


def test_sample_and_project_stay_in_region():
    gen = torch.Generator().manual_seed(3)
    lo, hi = region_radii("S_A")
    x = sample_with_boundary(1000, "S_A", gen)
    d = x[:, :2].norm(dim=-1)
    assert (d[:500] - lo).abs().max() < 1e-12 and d.max() <= hi
    y = project_to_region(x + torch.randn(1000, 4, dtype=torch.float64, generator=gen), "S_A")
    d = y[:, :2].norm(dim=-1)
    assert d.min() >= lo - 1e-12 and d.max() <= hi + 1e-12 and (y[:, :2] >= 0).all()
    assert (y[:, 2] >= -math.pi).all() and (y[:, 2] < math.pi).all()
    assert (y[:, 3] >= 0).all() and (y[:, 3] <= math.pi).all()


def test_max_block_lipschitz_of_linear_map():
    A = torch.randn(6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    gen = torch.Generator().manual_seed(5)
    best, _ = max_block_lipschitz(lambda x: A.expand(x.shape[0], 6, 4), "S_B", 50, gen,
                                  n_top=4, rounds=1)  # fmt: skip
    assert np.allclose(best, block_norms(A[None])[0].numpy())


def test_nearest_training_matches_brute_force():
    gen = torch.Generator().manual_seed(6)
    xt = torch.rand(500, 4, generator=gen, dtype=torch.float64)
    xp = torch.rand(50, 4, generator=gen, dtype=torch.float64)
    w = (5.0, 0.5)
    idx, dist = nearest_training(xt, xp, w)
    wv = torch.tensor([5.0, 5.0, 0.5, 0.5], dtype=torch.float64)
    brute = torch.cdist(xp * wv, xt * wv).argmin(1).numpy()
    assert (idx == brute).all()
    assert np.allclose(dist[:, 0], (xp - xt[idx])[:, :2].norm(dim=1).numpy())


def test_scale_bound():
    assert np.allclose(scale_bound(np.array([1.0, 2.0]), 0.5), [1.0, 1.0])
