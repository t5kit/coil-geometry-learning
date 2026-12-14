"""Far-field model and the far-field limit of the exact model (Step 1)."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from coil_geometry_learning.exact import MU0, coil_G, wrench
from coil_geometry_learning.farfield import (
    dipole_field,
    dipole_wrench,
    farfield_G,
    farfield_wrench,
)

A_COIL = 0.3
F64 = torch.float64


def test_force_is_gradient_of_energy():
    """f = ∇(μ_j · B_k): compare with a central finite difference."""
    g = torch.Generator().manual_seed(0)
    mu_k, mu_j, r = (torch.randn(3, generator=g, dtype=F64) for _ in range(3))
    r = r + torch.tensor([2.0, 0, 0], dtype=F64)

    def energy(x):
        return (mu_j * dipole_field(mu_k, x)).sum()

    h = 1e-6
    grad = torch.stack(
        [(energy(r + h * e) - energy(r - h * e)) / (2 * h) for e in torch.eye(3, dtype=F64)]
    )
    assert torch.allclose(dipole_wrench(mu_k, mu_j, r)[:3], grad, rtol=1e-6)


def test_coaxial_dipoles_attract():
    mu = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    f = dipole_wrench(mu, mu, torch.tensor([0.0, 0.0, 2.0], dtype=F64))
    assert f[2].item() == pytest.approx(-6 / 2.0**4)


def test_farfield_G_matches_wrench():
    rng = np.random.default_rng(1)
    r = torch.tensor(rng.normal(size=3) * 2, dtype=F64)
    C = torch.tensor(Rotation.random(random_state=1).as_matrix(), dtype=F64)
    mu_k = torch.tensor(rng.normal(size=3), dtype=F64)
    mu_j = torch.tensor(rng.normal(size=3), dtype=F64)
    kron = (mu_k[:, None] * mu_j[None, :]).reshape(9)
    via_G = MU0 / (4 * math.pi) * farfield_G(r, C)[0] @ kron
    assert torch.allclose(via_G, farfield_wrench(r, C, mu_k, mu_j)[0], rtol=1e-12)


def test_exact_tends_to_farfield():
    """Relative difference shrinks like (a/d)^2 as the distance d grows."""
    rng = np.random.default_rng(2)
    u = rng.normal(size=(8, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    C = torch.tensor(Rotation.random(8, random_state=2).as_matrix(), dtype=F64)
    errs = []
    dists = [3.0, 6.0, 12.0, 24.0]
    for d in dists:
        r = torch.tensor(u * d, dtype=F64)
        A = math.pi * A_COIL**2
        Ge = coil_G(r, C, A_COIL, n=64) * A**2  # compare without A^{-2} normalization
        Gf = farfield_G(r, C) * A**2
        errs.append(((Ge - Gf).norm(dim=(1, 2)) / Gf.norm(dim=(1, 2))).max().item())
    for e0, e1 in zip(errs, errs[1:], strict=False):
        assert 3.5 < e0 / e1 < 4.5  # halving a/d divides the error by ~4
    assert errs[-1] < 1e-3


def test_exact_wrench_far_away_matches_dipoles():
    r = torch.tensor([[4.0, 3.0, -5.0]], dtype=F64)
    C = torch.tensor(Rotation.random(random_state=3).as_matrix(), dtype=F64)
    A = math.pi * A_COIL**2
    mu_k = 40 * A * torch.tensor([1.0, -0.5, 0.2], dtype=F64)
    mu_j = 40 * A * torch.tensor([0.3, 0.8, -1.0], dtype=F64)
    u_exact = wrench(coil_G(r, C, A_COIL, n=64), mu_k, mu_j)[0]
    u_ff = farfield_wrench(r, C, mu_k, mu_j)[0]
    assert ((u_exact - u_ff).norm() / u_ff.norm()).item() < 1e-2
