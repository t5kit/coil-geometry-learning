"""Input reduction (eqs. 8–12) and radius scaling (eq. 13) (Step 3)."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from coil_geometry_learning.exact import AXES, coil_G, g_loops
from coil_geometry_learning.reduce import (
    assemble_G,
    from_reduced,
    reduce_inputs,
    reduced_exact,
    to_reduced,
)

A_NN = 0.3
F64 = torch.float64


def random_poses(seed, batch, dist=(0.62, 1.5)):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(batch, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = u * rng.uniform(*dist, size=(batch, 1))
    C = Rotation.random(batch, random_state=seed).as_matrix()
    return torch.tensor(r, dtype=F64), torch.tensor(C, dtype=F64)


def special_poses():
    """On the plane of a loop (sgn(0) = 1), on an axis (θ = atan2(0, 0)), and C = I."""
    r = torch.tensor([[0.7, 0.2, 0.0], [0.0, 0.0, -0.8], [0.0, 0.9, 0.0], [0.65, 0.0, 0.0]])
    C = torch.tensor(Rotation.random(4, random_state=5).as_matrix())
    C[3] = torch.eye(3)
    return r.to(F64), C


@pytest.mark.parametrize("poses", ["random", "special"])
def test_reduced_label_matches_direct(poses):
    """Reduce → exact model of the pair (jz <- kz) → transform back = g for all 9 pairs."""
    r, C = random_poses(0, 24) if poses == "random" else special_poses()
    direct = g_loops(r, C, A_NN, n=128)  # (B, v, w, 6)
    x, C_DA, sign = reduce_inputs(r, C)
    g_d = reduced_exact(x.reshape(-1, 4), A_NN).reshape(*x.shape[:3], 6)
    back = from_reduced(g_d, C_DA[:, None], sign[:, None])
    scale = direct.abs().amax(-1, keepdim=True)
    assert ((back - direct).abs() / scale).max().item() < 1e-12
    # and the forward label transform (eq. 12) gives the same g^d
    fwd = to_reduced(direct, C_DA[:, None], sign[:, None])
    assert ((fwd - g_d).abs() / scale).max().item() < 1e-12


def test_sign_is_needed():
    """Without the sign in the back-transform, poses below the plane of kw go wrong."""
    r = torch.tensor([[0.3, 0.2, -0.6]], dtype=F64)
    C = torch.tensor(Rotation.random(random_state=1).as_matrix())[None]
    x, C_DA, sign = reduce_inputs(r, C, "z", "z")
    assert sign.item() == -1.0
    g_d = reduced_exact(x.reshape(-1, 4), A_NN)
    direct = g_loops(r, C, A_NN, "z", "z")[0, 0, 0]
    with_sign = from_reduced(g_d, C_DA[:, 0], sign[:, 0])[0]
    no_sign = from_reduced(g_d, C_DA[:, 0], torch.ones_like(sign[:, 0]))[0]
    assert torch.allclose(with_sign, direct, rtol=1e-12, atol=1e-14)
    assert not torch.allclose(no_sign[:3], direct[:3], rtol=1e-3)


def test_input_ranges():
    r, C = random_poses(2, 500)
    x, C_DA, _ = reduce_inputs(
        torch.cat([r, special_poses()[0]]), torch.cat([C, special_poses()[1]])
    )
    assert (x[..., 0] >= 0).all() and (x[..., 1] >= 0).all()
    assert (x[..., 2] > -math.pi - 1e-12).all() and (x[..., 2] <= math.pi).all()
    assert (x[..., 3] >= 0).all() and (x[..., 3] <= math.pi).all()
    # ||r̂|| = ||r||, and C^{D/A} is a rotation
    r_all = torch.cat([r, special_poses()[0]])
    assert torch.allclose(x[:, 0, 0, :2].norm(dim=-1), r_all.norm(dim=-1))
    eye = torch.eye(3, dtype=F64).expand_as(C_DA)
    assert torch.allclose(C_DA @ C_DA.transpose(-1, -2), eye, atol=1e-14)
    assert torch.allclose(torch.linalg.det(C_DA), torch.ones(C_DA.shape[:2], dtype=F64))


@pytest.mark.parametrize("v", AXES)
def test_g_depends_only_on_loop_normal(v):
    """Rotating coil j about its own v axis leaves g_{jv <- kw} unchanged."""
    r, C = random_poses(3, 8)
    vi = "xyz".index(v)
    spin = torch.tensor(Rotation.from_rotvec(np.eye(3)[vi] * 1.234).as_matrix(), dtype=F64)
    g0 = g_loops(r, C, A_NN, j_axes=v)
    g1 = g_loops(r, C @ spin, A_NN, j_axes=v)
    assert torch.allclose(g0, g1, rtol=1e-11, atol=1e-13 * g0.abs().max())


@pytest.mark.parametrize("gamma", [0.5, 0.25, 2.0])
def test_radius_scaling(gamma):
    """Eq. (13): g(r, n; γ a_NN) = diag(I, γ I) g(r/γ, n; a_NN)."""
    r, C = random_poses(4, 8)
    a_inf = gamma * A_NN
    direct = g_loops(r * gamma, C, a_inf)
    scaled = g_loops(r, C, A_NN)
    scaled = torch.cat([scaled[..., :3], gamma * scaled[..., 3:]], -1)
    assert torch.allclose(direct, scaled, rtol=1e-11, atol=1e-13 * direct.abs().max())


@pytest.mark.parametrize("gamma", [1.0, 0.5])
def test_assemble_G_matches_coil_G(gamma):
    """Algorithm 1 (online) with the exact reduced model as 'the network' = coil_G."""
    r, C = random_poses(6, 10)
    a_inf = gamma * A_NN
    r = r * gamma
    r_off = torch.tensor([[0.0, 0.05, 0.0], [0.02, 0.0, -0.01], [0.0, 0.0, 0.03]], dtype=F64)
    G_red = assemble_G(lambda x: reduced_exact(x, A_NN), r, C, a_inf, a_nn=A_NN, r_off=r_off)
    G_dir = coil_G(r, C, a_inf, r_off=r_off)
    assert torch.allclose(G_red, G_dir, rtol=1e-10, atol=1e-12 * G_dir.abs().max())
