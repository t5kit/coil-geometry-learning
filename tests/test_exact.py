"""Independent checks of the exact model (Step 1)."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from scipy.special import ellipe, ellipk

from coil_geometry_learning.exact import (
    AXES,
    MU0,
    axis_rotation,
    coil_G,
    g_loops,
    g_pair,
    loop_field_integral,
    loop_points,
    wrench,
)

A_COIL = 0.3
F64 = torch.float64


def random_pose(seed, batch=None, dist=(0.65, 1.2)):
    rng = np.random.default_rng(seed)
    size = 1 if batch is None else batch
    u = rng.normal(size=(size, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = u * rng.uniform(*dist, size=(size, 1))
    C = Rotation.random(size, random_state=seed).as_matrix()
    r, C = torch.tensor(r, dtype=F64), torch.tensor(C, dtype=F64)
    return (r[0], C[0]) if batch is None else (r, C)


@pytest.mark.parametrize("axis", AXES)
def test_loop_orientation(axis):
    """Each loop has radius a, and its normal (current by right-hand rule) is +axis."""
    R, dR = loop_points(axis, A_COIL, 64)
    assert torch.allclose(R.norm(dim=-1), torch.full((64,), A_COIL, dtype=F64))
    normal = torch.linalg.cross(R, dR).mean(0) / A_COIL**2
    assert torch.allclose(normal, torch.eye(3, dtype=F64)[AXES.index(axis)], atol=1e-12)
    assert torch.allclose(torch.det(axis_rotation(axis)), torch.tensor(1.0, dtype=F64))


@pytest.mark.parametrize("z", [0.61, 0.7, 1.5])
def test_coaxial_loops_match_elliptic_formula(z):
    """Two coaxial loops, same current direction: attraction (Maxwell's formula)."""
    g = g_pair(
        torch.tensor([0.0, 0.0, z], dtype=F64), torch.eye(3, dtype=F64), A_COIL, "z", "z", n=512
    )[0]
    D = (2 * A_COIL) ** 2 + z**2
    m = 4 * A_COIL**2 / D
    # |F| / (μ0 I_j I_k / 4π)
    F = 4 * math.pi * z / math.sqrt(D) * ((2 * A_COIL**2 + z**2) / (z**2) * ellipe(m) - ellipk(m))
    assert g[2] < 0  # force on j points back toward k
    assert g[2].item() == pytest.approx(-F, rel=1e-9)
    assert torch.allclose(g[[0, 1, 3, 4, 5]], torch.zeros(5, dtype=F64), atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_newtons_third_law(seed):
    """f_{j<-k} = -f_{k<-j} and τ_j + τ_k + r × f_j = 0 (all in the frame of k)."""
    r, C = random_pose(seed)
    g_jk = g_loops(r, C, A_COIL, n=256)[0]  # (v, w, 6), frame k
    g_kj = g_loops(-C.T @ r, C.T, A_COIL, n=256)[0]  # (w, v, 6), frame j
    for v in range(3):
        for w in range(3):
            f_j, t_j = g_jk[v, w, :3], g_jk[v, w, 3:]
            f_k, t_k = C @ g_kj[w, v, :3], C @ g_kj[w, v, 3:]
            scale = g_jk[v, w].abs().max()
            assert torch.allclose(f_j, -f_k, atol=1e-10 * scale)
            assert torch.allclose(
                t_j + t_k + torch.linalg.cross(r, f_j),
                torch.zeros(3, dtype=F64),
                atol=1e-10 * scale,
            )


def test_matches_magpylib():
    """Force and torque from magpylib's Circle (analytic field, meshed target)."""
    magpy = pytest.importorskip("magpylib")
    r, C = random_pose(3)
    r_np, C_np = r.numpy(), C.numpy()
    g = g_loops(r, C, A_COIL, n=256)[0]
    for vi, v in enumerate(AXES):
        for wi, w in enumerate(AXES):
            src = magpy.current.Circle(
                current=1.0,
                diameter=2 * A_COIL,
                orientation=Rotation.from_matrix(axis_rotation(w).numpy()),
            )
            tgt = magpy.current.Circle(
                current=1.0,
                diameter=2 * A_COIL,
                position=r_np,
                orientation=Rotation.from_matrix(C_np @ axis_rotation(v).numpy()),
            )
            F, T = magpy.getFT(src, tgt, meshing=2000)  # torque about the target center
            ours = MU0 / (4 * math.pi) * g[vi, wi].numpy()
            err = np.abs(np.r_[F, T] - ours).max() / np.abs(ours).max()
            assert err < 1e-5, (v, w, err)


def test_double_integral_converges():
    r, C = random_pose(4, dist=(0.62, 0.62))
    ref = g_loops(r, C, A_COIL, n=1024, method="double")
    prev = None
    for n in (64, 128, 256):
        g = g_loops(r, C, A_COIL, n=n, method="double")
        err = ((g - ref).abs().max() / ref.abs().max()).item()
        if prev is not None:
            assert err < prev
        prev = err
    assert prev < 1e-8


def test_batch_and_chunk_agree():
    r, C = random_pose(5, batch=7)
    full = g_loops(r, C, A_COIL, n=64)
    chunked = g_loops(r, C, A_COIL, n=64, chunk=3)
    single = torch.stack([g_loops(r[i], C[i], A_COIL, n=64)[0] for i in range(7)])
    assert torch.allclose(full, chunked, rtol=1e-13, atol=0)
    assert torch.allclose(full, single, rtol=1e-12, atol=1e-15)


def test_G_layout_and_wrench():
    """u = μ0/4π G (μ_k ⊗ μ_j) equals the sum over loop pairs of currents × g."""
    r, C = random_pose(6)
    Nt, A = 50.0, math.pi * A_COIL**2
    c_k = torch.tensor([0.3, -1.2, 0.7], dtype=F64)
    c_j = torch.tensor([-0.5, 0.4, 1.1], dtype=F64)
    G = coil_G(r, C, A_COIL, n=128)
    u = wrench(G, Nt * A * c_k, Nt * A * c_j)[0]
    g = g_loops(r, C, A_COIL, n=128)[0]
    direct = MU0 / (4 * math.pi) * Nt**2 * torch.einsum("v,w,vwi->i", c_j, c_k, g)
    assert torch.allclose(u, direct, rtol=1e-12)


def test_offset_moves_torque_reference():
    """With r_off, the torque equals the torque about the shifted point (eq. 4)."""
    r, C = random_pose(7)
    r_off = torch.tensor([[0.0, 0.05, 0.0], [0.02, 0.0, -0.01], [0.0, 0.0, 0.0]], dtype=F64)
    G0 = coil_G(r, C, A_COIL, n=64)[0]
    G1 = coil_G(r, C, A_COIL, n=64, r_off=r_off)[0]
    for v in range(3):
        for w in range(3):
            col = 3 * w + v
            assert torch.allclose(G1[:3, col], G0[:3, col])
            expect = G0[3:, col] + torch.linalg.cross(C @ r_off[v], G0[:3, col])
            assert torch.allclose(G1[3:, col], expect)


def test_loop_field_matches_magpylib():
    """Closed-form inner integral = -4π H / I, including points next to the wire."""
    magpy = pytest.importorskip("magpylib")
    rng = np.random.default_rng(0)
    eps = np.logspace(-7, -1, 40)
    pts = np.concatenate(
        [
            rng.normal(size=(500, 3)) * 0.5,
            np.c_[A_COIL + eps, np.zeros_like(eps), 0.3 * eps],  # approaching the wire
            np.c_[np.zeros(5), np.zeros(5), np.linspace(-1, 1, 5)],  # on the axis
        ]
    )
    H = magpy.getH(magpy.current.Circle(current=1.0, diameter=2 * A_COIL), pts)
    ours = -loop_field_integral(torch.tensor(pts), A_COIL).numpy() / (4 * math.pi)
    err = np.abs(ours - H).max(axis=1) / np.abs(H).max(axis=1)
    assert err.max() < 1e-12


def test_semi_matches_double_integral():
    """Both methods agree at moderate distance, where the double integral is accurate."""
    r, C = random_pose(9, batch=8, dist=(0.8, 1.5))
    semi = g_loops(r, C, A_COIL, n=128)
    double = g_loops(r, C, A_COIL, n=256, method="double")
    assert ((semi - double).abs().max() / double.abs().max()).item() < 1e-12


@pytest.mark.parametrize("ratio", [1.0005, 1.005, 1.046])
def test_semi_accurate_near_contact(ratio):
    """Graded nodes at n=128 vs equally spaced nodes at very large n (the reference)."""
    r, C = random_pose(10, batch=6, dist=(2 * A_COIL * ratio, 2 * A_COIL * ratio))
    coplanar = torch.tensor([[2 * A_COIL * ratio, 0.0, 0.0]], dtype=F64)
    r, C = torch.cat([r, coplanar]), torch.cat([C, torch.eye(3, dtype=F64)[None]])
    ref = g_loops(r, C, A_COIL, n=2**16, graded=False, chunk=1)
    g = g_loops(r, C, A_COIL, n=128)
    err = (g - ref).abs().amax(-1) / ref.abs().amax(-1)
    assert err.max().item() < 1e-6


def test_newtons_third_law_near_contact():
    r, C = random_pose(11, dist=(0.6006, 0.6006))
    g_jk = g_loops(r, C, A_COIL, n=256)[0]
    g_kj = g_loops(-C.T @ r, C.T, A_COIL, n=256)[0]
    f_j, f_k = g_jk[..., :3], torch.einsum("pq,wvq->vwp", C, g_kj[..., :3])
    assert torch.allclose(f_j, -f_k, atol=1e-10 * g_jk.abs().max())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_float32_near_contact():
    r, C = random_pose(8, batch=16, dist=(0.6003, 0.645))
    ref = g_loops(r, C, A_COIL, n=256)
    out = g_loops(r.float().to("mps"), C.float().to("mps"), A_COIL, n=128).cpu().double()
    err = (out - ref).abs().amax(-1) / ref.abs().amax(-1)
    assert err.max().item() < 1e-3
