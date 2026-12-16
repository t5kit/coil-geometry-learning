import math

import torch

from coil_geometry_learning.allocation import (
    allocate,
    averaged_wrench,
    reaction,
    target_amplitudes,
)
from coil_geometry_learning.docking import (
    DockingConfig,
    random_initial_states,
    rot_exp,
    rot_log,
    simulate,
)
from coil_geometry_learning.exact import coil_G, wrench


def _pose(seed, d=0.4):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(3, 3, generator=g, dtype=torch.float64)
    r = r / r.norm(dim=1, keepdim=True) * d
    C = rot_exp(torch.randn(3, 3, generator=g, dtype=torch.float64))
    return r, C, g


def test_target_amplitudes():
    s, c = target_amplitudes(torch.tensor([1.0, 0.5]), 3.0)
    assert torch.allclose(s[0], torch.tensor([0.3, 0.9, 2.1], dtype=torch.float64))
    assert torch.allclose(s + c, torch.tensor([[3.0] * 3, [1.5] * 3], dtype=torch.float64))


def test_averaged_wrench_is_time_average():
    r, C, g = _pose(0)
    G = coil_G(r, C, 0.15)
    sk, ck, sj, cj = (torch.randn(3, 3, generator=g, dtype=torch.float64) for _ in range(4))
    ts = torch.arange(64, dtype=torch.float64) * 2 * math.pi / 64
    inst = torch.stack(
        [wrench(G, sk * math.sin(t) + ck * math.cos(t), sj * math.sin(t) + cj * math.cos(t))
         for t in ts]
    )  # fmt: skip
    assert torch.allclose(inst.mean(0), averaged_wrench(G, sk, ck, sj, cj), rtol=1e-10)


def test_allocation_gives_commanded_wrench():
    r, C, g = _pose(1)
    G = coil_G(r, C, 0.15)
    s1, c1 = target_amplitudes(torch.ones(3))
    u = torch.randn(3, 6, generator=g, dtype=torch.float64) * 1e-4
    s2, c2 = allocate(G, s1 * 10, c1 * 10, u)
    assert torch.allclose(averaged_wrench(G, s1 * 10, c1 * 10, s2, c2), u, rtol=1e-8, atol=1e-16)


def test_reaction_matches_exact_model_from_the_other_side():
    r, C, g = _pose(2, d=0.35)
    mu_k, mu_j = (torch.randn(3, 3, generator=g, dtype=torch.float64) for _ in range(2))
    u_j = wrench(coil_G(r, C, 0.15), mu_k, mu_j)  # on j, frame k
    Ct = C.transpose(1, 2)  # C^{j/k}
    r_kj = -torch.einsum("bpq,bq->bp", Ct, r)  # r_{k<-j} in frame j
    u_k_j = wrench(coil_G(r_kj, Ct, 0.15), mu_j, mu_k)  # on k, frame j
    u_k = torch.cat([torch.einsum("bpq,bq->bp", C, u_k_j[:, :3]),
                     torch.einsum("bpq,bq->bp", C, u_k_j[:, 3:])], -1)  # fmt: skip
    assert torch.allclose(u_k, reaction(u_j, r), rtol=1e-6, atol=1e-6 * u_j.abs().max())


def test_rotation_log_exp():
    v = torch.randn(10, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    v = (
        v
        / v.norm(dim=1, keepdim=True)
        * torch.linspace(0.01, 3.0, 10, dtype=torch.float64)[:, None]
    )
    R = rot_exp(v)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(rot_log(R), v, atol=1e-9)


def test_short_docking_run_with_exact_controller():
    cfg = DockingConfig(t_end=5.0, c_max=1e9)  # no scaling: the wrench must match exactly
    init = random_initial_states(2, cfg, torch.Generator().manual_seed(4))

    def exact(r, C):
        return coil_G(r, C, cfg.a)

    res = simulate(init, cfg, exact, exact)
    assert res.wrench_err.max() < 1e-8
    assert (res.dist > 2 * cfg.a).all() and torch.isfinite(res.pos_err).all()
    assert (res.pos_err[-1] < res.pos_err[0]).all()
