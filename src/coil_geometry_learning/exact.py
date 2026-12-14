"""Exact coil-to-coil model: Biot–Savart double circular integral (Sec. II-B, III-A).

Notation follows the paper (arXiv:2507.03806):

- Coils j and k are identical circular three-axis air-core coils of radius ``a``. Each
  coil is three loops (axes v, w in {x, y, z}) centered at the coil center.
- Everything is expressed in the frame of coil k. ``C`` is C^{k/j}: it maps components
  in the frame of coil j to the frame of coil k. ``r`` is r_{j<-k}, the position of the
  center of coil j relative to the center of coil k, in the frame of coil k.
- Loop of axis v: R_v(θ) = a P_v [cos θ, sin θ, 0]^T, where P_v is the cyclic
  permutation that sends the z axis to axis v. The current flows in the direction of
  increasing θ, so the normal is +v (right-hand rule) and the dipole of a positive
  current points along +v. The paper writes only the z loop; the x and y loops are our
  choice.
- dl(θ) = dR/dθ dθ.
- Eq. (3), for the pair (jv <- kw):
    r_{jv<-kw}(θ_j, θ_k) = r_{j<-k} + C R_jv(θ_j) - R_kw(θ_k)
    g_inner(θ_j) = ∮ r × dl_kw / ||r||^3
    g_pos = ∮ g_inner(θ_j) × dl_jv(θ_j)
    g_rot = ∮ (C R_jv(θ_j)) × (g_inner(θ_j) × dl_jv(θ_j))
  g_pos is the force on loop j and g_rot the torque on loop j about the center of coil
  j, both per unit current product and without μ0/(4π). The paper writes the torque arm
  as R_jv without C; in the frame of coil k the arm has to be C R_jv.
- Eq. (4): g_off = [I 0; [r_off]× I] g (torque moved to the body center of j).
- Eq. (5): G_{j<-k} = A^{-2} [g for the 9 axis pairs] ∈ R^{6×9}, column 3w + v
  (k axis outer, j axis inner, 0-based), and u_{j<-k} = μ0/(4π) G (μ_k ⊗ μ_j) with
  μ = N_t A c (A = π a^2).

Physically: force on loop j = μ0/(4π) I_j I_k g_pos, torque = μ0/(4π) I_j I_k g_rot.

Quadrature: the trapezoidal rule with n equally spaced points on each loop. It converges
exponentially for smooth periodic integrands, but the rate drops as the loops get close
(the integrand gets a sharp peak), so n must grow near contact; see ``suggest_n``.
"""

from __future__ import annotations

import math

import torch

MU0 = 4e-7 * math.pi  # vacuum permeability (pre-2019 SI value; differs from CODATA by ~1e-10)

AXES = ("x", "y", "z")

# P_v: columns are the images of e_x, e_y, e_z. P_v e_z = e_v, all are rotations (det +1).
_P = {
    "x": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "y": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "z": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}


def axis_rotation(axis: str, dtype=torch.float64, device=None) -> torch.Tensor:
    """P_v: rotation that maps the z-axis loop onto the loop of ``axis``."""
    return torch.tensor(_P[axis], dtype=dtype, device=device)


def loop_points(
    axis: str, a: float, n: int, dtype=torch.float64, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """R_v(θ_i) and dR_v/dθ(θ_i) at θ_i = 2π i / n. Shapes (n, 3) and (n, 3)."""
    theta = torch.arange(n, dtype=dtype, device=device) * (2 * math.pi / n)
    c, s, z = torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)
    P = axis_rotation(axis, dtype, device)
    R = a * torch.stack([c, s, z], dim=-1) @ P.T
    dR = a * torch.stack([-s, c, z], dim=-1) @ P.T
    return R, dR


def _as_batch(r: torch.Tensor, C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if r.dim() == 1:
        r = r.unsqueeze(0)
    if C.dim() == 2:
        C = C.unsqueeze(0)
    C = C.to(dtype=r.dtype, device=r.device).expand(r.shape[0], 3, 3)
    return r, C


def g_loops(
    r: torch.Tensor,
    C: torch.Tensor,
    a: float,
    j_axes: str = "xyz",
    k_axes: str = "xyz",
    n: int = 128,
    n_k: int | None = None,
    chunk: int | None = None,
) -> torch.Tensor:
    """Coil geometry information g (eq. 3) for every pair (jv <- kw).

    Args:
        r: r_{j<-k}, shape (B, 3) or (3,), frame of coil k. Sets dtype and device.
        C: C^{k/j}, shape (B, 3, 3) or (3, 3).
        a: loop radius (both coils).
        j_axes, k_axes: which loops of coil j and coil k, e.g. "xyz" or "z".
        n: quadrature points on each loop of coil j; n_k on coil k (default n).
        chunk: samples per chunk (default: keep each chunk to about 2**25 elements).

    Returns:
        g of shape (B, len(j_axes), len(k_axes), 6): [g_pos, g_rot] in the frame of k.
    """
    r, C = _as_batch(r, C)
    n_k = n if n_k is None else n_k
    dtype, device = r.dtype, r.device
    Rj, dRj = zip(*(loop_points(v, a, n, dtype, device) for v in j_axes), strict=True)
    Rk, dRk = zip(*(loop_points(w, a, n_k, dtype, device) for w in k_axes), strict=True)
    Rj, dRj = torch.stack(Rj), torch.stack(dRj)  # (Lj, nj, 3)
    Rk, dRk = torch.stack(Rk), torch.stack(dRk)  # (Lk, nk, 3)
    Lj, Lk = len(j_axes), len(k_axes)
    dth_j, dth_k = 2 * math.pi / n, 2 * math.pi / n_k

    if chunk is None:
        chunk = max(1, 2**25 // (Lj * Lk * n * n_k * 3))

    out = []
    for s in range(0, r.shape[0], chunk):
        rb, Cb = r[s : s + chunk], C[s : s + chunk]
        CRj = torch.einsum("bpq,lnq->blnp", Cb, Rj)  # C R_jv, (b, Lj, nj, 3)
        CdRj = torch.einsum("bpq,lnq->blnp", Cb, dRj)
        # r_{jv<-kw}(θ_j, θ_k): (b, Lj, Lk, nj, nk, 3)
        rr = (
            rb[:, None, None, None, None, :]
            + CRj[:, :, None, :, None, :]
            - Rk[None, None, :, None, :, :]
        )
        dl_k = dRk[None, None, :, None, :, :].expand_as(rr)
        inv3 = torch.linalg.vector_norm(rr, dim=-1, keepdim=True).pow(-3)
        g_inner = (torch.linalg.cross(rr, dl_k) * inv3).sum(dim=-2) * dth_k  # (b,Lj,Lk,nj,3)
        dl_j = CdRj[:, :, None, :, :].expand_as(g_inner)
        f = torch.linalg.cross(g_inner, dl_j) * dth_j  # force elements on loop j
        g_pos = f.sum(dim=-2)
        g_rot = torch.linalg.cross(CRj[:, :, None, :, :].expand_as(f), f).sum(dim=-2)
        out.append(torch.cat([g_pos, g_rot], dim=-1))
    return torch.cat(out, dim=0)


def g_pair(
    r: torch.Tensor, C: torch.Tensor, a: float, v: str, w: str, n: int = 128, **kw
) -> torch.Tensor:
    """g_{jv<-kw} (eq. 3), shape (B, 6)."""
    return g_loops(r, C, a, j_axes=v, k_axes=w, n=n, **kw)[:, 0, 0]


def apply_offset(g: torch.Tensor, r_off: torch.Tensor) -> torch.Tensor:
    """Eq. (4): g_off = [I 0; [r_off]× I] g, i.e. g_rot += r_off × g_pos.

    r_off is broadcast against g[..., :3] and must be in the same frame as g.
    """
    g_pos, g_rot = g[..., :3], g[..., 3:]
    r_off = r_off.to(dtype=g.dtype, device=g.device).expand_as(g_pos)
    return torch.cat([g_pos, g_rot + torch.linalg.cross(r_off, g_pos)], dim=-1)


def coil_G(
    r: torch.Tensor,
    C: torch.Tensor,
    a: float,
    n: int = 128,
    r_off: torch.Tensor | None = None,
    **kw,
) -> torch.Tensor:
    """G_{j<-k} ∈ R^{6×9} (eqs. 4–5), shape (B, 6, 9), frame of coil k.

    r_off: offset r_{jv off} of each loop of coil j from the body center of j, in the
    frame of coil j, shape (3, 3) or (B, 3, 3) with row v = loop v. It only moves the
    torque reference (eq. 4); r is still the vector between the coil centers.
    """
    r, C = _as_batch(r, C)
    g = g_loops(r, C, a, "xyz", "xyz", n=n, **kw)  # (B, v, w, 6)
    if r_off is not None:
        r_off = r_off.to(dtype=r.dtype, device=r.device).expand(r.shape[0], 3, 3)
        r_off_k = torch.einsum("bpq,bvq->bvp", C, r_off)  # to the frame of coil k
        g = apply_offset(g, r_off_k[:, :, None, :])
    A = math.pi * a**2
    # column 3w + v: (B, v, w, 6) -> (B, 6, w, v) -> (B, 6, 9)
    return g.permute(0, 3, 2, 1).reshape(r.shape[0], 6, 9) / A**2


def wrench(G: torch.Tensor, mu_k: torch.Tensor, mu_j: torch.Tensor) -> torch.Tensor:
    """Eq. (5): u_{j<-k} = μ0/(4π) G (μ_k ⊗ μ_j), shape (B, 6) = [force, torque].

    μ_k and μ_j are body-frame dipole moments (μ = N_t A c), shape (B, 3) or (3,).
    """
    mu_k = mu_k.to(G).expand(G.shape[0], 3)
    mu_j = mu_j.to(G).expand(G.shape[0], 3)
    kron = (mu_k[:, :, None] * mu_j[:, None, :]).reshape(-1, 9)  # index 3w + v
    return MU0 / (4 * math.pi) * torch.einsum("bij,bj->bi", G, kron)


def suggest_n(
    r: torch.Tensor, a: float, c: float = 2.0, n_min: int = 64, n_max: int = 16384
) -> int:
    """Quadrature points per loop for a batch, from a lower bound on the loop gap.

    Both coils lie inside spheres of radius a, so the gap between any two loop points is
    at least δ = ||r|| - 2a. We ask for a point spacing 2πa/n ≤ δ/c. This is a heuristic;
    its accuracy near contact is measured in Step 2.
    """
    d = torch.linalg.vector_norm(torch.atleast_2d(r), dim=-1).min().item()
    gap = d - 2 * a
    if gap <= 0:
        raise ValueError(f"coils may intersect: ||r|| = {d} <= 2a = {2 * a}")
    n = math.ceil(c * 2 * math.pi * a / gap)
    return int(min(max(n, n_min), n_max))
