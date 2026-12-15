"""Exact coil-to-coil model: Biot–Savart integral over two circular loops (Sec. II-B, III-A).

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

Two ways to evaluate eq. (3) (``method``):

- ``"semi"`` (default): g_inner(θ_j) is minus 4π times the H field of loop kw (unit
  current) at the point of loop jv, so it is evaluated in closed form with complete
  elliptic integrals (numerically stable form of Ortner et al., "Numerically stable and
  computationally efficient expression for the magnetic field of a current loop",
  Magnetism 3(1), 2023, with Bulirsch's cel algorithm). Only the outer integral over θ_j
  is numerical. Its integrand peaks where loop jv comes closest to loop kw, so the n
  nodes are the quantiles of a node density that is half uniform and half a wrapped
  Cauchy density centered at that point, with a width taken from how fast the distance
  grows around it. This keeps the error small with the same n at every distance down to
  contact (about 1e-7 relative at n = 128 for ||r|| = 1.0005 * 2a).
- ``"double"``: the double integral exactly as written in eq. (3), trapezoidal rule
  with n equally spaced points on each loop. Kept as an independent reference. It
  converges slowly near contact (worse than 1e-2 at n = 4096 for coplanar loops at
  ||r|| = 1.0005 * 2a).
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
    method: str = "semi",
    n_k: int | None = None,
    graded: bool = True,
    chunk: int | None = None,
) -> torch.Tensor:
    """Coil geometry information g (eq. 3) for every pair (jv <- kw).

    Args:
        r: r_{j<-k}, shape (B, 3) or (3,), frame of coil k. Sets dtype and device.
        C: C^{k/j}, shape (B, 3, 3) or (3, 3).
        a: loop radius (both coils).
        j_axes, k_axes: which loops of coil j and coil k, e.g. "xyz" or "z".
        n: quadrature points on each loop of coil j.
        method: "semi" (closed-form inner integral) or "double" (eq. 3 as written).
        n_k: "double" only: points on each loop of coil k (default n).
        graded: "semi" only: cluster the outer nodes near contact (False: equally spaced).
        chunk: samples per chunk (default: keep each chunk to a few times 2**24 elements).

    Returns:
        g of shape (B, len(j_axes), len(k_axes), 6): [g_pos, g_rot] in the frame of k.
    """
    r, C = _as_batch(r, C)
    if method == "semi":
        return _g_semi(r, C, a, j_axes, k_axes, n, graded, chunk)
    if method != "double":
        raise ValueError(f"unknown method {method!r}")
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


def loop_field_integral(x: torch.Tensor, a: float, iters: int = 10) -> torch.Tensor:
    """∮ r × dl / ||r||^3 for the z loop of radius a at the origin, r = x - R(θ).

    This is g_inner for a reference loop in its own frame, equal to -4π H / I. x has shape
    (..., 3) in the loop frame. Closed form of Ortner et al. (Magnetism 2023) with a
    fixed number of iterations of Bulirsch's cel algorithm (the AGM step converges
    quadratically; 10 iterations reach float64 precision even next to the wire).
    Points on the wire itself give inf/nan.
    """
    X, Y, Z = x.unbind(-1)
    rho = torch.sqrt(X * X + Y * Y)
    r = rho / a
    z = Z / a
    z2 = z * z
    x0 = z2 + (r + 1) ** 2
    k2 = 4 * r / x0
    q2 = (z2 + (r - 1) ** 2) / x0
    q = torch.sqrt(q2)
    p = 1 + q
    pf = 1.0 / (4 * math.pi * a * torch.sqrt(x0) * q2)

    def cel(cc, ss):  # cel(q, p, cc, ss) after Bulirsch's first step, as in Ortner et al.
        qc, pp, em, kk = q, p, p, q
        for _ in range(iters):
            qc = 2 * torch.sqrt(kk)
            kk = em * qc
            g = kk / pp
            cc, ss = cc + ss / pp, 2 * (ss + cc * g)
            pp = pp + g
            em = em + qc
        return (math.pi / 2) * (ss + cc * em) / (em * (em + pp))

    cc = k2 * 4 * z / x0
    H_rho = pf * cel(cc, 2 * cc * q / p)
    k4 = k2 * k2
    H_z = -pf * cel(k4 - (q2 + 1) * (4 / x0), 2 * q * (k4 / p - (4 / x0) * p))
    on_axis = rho == 0
    inv_rho = torch.where(on_axis, torch.zeros_like(rho), 1 / torch.where(on_axis, 1, rho))
    H = torch.stack([H_rho * X * inv_rho, H_rho * Y * inv_rho, H_z], dim=-1)
    return -4 * math.pi * H


def _loop_distance(x_loc: torch.Tensor, a: float) -> torch.Tensor:
    """Distance from points x (loop frame, (..., 3)) to the z loop of radius a."""
    rho = torch.sqrt(x_loc[..., 0] ** 2 + x_loc[..., 1] ** 2)
    return torch.sqrt(x_loc[..., 2] ** 2 + (rho - a) ** 2)


def _graded_nodes(
    t0: torch.Tensor, s: torch.Tensor, n: int, alpha: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Periodic quadrature nodes θ_i and weights, shape (..., n).

    θ_i = t0 + x_i, where x_i in [-π, π) are the quantiles (i + n/2)/n of the density
    ρ(x) = α/(2π) + (1-α) wrapped-Cauchy(x; scale s), and the weights are 1/(n ρ(x_i)).
    This is the trapezoidal rule after a smooth periodic change of variables, so it keeps
    exponential convergence while putting half the nodes within about s of t0.
    """
    dtype, device = t0.dtype, t0.device
    tgt = ((torch.arange(n, dtype=dtype, device=device) + n / 2) % n) / n - 0.5  # in [-.5,.5)
    s = s[..., None]
    shape = (*t0.shape, n)
    two_pi = 2 * math.pi

    def cdf(x):  # F(x) - 1/2 for x in [-π, π)
        u = 2 * torch.atan2(torch.sin(x / 2), s * torch.cos(x / 2))
        return (alpha * x + (1 - alpha) * u) / two_pi

    def dens(x):
        c, sn = torch.cos(x / 2), torch.sin(x / 2)
        return (alpha + (1 - alpha) * s / (s * s * c * c + sn * sn)) / two_pi

    lo = torch.full(shape, -math.pi, dtype=dtype, device=device)
    hi = torch.full(shape, math.pi, dtype=dtype, device=device)
    tgt = tgt.expand(shape)
    for _ in range(14):  # bisection to 2π/2^14, then safeguarded Newton
        mid = (lo + hi) / 2
        below = cdf(mid) < tgt
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    x = (lo + hi) / 2
    for _ in range(4):
        x = (x - (cdf(x) - tgt) / dens(x)).clamp(lo, hi)
    return t0[..., None] + x, 1 / (n * dens(x))


def _closest_and_width(r, CE1, CE2, Pk, a, n_search=512, rounds=3):
    """For each (sample, jv, kw): θ_j* where loop jv is closest to loop kw, and the half
    width (rad) over which the distance doubles. r (b,1,1,3); CE1, CE2 (b,V,1,3)."""
    dtype, device = r.dtype, r.device

    def dist(th):  # th (b,V,W,m) -> (b,V,W,m)
        x = r[..., None, :] + a * (
            torch.cos(th)[..., None] * CE1[..., None, :]
            + torch.sin(th)[..., None] * CE2[..., None, :]
        )
        return _loop_distance(torch.einsum("bvwmp,wpq->bvwmq", x, Pk), a)

    shape = (r.shape[0], CE1.shape[1], Pk.shape[0])
    t0 = torch.zeros(shape, dtype=dtype, device=device)
    grid = torch.arange(n_search, dtype=dtype, device=device) / n_search
    width = 2 * math.pi
    for i in range(rounds):
        th = t0[..., None] + (grid - (0.0 if i == 0 else 0.5)) * width
        t0 = th.gather(-1, dist(th).argmin(-1, keepdim=True))[..., 0]
        width = 4 * width / n_search
    d_min = dist(t0[..., None])[..., 0]
    offs = torch.logspace(-7, math.log10(math.pi), 96, dtype=dtype, device=device)
    widths = []
    for sign in (1.0, -1.0):
        far = dist(t0[..., None] + sign * offs) >= 2 * d_min[..., None]
        idx = torch.where(far.any(-1), far.to(torch.int8).argmax(-1), len(offs) - 1)
        widths.append(offs[idx])
    return t0, torch.minimum(*widths)


def _g_semi(r, C, a, j_axes, k_axes, n, graded, chunk, c_width=2.0, s_min=1e-6):
    dtype, device = r.dtype, r.device
    Pj = torch.stack([axis_rotation(v, dtype, device) for v in j_axes])  # (V,3,3)
    Pk = torch.stack([axis_rotation(w, dtype, device) for w in k_axes])  # (W,3,3)
    V, W = len(j_axes), len(k_axes)
    if chunk is None:
        chunk = max(1, 2**24 // (V * W * max(n, 512)))
    out = []
    for s0 in range(0, r.shape[0], chunk):
        rb, Cb = r[s0 : s0 + chunk], C[s0 : s0 + chunk]
        CPj = torch.einsum("bpq,vqs->bvps", Cb, Pj)  # columns: C P_v e_x, C P_v e_y, n_jv
        CE1, CE2 = CPj[..., 0][:, :, None, :], CPj[..., 1][:, :, None, :]  # (b,V,1,3)
        rr = rb[:, None, None, :]
        if graded:
            t0, half_width = _closest_and_width(rr, CE1, CE2, Pk, a)
            th, wt = _graded_nodes(t0, (c_width * half_width).clamp(s_min, 1.0), n)
        else:
            th = torch.arange(n, dtype=dtype, device=device) * (2 * math.pi / n)
            th = th.expand(rb.shape[0], V, W, n)
            wt = torch.full_like(th, 2 * math.pi / n)
        cos, sin = torch.cos(th)[..., None], torch.sin(th)[..., None]
        CRj = a * (cos * CE1[..., None, :] + sin * CE2[..., None, :])  # C R_jv, (b,V,W,n,3)
        CdRj = a * (-sin * CE1[..., None, :] + cos * CE2[..., None, :])
        x_loc = torch.einsum("bvwnp,wpq->bvwnq", rr[..., None, :] + CRj, Pk)
        g_inner = torch.einsum("bvwnq,wpq->bvwnp", loop_field_integral(x_loc, a), Pk)
        f = torch.linalg.cross(g_inner, CdRj) * wt[..., None]  # force elements on loop j
        g_pos = f.sum(dim=-2)
        g_rot = torch.linalg.cross(CRj, f).sum(dim=-2)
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
    return G_from_g(g, C, a, r_off)


def G_from_g(
    g: torch.Tensor, C: torch.Tensor, a: float, r_off: torch.Tensor | None = None
) -> torch.Tensor:
    """Eqs. (4)–(5): g of shape (B, v, w, 6) (frame of k) → G_{j<-k}, shape (B, 6, 9).

    C: C^{k/j}, shape (B, 3, 3) or (3, 3). r_off as in ``coil_G``.
    """
    B = g.shape[0]
    C = C.to(g).expand(B, 3, 3)
    if r_off is not None:
        r_off = r_off.to(g).expand(B, 3, 3)
        r_off_k = torch.einsum("bpq,bvq->bvp", C, r_off)  # to the frame of coil k
        g = apply_offset(g, r_off_k[:, :, None, :])
    A = math.pi * a**2
    # column 3w + v: (B, v, w, 6) -> (B, 6, w, v) -> (B, 6, 9)
    return g.permute(0, 3, 2, 1).reshape(B, 6, 9) / A**2


def wrench(G: torch.Tensor, mu_k: torch.Tensor, mu_j: torch.Tensor) -> torch.Tensor:
    """Eq. (5): u_{j<-k} = μ0/(4π) G (μ_k ⊗ μ_j), shape (B, 6) = [force, torque].

    μ_k and μ_j are body-frame dipole moments (μ = N_t A c), shape (B, 3) or (3,).
    """
    mu_k = mu_k.to(G).expand(G.shape[0], 3)
    mu_j = mu_j.to(G).expand(G.shape[0], 3)
    kron = (mu_k[:, :, None] * mu_j[:, None, :]).reshape(-1, 9)  # index 3w + v
    return MU0 / (4 * math.pi) * torch.einsum("bij,bj->bi", G, kron)
