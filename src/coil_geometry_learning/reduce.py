"""Input reduction and label transforms (Sec. IV-A, eqs. 8–12) and radius scaling (eq. 13).

The coil geometry information of one loop pair, g_{jv<-kw}, depends only on the center
r_{j<-k} of loop jv and its normal n_jv, relative to loop kw. Frames (all as in
``exact.py``, with the paper's frame A = the frame of coil k):

- B_kw: z axis along the normal n_kw of loop kw. C^{A/B_kw} = P_w (columns
  [n_ky, n_kz, n_kx] for w = x, etc.; eq. 8).
- Eq. (9): flip r so that it lies on the +z side of loop kw:
    r^{b_kw} = sgn(n_kw · r) C^{B_kw/A} r,   n^{b_kw}_jv = C^{B_kw/A} n_jv,   sgn(0) = 1.
- Eq. (10): rotate about z by θ = atan2(r^b_2, r^b_1), giving frame D_{j<-kw} in which
  r^d_2 = 0:  C^{D/A} = C^{D/B_kw} C^{B_kw/A},  C^{D/B} = [[c, s, 0], [-s, c, 0], [0, 0, 1]].
- Eq. (11): the 4 inputs x = [r̂_1, r̂_2, ϕ_1, ϕ_2] with r̂ = [r^d_1, r^d_3] (both ≥ 0),
  ϕ_1 = atan2(n^d_2, n^d_1) ∈ (-π, π], ϕ_2 = arccos(n^d_3) ∈ [0, π].
  (Algorithm 1 of the paper feeds the 3-vector n^d instead of ϕ; we follow eq. 11.)
- Eq. (12): label in frame D:  g^d = diag(sgn C^{D/A}, C^{D/A}) g^a.
  The sign holds because inverting space through the center of loop kw maps the loop
  onto itself with the same current direction and maps loop jv to the loop centered at
  -r with the same normal: the force changes sign and the torque about the center of jv
  does not. Its inverse is g^a = diag(sgn C^{A/D}, C^{A/D}) g^d. (Algorithm 1, line 21
  of the paper omits sgn here; without it the force of loops below the plane of kw would
  have the wrong sign.)
- Eq. (13), Theorem IV.1: for radius a = γ a_NN,
    g(r, n; a) = diag(I, γ I) g(r/γ, n; a_NN).
  The force part is scale-free, the torque part scales with the lever arm.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .exact import G_from_g, _as_batch, axis_rotation, g_loops


def reduce_inputs(
    r: torch.Tensor, C: torch.Tensor, j_axes: str = "xyz", k_axes: str = "xyz"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eqs. (8)–(11) for every loop pair (jv <- kw).

    Args:
        r: r_{j<-k}, shape (B, 3) or (3,), frame of coil k (= frame A).
        C: C^{k/j}, shape (B, 3, 3) or (3, 3); column v is n_jv in frame A.

    Returns:
        x: reduced inputs [r̂_1, r̂_2, ϕ_1, ϕ_2], shape (B, V, W, 4).
        C_DA: C^{D_{j<-kw}/A}, shape (B, W, 3, 3).
        sign: sgn(n_kw · r), shape (B, W).
    """
    r, C = _as_batch(r, C)
    dtype, device = r.dtype, r.device
    P = torch.stack([axis_rotation(w, dtype, device) for w in k_axes])  # C^{A/B_kw}, (W,3,3)
    v_idx = ["xyz".index(v) for v in j_axes]

    r_b = torch.einsum("wqp,bq->bwp", P, r)  # C^{B_kw/A} r, (B, W, 3)
    sign = torch.where(r_b[..., 2] >= 0, 1.0, -1.0).to(dtype)  # sgn(n_kw · r), sgn(0) = 1
    r_b = sign[..., None] * r_b
    theta = torch.atan2(r_b[..., 1], r_b[..., 0])
    c, s = torch.cos(theta), torch.sin(theta)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    C_DB = torch.stack(
        [
            torch.stack([c, s, zero], -1),
            torch.stack([-s, c, zero], -1),
            torch.stack([zero, zero, one], -1),
        ],
        dim=-2,
    )  # (B, W, 3, 3)
    C_DA = C_DB @ P.transpose(-1, -2)

    r_hat = torch.stack([torch.hypot(r_b[..., 0], r_b[..., 1]), r_b[..., 2]], -1)  # (B, W, 2)
    n_j = C[:, :, v_idx].transpose(1, 2)  # n_jv in frame A, (B, V, 3)
    n_d = torch.einsum("bwpq,bvq->bvwp", C_DA, n_j)  # (B, V, W, 3)
    phi = torch.stack(
        [torch.atan2(n_d[..., 1], n_d[..., 0]), torch.arccos(n_d[..., 2].clamp(-1.0, 1.0))], -1
    )
    x = torch.cat([r_hat[:, None].expand(-1, len(j_axes), -1, -1), phi], dim=-1)
    return x, C_DA, sign


def to_reduced(g: torch.Tensor, C_DA: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Eq. (12): g^a (..., 6) → g^d. C_DA (..., 3, 3) and sign (...) broadcast against g."""
    g_pos = sign[..., None] * (C_DA @ g[..., :3, None])[..., 0]
    g_rot = (C_DA @ g[..., 3:, None])[..., 0]
    return torch.cat([g_pos, g_rot], -1)


def from_reduced(g_d: torch.Tensor, C_DA: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Inverse of eq. (12): g^d (..., 6) → g^a, including the sign."""
    C_AD = C_DA.transpose(-1, -2)
    g_pos = sign[..., None] * (C_AD @ g_d[..., :3, None])[..., 0]
    g_rot = (C_AD @ g_d[..., 3:, None])[..., 0]
    return torch.cat([g_pos, g_rot], -1)


def reduced_pose(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From x = [r̂_1, r̂_2, ϕ_1, ϕ_2] (B, 4): r^d = [r̂_1, 0, r̂_2] and a C whose z column is
    n^d = [cos ϕ_1 sin ϕ_2, sin ϕ_1 sin ϕ_2, cos ϕ_2] (C = R_z(ϕ_1) R_y(ϕ_2))."""
    r_d = torch.stack([x[:, 0], torch.zeros_like(x[:, 0]), x[:, 1]], -1)
    c1, s1, c2, s2 = torch.cos(x[:, 2]), torch.sin(x[:, 2]), torch.cos(x[:, 3]), torch.sin(x[:, 3])
    zero = torch.zeros_like(c1)
    C = torch.stack(
        [
            torch.stack([c1 * c2, -s1, c1 * s2], -1),
            torch.stack([s1 * c2, c1, s1 * s2], -1),
            torch.stack([-s2, zero, c2], -1),
        ],
        dim=-2,
    )
    return r_d, C


def reduced_exact(x: torch.Tensor, a: float, n: int = 128, **kw) -> torch.Tensor:
    """Label g^d_{jz<-kz} (eq. 12) for reduced inputs x (B, 4), by the exact model. (B, 6)."""
    r_d, C = reduced_pose(x)
    return g_loops(r_d, C, a, j_axes="z", k_axes="z", n=n, **kw)[:, 0, 0]


def assemble_G(
    model: Callable[[torch.Tensor], torch.Tensor],
    r: torch.Tensor,
    C: torch.Tensor,
    a: float,
    a_nn: float | None = None,
    r_off: torch.Tensor | None = None,
) -> torch.Tensor:
    """G_{j<-k} (B, 6, 9) from a reduced model (Algorithm 1, online part, with eq. 13).

    model maps reduced inputs (N, 4) to g^d (N, 6) for loop radius a_nn (default a).
    For a = γ a_NN the inputs r̂ are divided by γ and the torque part multiplied by γ.
    """
    r, C = _as_batch(r, C)
    gamma = 1.0 if a_nn is None else a / a_nn
    x, C_DA, sign = reduce_inputs(r, C)  # (B,3,3,4), (B,3,3,3), (B,3)
    x = torch.cat([x[..., :2] / gamma, x[..., 2:]], -1)
    g_d = model(x.reshape(-1, 4)).reshape(*x.shape[:3], 6)
    g_d = torch.cat([g_d[..., :3], gamma * g_d[..., 3:]], -1)
    g = from_reduced(g_d, C_DA[:, None], sign[:, None])  # (B, v, w, 6)
    return G_from_g(g, C, a, r_off)
