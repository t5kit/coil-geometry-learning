"""AC magnetic actuation and decentralized current allocation (Sec. III-B, eqs. 6–7).

Frames as in ``exact.py``: G = G_{j<-k} in the frame of coil k, u = [f; τ] is the force
on coil j and the torque on coil j about its center, components in the frame of coil k.
Dipole moments μ = N_t A c are in their own body frames.

- Assumption 1: μ_j(t) = s_j sin ωt + c_j cos ωt with ω much faster than the dynamics.
- Eq. (6): the average over one period is
      u^avg_{j<-k} = μ0/(8π) G (s_k ⊗ s_j + c_k ⊗ c_j),
  because sin² and cos² average to 1/2 and sin·cos to 0.
- Eq. (7): for given amplitudes of coil k the average is linear in [s_j; c_j]:
      u^avg = M [s_j; c_j],   M = μ0/(8π) G [s_k ⊗ E3, c_k ⊗ E3] ∈ R^{6×6},
  so coil j finds its amplitudes from the commanded wrench by solving with M. Coil k's
  amplitudes follow a law known to both (Assumption 3), so no communication is needed.
- Assumption 3 (target satellite 1): s_1 = c_amp0 η [0.1, 0.3, 0.7],
  c_1 = c_amp0 η [1, 1, 1] − s_1 (we read the paper's "c_amp0 η − s_1" with η times the
  ones vector), η = ‖r_12(t)‖ / ‖r_12(0)‖, c_amp0 = 3 A.
- Reaction on coil k: Newton's third law for the force, and the torque that conserves
  angular momentum, τ_k = −τ_j − r_{j<-k} × f_j (all in the frame of k).
"""

from __future__ import annotations

import math

import torch

from .exact import MU0, wrench

TARGET_PATTERN = (0.1, 0.3, 0.7)


def target_amplitudes(eta: torch.Tensor, c_amp0: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Assumption 3: current amplitudes (s_1, c_1) of the target in A, shape (B, 3)."""
    eta = torch.as_tensor(eta, dtype=torch.float64).reshape(-1, 1)
    pattern = torch.tensor(TARGET_PATTERN, dtype=eta.dtype, device=eta.device)
    s = c_amp0 * eta * pattern
    return s, c_amp0 * eta - s


def averaged_wrench(
    G: torch.Tensor, s_k: torch.Tensor, c_k: torch.Tensor, s_j: torch.Tensor, c_j: torch.Tensor
) -> torch.Tensor:
    """Eq. (6): μ0/(8π) G (s_k ⊗ s_j + c_k ⊗ c_j), (B, 6). Amplitudes are dipoles μ."""
    return 0.5 * (wrench(G, s_k, s_j) + wrench(G, c_k, c_j))


def allocation_matrix(G: torch.Tensor, s_k: torch.Tensor, c_k: torch.Tensor) -> torch.Tensor:
    """Eq. (7): M = μ0/(8π) G [s_k ⊗ E3, c_k ⊗ E3], (B, 6, 6)."""
    E3 = torch.eye(3, dtype=G.dtype, device=G.device)
    B = G.shape[0]

    def kron_E3(v):  # (B, 3) → (B, 9, 3), (v ⊗ E3)[3w + i, i] = v_w
        return (v.to(G).expand(B, 3)[:, :, None, None] * E3).reshape(B, 9, 3)

    K = torch.cat([kron_E3(s_k), kron_E3(c_k)], dim=-1)  # (B, 9, 6)
    return MU0 / (8 * math.pi) * G @ K


def allocate(
    G: torch.Tensor, s_k: torch.Tensor, c_k: torch.Tensor, u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. (7): amplitudes (s_j, c_j) (dipoles, body frame of j) giving the averaged
    wrench u (B, 6) on coil j for the given amplitudes of coil k."""
    sc = torch.linalg.solve(allocation_matrix(G, s_k, c_k), u)
    return sc[:, :3], sc[:, 3:]


def reaction(u_j: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Wrench on coil k (about its center, frame of k) from the wrench u_j on coil j:
    f_k = −f_j, τ_k = −τ_j − r_{j<-k} × f_j."""
    f, tau = u_j[:, :3], u_j[:, 3:]
    return torch.cat([-f, -tau - torch.linalg.cross(r.to(f).expand_as(f), f)], dim=-1)
