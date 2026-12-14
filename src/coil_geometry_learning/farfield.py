"""Far-field (dipole) model (Sec. II-C).

Same frame conventions as ``exact.py``: everything in the frame of coil k, r = r_{j<-k},
C = C^{k/j}.

    B_k(r)   = μ0/(4π d^3) (3 M_k e_r - μ_k),            M = μ·e_r, e_r = r/d, d = ||r||
    f_{j<-k} = 3μ0/(4π d^4) ((μ_k·μ_j - 5 M_k M_j) e_r + M_k μ_j + M_j μ_k)
    τ_{j<-k} = μ_j × B_k
"""

from __future__ import annotations

import math

import torch

from .exact import MU0


def dipole_field(mu_k: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """B_k at r without the factor μ0/(4π). Shapes (..., 3)."""
    d = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    e = r / d
    M_k = (mu_k * e).sum(-1, keepdim=True)
    return (3 * M_k * e - mu_k) / d**3


def dipole_wrench(mu_k: torch.Tensor, mu_j: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """[f, τ] on dipole j from dipole k without μ0/(4π), all in one frame. (..., 6)."""
    d = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    e = r / d
    M_k = (mu_k * e).sum(-1, keepdim=True)
    M_j = (mu_j * e).sum(-1, keepdim=True)
    kj = (mu_k * mu_j).sum(-1, keepdim=True)
    f = 3 / d**4 * ((kj - 5 * M_k * M_j) * e + M_k * mu_j + M_j * mu_k)
    tau = torch.linalg.cross(mu_j, dipole_field(mu_k, r))
    return torch.cat([f, tau], dim=-1)


def farfield_G(r: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Far-field G_{j<-k}, shape (B, 6, 9), in the same layout as ``exact.coil_G``.

    Column 3w + v is the wrench for μ_k = e_w and μ_j^b = e_v (μ_j = C e_v in frame k).
    """
    if r.dim() == 1:
        r = r.unsqueeze(0)
    if C.dim() == 2:
        C = C.unsqueeze(0)
    C = C.to(r).expand(r.shape[0], 3, 3)
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    cols = []
    for w in range(3):
        for v in range(3):
            mu_k = eye[w].expand_as(r)
            mu_j = C[:, :, v]
            cols.append(dipole_wrench(mu_k, mu_j, r))
    return torch.stack(cols, dim=-1)


def farfield_wrench(r, C, mu_k, mu_j) -> torch.Tensor:
    """u_{j<-k} = μ0/(4π) [f, τ] with physical units; μ_k, μ_j in their body frames."""
    if r.dim() == 1:
        r = r.unsqueeze(0)
    if C.dim() == 2:
        C = C.unsqueeze(0)
    mu_j_k = torch.einsum("bpq,bq->bp", C.to(r).expand(r.shape[0], 3, 3), mu_j.to(r).expand_as(r))
    return MU0 / (4 * math.pi) * dipole_wrench(mu_k.to(r).expand_as(r), mu_j_k, r)
