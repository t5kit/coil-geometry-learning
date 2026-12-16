"""Certified error bound (Sec. IV-C, eqs. 14–17, Theorem IV.2), and measured counterparts.

Blocks: inputs x = [r̂_1, r̂_2 | ϕ_1, ϕ_2] (columns r, ϕ); outputs g^d = [position (3) |
rotation (3)] (rows pos, rot). Lipschitz constants are 2×2 matrices L[row, column], and the
error Δg = [‖Δg_pos‖, ‖Δg_rot‖]. Eq. (14):

    sup_{x∈S} Δg(x) ≤ sup_{x'∈T} Δg(x') + (L_g + L_𝔤) [ρ_r; ρ_ϕ]

Paper formulas (as written):
- Eq. (15): L_g = L_0 [[1, a + r_min/2], [a, a(a + r_min)]], L_0 = 2 (2π a)² / r_min³;
  covering radii ρ_r = sqrt(r̄² − r̲²) / (2 N^{1/4}), ρ_ϕ = sqrt(2π) / N^{1/4}.
- Eq. (17): L_𝔤[i, b] = 1.129^L Π_{l=2}^{L} σ(W_l) · σ(W_dl[i] W_{L+1}) σ(W_1 W_di[:, b]),
  with our standardization as W_di = diag(1 / x_std), W_dl = diag(y_std). LayerNorm is not
  in eq. (17); we follow the paper, so this L_𝔤 is not a proven bound for our MLP.
  Models trained with distance scaling (``model.py``) have a further nonlinear output
  map that eq. (17) does not cover either.
- Eq. (16): for a = γ a_NN the bound scales by diag(1, γ).

Measured counterparts (ours; estimates, not proofs):
- L_g and L_𝔤 as the largest block spectral norms of the Jacobian over sampled points with
  a local search (the exact model by central differences in float64). A sampled maximum
  is a lower estimate of the true supremum.
- Covering: for each probe point, the training point nearest in the metric
  ‖(w_r Δr̂, w_ϕ Δϕ)‖; ρ_r, ρ_ϕ are the largest Δr̂, Δϕ to these neighbors. The probes
  are random, so this too is a lower estimate of the supremum over the region.
- Local check: Δg(x) ≤ Δg(x') + L [‖Δr̂‖; ‖Δϕ‖] for each probe x and its neighbor x'.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from scipy.spatial import cKDTree

from .dataset import A_NN, REGIONS, sample_inputs
from .model import CoilMLP
from .reduce import reduced_exact

GELU_LIP = 1.129  # ‖GELU‖_Lip used in the paper (max GELU'(x) ≈ 1.1289)
IN_BLOCKS = (slice(0, 2), slice(2, 4))  # r̂, ϕ
OUT_BLOCKS = (slice(0, 3), slice(3, 6))  # position, rotation


# ---------------------------------------------------------------- paper (eqs. 15–17)


def region_radii(region: str, a: float = A_NN) -> tuple[float, float]:
    """(r̲, r̄) of a region in meters."""
    lo, hi, _ = REGIONS[region]
    return 2 * a * lo, 2 * a * hi


def r_min(region: str, a: float = A_NN) -> float:
    """Lower bound of the distance between the two loops: centers ≥ r̲ apart, each loop
    within a of its center, so every pair of points is ≥ r̲ − 2a apart."""
    return region_radii(region, a)[0] - 2 * a


def paper_L0(a: float, rmin: float) -> float:
    return 2 * (2 * math.pi * a) ** 2 / rmin**3


def paper_Lg(a: float, rmin: float) -> np.ndarray:
    """Eq. (15): L_g (2×2, rows pos/rot, columns r/ϕ)."""
    return paper_L0(a, rmin) * np.array([[1.0, a + rmin / 2], [a, a * (a + rmin)]])


def paper_covering(region: str, n: int, a: float = A_NN) -> np.ndarray:
    """Eq. (15): heuristic covering radii [ρ_r, ρ_ϕ] for n training points."""
    lo, hi = region_radii(region, a)
    q = n**0.25
    return np.array([math.sqrt(hi**2 - lo**2) / (2 * q), math.sqrt(2 * math.pi) / q])


def paper_L_mlp(model: CoilMLP) -> np.ndarray:
    """Eq. (17): L_𝔤 (2×2) from the weights and the normalization (LayerNorm ignored)."""
    Ws = [m.weight.detach().double().cpu() for m in model.linear_layers()]
    x_std = model.x_std.double().cpu()
    y_std = model.y_std.double().cpu()
    L = len(Ws) - 1  # hidden layers
    mid = GELU_LIP**L * math.prod(torch.linalg.matrix_norm(W, 2).item() for W in Ws[1:-1])
    out = np.zeros((2, 2))
    for i, rows in enumerate(OUT_BLOCKS):
        last = torch.linalg.matrix_norm(y_std[rows, None] * Ws[-1][rows], 2).item()
        for b, cols in enumerate(IN_BLOCKS):
            first = torch.linalg.matrix_norm(Ws[0][:, cols] / x_std[cols], 2).item()
            out[i, b] = mid * last * first
    return out


def scale_bound(bound: np.ndarray, gamma: float) -> np.ndarray:
    """Eq. (16): bound [pos, rot] for loop radius γ a_NN."""
    return np.asarray(bound) * np.array([1.0, gamma])


# ---------------------------------------------------------------- measured


def block_norms(J: torch.Tensor) -> torch.Tensor:
    """Spectral norms of the 2×2 blocks of Jacobians J (B, 6, 4) → (B, 2, 2)."""
    return torch.stack(
        [
            torch.stack([torch.linalg.matrix_norm(J[:, o, i], 2) for i in IN_BLOCKS], -1)
            for o in OUT_BLOCKS
        ],
        -2,
    )


def block_errors(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Δg = [‖Δg_pos‖, ‖Δg_rot‖], (B, 2)."""
    d = pred - y
    return torch.stack([d[:, o].norm(dim=-1) for o in OUT_BLOCKS], -1)


def jacobian_exact(
    x: torch.Tensor, a: float = A_NN, h: float = 1e-6, n: int = 128, batch: int = 8192
) -> torch.Tensor:
    """∂g^d/∂x of the exact model by central differences, float64 on CPU. (B, 6, 4)."""
    x = x.double().cpu()
    out = []
    eye = torch.eye(4, dtype=torch.float64) * h
    for s in range(0, x.shape[0], batch):
        xb = x[s : s + batch]
        pts = torch.cat([xb[:, None] + eye, xb[:, None] - eye], 1).reshape(-1, 4)
        y = reduced_exact(pts, a, n=n).reshape(xb.shape[0], 2, 4, 6)
        out.append(((y[:, 0] - y[:, 1]) / (2 * h)).transpose(1, 2))
    return torch.cat(out)


def jacobian_mlp(model: CoilMLP, x: torch.Tensor, batch: int = 65536) -> torch.Tensor:
    """∂𝔤/∂x of the MLP in raw units (normalization included), float64 on CPU. (B, 6, 4)."""
    m = CoilMLP()
    m.load_state_dict(model.state_dict())
    m = m.double().eval().requires_grad_(False)
    jac = torch.func.vmap(torch.func.jacrev(lambda v: m(v[None])[0]))
    return torch.cat([jac(xb).detach() for xb in x.double().cpu().split(batch)])


def project_to_region(x: torch.Tensor, region: str, a: float = A_NN) -> torch.Tensor:
    """Map reduced inputs back into a region: |r̂_1|, |r̂_2|, ‖r̂‖ clipped to [r̲, r̄],
    ϕ_1 wrapped to [-π, π), ϕ_2 in [0, π]."""
    lo, hi = region_radii(region, a)
    r = x[:, :2].abs()  # reflect (r̂ ≥ 0)
    r[r.norm(dim=-1) < 1e-12] = torch.tensor([lo, 0.0], dtype=r.dtype)
    d = r.norm(dim=-1, keepdim=True)
    r = r * d.clamp(lo, hi) / d
    phi1 = torch.remainder(x[:, 2] + math.pi, 2 * math.pi) - math.pi
    phi2 = x[:, 3].clamp(0, math.pi)
    return torch.cat([r, phi1[:, None], phi2[:, None]], -1)


def sample_with_boundary(
    n: int, region: str, gen: torch.Generator, a: float = A_NN, inner_frac: float = 0.5
) -> torch.Tensor:
    """Points of a region; a fraction of them on the inner sphere ‖r̂‖ = r̲, where the
    loops come closest and the derivatives are largest."""
    x = sample_inputs(n, region, gen, a)
    k = int(n * inner_frac)
    lo, _ = region_radii(region, a)
    x[:k, :2] *= lo / x[:k, :2].norm(dim=-1, keepdim=True)
    return x


def max_block_lipschitz(
    jac_fn: Callable[[torch.Tensor], torch.Tensor],
    region: str,
    n_samples: int,
    gen: torch.Generator,
    a: float = A_NN,
    n_top: int = 32,
    rounds: int = 6,
    n_trials: int = 8,
) -> tuple[np.ndarray, list[list[list[float]]]]:
    """Largest block Jacobian norms over a region (2×2), by random sampling and then a
    random local search from the n_top best points of each block. Also returns the
    maximizing x for each block."""
    x = sample_with_boundary(n_samples, region, gen, a)
    nb = block_norms(jac_fn(x))  # (B, 2, 2)
    best = np.zeros((2, 2))
    arg = [[None, None], [None, None]]
    scale0 = torch.tensor([0.02 * a, 0.02 * a, 0.2, 0.2], dtype=torch.float64)
    for i in range(2):
        for b in range(2):
            top = nb[:, i, b].topk(min(n_top, x.shape[0])).indices
            cur, val = x[top].clone(), nb[top, i, b].clone()
            for k in range(rounds):
                step = scale0 * 0.3**k
                noise = torch.randn(cur.shape[0], n_trials, 4, generator=gen, dtype=torch.float64)
                cand = project_to_region((cur[:, None] + noise * step).reshape(-1, 4), region, a)
                cv = block_norms(jac_fn(cand))[:, i, b].reshape(cur.shape[0], n_trials)
                cv_max, j = cv.max(1)
                better = cv_max > val
                cur[better] = cand.reshape(cur.shape[0], n_trials, 4)[better, j[better]]
                val = torch.maximum(val, cv_max)
            m = int(val.argmax())
            best[i, b] = float(val[m])
            arg[i][b] = cur[m].tolist()
    return best, arg


def model_errors(model: CoilMLP, x: torch.Tensor, y: torch.Tensor, batch: int = 262144):
    """Δg (N, 2) of the model on (x, y), computed in float64 on CPU."""
    m = CoilMLP()
    m.load_state_dict(model.state_dict())
    m = m.double().eval()
    with torch.no_grad():
        return torch.cat(
            [block_errors(m(xb.double()), yb.double()) for xb, yb in
             zip(x.split(batch), y.split(batch), strict=True)]
        )  # fmt: skip


def nearest_training(
    x_train: torch.Tensor, probes: torch.Tensor, w: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """For each probe, the training point nearest in ‖(w_r Δr̂, w_ϕ Δϕ)‖.
    Returns the indices and the block distances [‖Δr̂‖, ‖Δϕ‖] (P, 2)."""
    wv = np.array([w[0], w[0], w[1], w[1]])
    tree = cKDTree(x_train.double().numpy() * wv)
    _, idx = tree.query(probes.double().numpy() * wv, workers=-1)
    d = probes.double().numpy() - x_train[idx].double().numpy()
    return idx, np.stack([np.linalg.norm(d[:, :2], axis=1), np.linalg.norm(d[:, 2:], axis=1)], 1)
