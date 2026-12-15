"""Training data in the regions S_A, S_B, S_C (Sec. V-A, Table I).

Inputs are the reduced inputs x = [r̂_1, r̂_2, ϕ_1, ϕ_2] of ``reduce.py`` for the pair
(jz <- kz), labels are g^d ∈ R^6 from the exact model (``reduce.reduced_exact``), for loop
radius a_NN = 0.3 m.

Sampling (not specified in the paper; our choice):
- distance ||r̂|| uniform in [lo, hi] · 2 a_NN of the region (Table I);
- direction of r uniform on the sphere, then reduced: r̂_2 = ||r̂|| |cos β| with cos β
  uniform in [-1, 1], r̂_1 = ||r̂|| sin β ≥ 0;
- normal n_jz uniform on the sphere: ϕ_1 uniform in [-π, π), cos ϕ_2 uniform in [-1, 1].

The paper gives 11 million samples in the text and N = 1e9, 2e8, 2.5e7 for S_A, S_B, S_C
in Table I. We keep the Table I proportions and scale the total (default 11 million).

Data are written as shards ``{split}_{region}_{index:04d}.pt`` (float32 x and y). Each
shard has its own seed, so shards can be made in any order, and existing shards are
skipped: an interrupted run (e.g. a Colab disconnect) resumes where it stopped.
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path

import torch

from .reduce import reduced_exact

A_NN = 0.3
# Table I: (lower, upper) bound of ||r|| in units of 2 a_NN, and the sample count N.
REGIONS = {
    "S_A": (1.0005, 1.075, 1.0e9),
    "S_B": (1.4, 1.9, 2.0e8),
    "S_C": (1.046, 4.0, 2.5e7),
}


def region_counts(n_total: int) -> dict[str, int]:
    """Split n_total over the regions in the proportions of Table I."""
    total_N = sum(N for _, _, N in REGIONS.values())
    counts = {k: int(round(n_total * N / total_N)) for k, (_, _, N) in REGIONS.items()}
    counts["S_A"] += n_total - sum(counts.values())
    return counts


def sample_inputs(n: int, region: str, generator: torch.Generator, a: float = A_NN) -> torch.Tensor:
    """n reduced inputs in a region, float64 on CPU, shape (n, 4)."""
    lo, hi, _ = REGIONS[region]

    def u():
        return torch.rand(n, generator=generator, dtype=torch.float64)

    d = 2 * a * (lo + (hi - lo) * u())
    cos_b = u()  # |cos β|, uniform in [0, 1] when cos β is uniform in [-1, 1]
    r1 = d * torch.sqrt(1 - cos_b**2)
    r2 = d * cos_b
    phi1 = (2 * u() - 1) * math.pi
    phi2 = torch.arccos(2 * u() - 1)
    return torch.stack([r1, r2, phi1, phi2], dim=-1)


def shard_seed(base_seed: int, split: str, region: str, index: int) -> int:
    return zlib.crc32(f"{base_seed}/{split}/{region}/{index}".encode())


def generate(
    out_dir: str | Path,
    n_total: int,
    split: str = "train",
    shard_size: int = 1_000_000,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    n_quad: int = 128,
    seed: int = 0,
    a: float = A_NN,
    verbose: bool = True,
) -> list[Path]:
    """Make (or complete) the shards of one split. Returns the shard paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for region, count in region_counts(n_total).items():
        for i, start in enumerate(range(0, count, shard_size)):
            path = out_dir / f"{split}_{region}_{i:04d}.pt"
            paths.append(path)
            if path.exists():
                continue
            n = min(shard_size, count - start)
            gen = torch.Generator().manual_seed(shard_seed(seed, split, region, i))
            x = sample_inputs(n, region, gen, a)
            y = reduced_exact(x.to(device, dtype), a, n=n_quad).cpu()
            if not torch.isfinite(y).all():
                raise RuntimeError(f"non-finite labels in {path.name}")
            tmp = path.with_suffix(".tmp")
            torch.save({"x": x.float(), "y": y.float(), "region": region, "a": a}, tmp)
            tmp.replace(path)
            if verbose:
                print(f"wrote {path.name} ({n} samples)", flush=True)
    return paths


def load(
    data_dir: str | Path, split: str = "train", region: str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate the shards of a split (of one region, if given): x (N, 4), y (N, 6)."""
    paths = sorted(Path(data_dir).glob(f"{split}_{region or 'S_*'}_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no {split} shards ({region or 'all regions'}) in {data_dir}")
    parts = [torch.load(p) for p in paths]
    return torch.cat([p["x"] for p in parts]), torch.cat([p["y"] for p in parts])
