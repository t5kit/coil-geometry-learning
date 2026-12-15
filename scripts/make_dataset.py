"""Make the training and test data (Step 4).

    uv run python scripts/make_dataset.py --out data/n11m              # 11 million + test
    uv run python scripts/make_dataset.py --out data/small --n 100000  # quick trial

Interrupted runs resume: existing shards are skipped.
"""

from __future__ import annotations

import argparse

import torch

from coil_geometry_learning.dataset import generate


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=11_000_000, help="training samples")
    p.add_argument("--n-test", type=int, default=None, help="test samples (default n/10)")
    p.add_argument("--shard", type=int, default=1_000_000)
    p.add_argument("--device", default=default_device())
    p.add_argument("--float64", action="store_true", help="labels in float64 (not on MPS)")
    p.add_argument("--n-quad", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    dtype = torch.float64 if args.float64 else torch.float32
    n_test = args.n_test if args.n_test is not None else args.n // 10
    for split, n in (("train", args.n), ("test", n_test)):
        generate(args.out, n, split=split, shard_size=args.shard, device=args.device,
                 dtype=dtype, n_quad=args.n_quad, seed=args.seed)  # fmt: skip


if __name__ == "__main__":
    main()
