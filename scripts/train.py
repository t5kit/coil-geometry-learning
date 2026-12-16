"""Train the MLP (Step 4).

    uv run python scripts/train.py --data data/n11m --out results/sn0
    uv run python scripts/train.py --data data/n11m --out results/sn1e-3 --lambda-sn 1e-3

Re-running the same command resumes from results/.../checkpoint.pt.
"""

from __future__ import annotations

import argparse

from make_dataset import default_device

from coil_geometry_learning.dataset import load
from coil_geometry_learning.model import TrainConfig, train


def main():
    d = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=default_device())
    p.add_argument("--lambda-sn", type=float, default=d.lambda_sn)
    p.add_argument("--w", type=float, default=d.w)
    p.add_argument("--epochs-pre", type=int, default=d.epochs_pre)
    p.add_argument("--epochs-fine", type=int, default=d.epochs_fine)
    p.add_argument("--batch-pre", type=int, default=d.batch_pre)
    p.add_argument("--batch-fine", type=int, default=d.batch_fine)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-normalize", action="store_true", help="train on raw values")
    p.add_argument(
        "--dist-scale",
        action="store_true",
        help="scale labels by (|r|/2a_NN)^4 (force), ^3 (torque) before training",
    )
    p.add_argument("--max-epochs", type=int, default=None, help="stop after this many epochs")
    args = p.parse_args()
    cfg = TrainConfig(lambda_sn=args.lambda_sn, w=args.w, epochs_pre=args.epochs_pre,
                      epochs_fine=args.epochs_fine, batch_pre=args.batch_pre,
                      batch_fine=args.batch_fine, seed=args.seed,
                      normalize=not args.no_normalize,
                      dist_scale=args.dist_scale)  # fmt: skip
    x, y = load(args.data, "train")
    xt, yt = load(args.data, "test")
    print(f"train {x.shape[0]:,} / test {xt.shape[0]:,} samples on {args.device}")
    train(x, y, xt, yt, cfg, args.out, device=args.device, max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
