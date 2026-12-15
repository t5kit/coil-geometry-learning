"""Certified error bound (Step 5): the paper's formula and measured counterparts.

    uv run python scripts/bound.py --data data/n11m \
        --models results/sn0/model.pt results/sn1e-3/model.pt --out results/bound.json

For each region S_A, S_B, S_C and each model:
- paper: eq. (14) with L_g, covering radii from eq. (15) and L_𝔤 from eq. (17);
- measured: eq. (14) with sampled Lipschitz constants and covering radii;
- observed: the largest error on fresh check points with float64 labels, and the local
  check Δg(x) ≤ Δg(x') + L [Δr̂; Δϕ] with x' the nearest training point.
Check points are saved as data/.../check_{region}.pt and reused.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from coil_geometry_learning.bound import (
    jacobian_exact,
    jacobian_mlp,
    max_block_lipschitz,
    model_errors,
    nearest_training,
    paper_covering,
    paper_L_mlp,
    paper_Lg,
    r_min,
)
from coil_geometry_learning.dataset import A_NN, REGIONS, load, sample_inputs
from coil_geometry_learning.model import load_model
from coil_geometry_learning.reduce import reduced_exact


def check_points(data: Path, region: str, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    path = data / f"check_{region}.pt"
    if path.exists():
        d = torch.load(path)
        if d["x"].shape[0] == n and d["seed"] == seed:
            return d["x"], d["y"]
    gen = torch.Generator().manual_seed(seed + list(REGIONS).index(region))
    x = sample_inputs(n, region, gen)
    y = torch.cat([reduced_exact(xb, A_NN, n=128) for xb in x.split(65536)])
    torch.save({"x": x, "y": y, "seed": seed}, path)
    return x, y


def normalized_jac(jac_fn, x_std, y_std):
    """Jacobian in standardized units: diag(1/y_std) J diag(x_std)."""
    return lambda x: jac_fn(x) * x_std[None, None, :] / y_std[None, :, None]


def sigma2(L: np.ndarray) -> float:
    return float(np.linalg.norm(L, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", default="results/bound.json")
    p.add_argument("--regions", nargs="+", default=list(REGIONS))
    p.add_argument("--n-lip", type=int, default=20000, help="sample points for Lipschitz")
    p.add_argument("--n-check", type=int, default=350_000, help="check points per region")
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()

    x_all, y_all = load(args.data, "train")
    x_std, y_std = x_all.double().std(0), y_all.double().std(0)
    del x_all, y_all
    models = {m: load_model(m) for m in args.models}
    out = {"settings": vars(args) | {"data": str(args.data)}, "regions": {}}

    for region in args.regions:
        t0 = time.perf_counter()
        gen = torch.Generator().manual_seed(args.seed)
        x_tr, y_tr = load(args.data, "train", region)
        N = x_tr.shape[0]
        xc, yc = check_points(args.data, region, args.n_check, args.seed)
        rmin = r_min(region)
        Lg_meas, Lg_arg = max_block_lipschitz(jacobian_exact, region, args.n_lip, gen)
        Lg_meas_n, _ = max_block_lipschitz(
            normalized_jac(jacobian_exact, x_std, y_std), region, args.n_lip, gen
        )
        rec = {
            "N_train": N, "r_min": rmin, "n_check": xc.shape[0],
            "paper": {"L_g": paper_Lg(A_NN, rmin).tolist(),
                      "covering": paper_covering(region, N).tolist()},
            "measured": {"L_g": Lg_meas.tolist(), "L_g_argmax": Lg_arg,
                         "L_g_normalized": Lg_meas_n.tolist(),
                         "sigma_L_g_normalized": sigma2(Lg_meas_n)},
            "models": {},
        }  # fmt: skip
        print(f"\n== {region}: N = {N:,}, r_min = {rmin:.3e} m")
        print(f"L_g paper  {np.array(rec['paper']['L_g']).round(1).tolist()}")
        print(f"L_g meas.  {Lg_meas.round(2).tolist()}  (standardized σ̄ = {sigma2(Lg_meas_n):.2f})")

        for name, model in models.items():
            err_tr = model_errors(model, x_tr, y_tr)
            err_c = model_errors(model, xc, yc)
            sup_tr = err_tr.max(0).values.numpy()
            sup_c = err_c.max(0).values.numpy()

            Lm_paper = paper_L_mlp(model)
            L_paper = np.array(rec["paper"]["L_g"]) + Lm_paper
            bound_paper = sup_tr + L_paper @ np.array(rec["paper"]["covering"])

            jm = lambda x, m=model: jacobian_mlp(m, x)  # noqa: E731
            Lm_meas, _ = max_block_lipschitz(jm, region, args.n_lip, gen)
            Lm_meas_n, _ = max_block_lipschitz(normalized_jac(jm, x_std, y_std), region,
                                               args.n_lip, gen)  # fmt: skip
            L_meas = Lg_meas + Lm_meas
            idx, dist = nearest_training(x_tr, xc, (L_meas[:, 0].max(), L_meas[:, 1].max()))
            cover = dist.max(0)
            bound_meas = sup_tr + L_meas @ cover
            local = err_tr[idx].numpy() + dist @ L_meas.T
            holds = (err_c.numpy() <= local).all(1)

            rec["models"][name] = {
                "train_sup": sup_tr.tolist(), "check_max": sup_c.tolist(),
                "check_mean": err_c.mean(0).tolist(),
                "paper": {"L_mlp": Lm_paper.tolist(), "bound": bound_paper.tolist(),
                          "sigma_L_mlp": sigma2(Lm_paper)},
                "measured": {"L_mlp": Lm_meas.tolist(), "L_mlp_normalized": Lm_meas_n.tolist(),
                             "sigma_L_mlp_normalized": sigma2(Lm_meas_n),
                             "covering": cover.tolist(), "bound": bound_meas.tolist(),
                             "local_check_fraction": float(holds.mean())},
            }  # fmt: skip
            print(f"-- {name}")
            print(f"   observed max Δg (check)  {sup_c.tolist()}   train sup {sup_tr.tolist()}")
            print(f"   paper bound              {bound_paper.tolist()}  (σ̄ L_𝔤 eq.17 = "
                  f"{sigma2(Lm_paper):.1f})")  # fmt: skip
            print(f"   measured bound           {bound_meas.tolist()}  covering {cover.tolist()}")
            print(f"   L_𝔤 meas. {Lm_meas.round(2).tolist()} (standardized σ̄ = "
                  f"{sigma2(Lm_meas_n):.2f}); local check holds for "
                  f"{holds.mean():.4%}")  # fmt: skip
        rec["sec"] = time.perf_counter() - t0
        out["regions"][region] = rec
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
