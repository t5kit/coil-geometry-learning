"""Docking simulation (Step 6): far-field, exact and learned models in the controller.

    uv run python scripts/docking.py --models results/sn0/model.pt results/sn1e-3/model.pt

The plant always uses the exact model. All controllers run in one batch (the same 30
initial states for each), so the exact plant is evaluated once per stage for all of
them. Writes results/docking.json (summaries and timing) and results/docking.pt (the
distance and error histories).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from coil_geometry_learning.docking import (
    DockingConfig,
    Result,
    random_initial_states,
    simulate,
    summarize,
)
from coil_geometry_learning.exact import coil_G
from coil_geometry_learning.farfield import farfield_G
from coil_geometry_learning.model import load_model
from coil_geometry_learning.reduce import assemble_G

A_NN = 0.3


def timing(fn, repeat: int) -> tuple[float, float]:
    fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = torch.tensor(ts)
    return float(ts.mean()), float(ts.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--n-runs", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--t-end", type=float, default=None)
    p.add_argument("--out", default="results/docking")
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = DockingConfig() if args.t_end is None else DockingConfig(t_end=args.t_end)
    a = cfg.a

    ctrls = {"far-field": lambda r, C: farfield_G(r, C), "exact": None}
    nets = {}
    for path in args.models:
        net = load_model(path).double()
        nets[path] = net
        ctrls[f"learned:{path}"] = lambda r, C, net=net: assemble_G(net, r, C, a, a_nn=A_NN)

    n = args.n_runs
    init = random_initial_states(n, cfg, torch.Generator().manual_seed(args.seed))
    names = list(ctrls)
    cache = {}

    def plant(r, C):
        G = coil_G(r, C, a)
        cache["G"] = G
        return G

    def ctrl(r, C):  # controller i acts on rows i*n:(i+1)*n
        out = []
        for i, name in enumerate(names):
            sl = slice(i * n, (i + 1) * n)
            out.append(
                coil_G(r[sl], C[sl], a) if ctrls[name] is None else ctrls[name](r[sl], C[sl])
            )
        return torch.cat(out)

    t0 = time.perf_counter()
    with torch.no_grad():
        res = simulate(init.repeat(len(names), 1), cfg, ctrl, plant, log=print)
    print(f"simulated {len(names)} controllers × {n} runs in {time.perf_counter() - t0:.0f} s")

    out = {"config": {k: v for k, v in vars(cfg).items()}, "seed": args.seed, "controllers": {}}
    hist = {}
    for i, name in enumerate(names):
        sl = slice(i * n, (i + 1) * n)
        sub = Result(t=res.t, dist=res.dist[:, sl], pos_err=res.pos_err[:, sl],
                     att_err_deg=res.att_err_deg[:, sl], amp_max=res.amp_max[:, sl],
                     wrench_err=res.wrench_err[:, sl], ctrl_time=0.0, summary={})  # fmt: skip
        s = summarize(sub, cfg)
        out["controllers"][name] = s
        hist[name] = {k: getattr(sub, k) for k in ("dist", "pos_err", "att_err_deg",
                                                    "amp_max", "wrench_err")}  # fmt: skip
        print(
            f"{name:>50}: success {s['success']}/{n}, collided {s['collided']}, "
            f"min dist {min(s['min_distance']):.4f} m, median wrench error "
            f"{s['median_wrench_err']:.2e}, saturated {s['saturated_fraction']:.2%}"
        )

    # time for one G (one pose, 9 loop pairs), CPU float64
    r = torch.tensor([[0.05, 0.32, 0.02]], dtype=torch.float64)
    C = torch.eye(3, dtype=torch.float64)
    fns = {
        "exact double integral (eq. 3 as written, n=128)": lambda: coil_G(r, C, a, n=128,
                                                                          method="double"),
        "exact closed-form inner + graded outer (n=128)": lambda: coil_G(r, C, a),
        "far-field": lambda: farfield_G(r, C),
    }  # fmt: skip
    for path, net in nets.items():
        fns[f"learned {path}"] = lambda net=net: assemble_G(net, r, C, a, a_nn=A_NN)
    out["timing_ms"] = {}
    with torch.no_grad():
        for name, fn in fns.items():
            m, s = timing(fn, 200)
            out["timing_ms"][name] = {"mean": m * 1e3, "std": s * 1e3}
            print(f"{name:>60}: {m * 1e3:8.3f} ± {s * 1e3:.3f} ms")
    out["threads"] = torch.get_num_threads()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))
    torch.save({"t": res.t, "hist": hist, "init": init}, args.out + ".pt")
    print(f"wrote {args.out}.json, {args.out}.pt")


if __name__ == "__main__":
    main()
