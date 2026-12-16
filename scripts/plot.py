"""Figures for the README (Step 7).

    uv run python scripts/plot.py --scaled weights/cgl_ds_sn0.pt \
        --unscaled results/norm_sn0_e300/model.pt --docking results/docking.pt

1. docs/figures/g_error.png: median relative error ‖G − G_exact‖_F / ‖G_exact‖_F against
   the distance between coil centers, for the docking coils (a = 0.15 m, γ = 0.5),
   random directions and attitudes. The exact model is the reference.
2. docs/figures/docking.png: distance between the satellites over time, 30 runs per
   controller, from scripts/docking.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from coil_geometry_learning.exact import coil_G  # noqa: E402
from coil_geometry_learning.farfield import farfield_G  # noqa: E402
from coil_geometry_learning.model import load_model  # noqa: E402
from coil_geometry_learning.reduce import assemble_G  # noqa: E402

A = 0.15
A_NN = 0.3
# Reference categorical slots 1–3 (validated all-pairs) and neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)


def rel_error(G, G_ex):
    return (torch.linalg.matrix_norm(G - G_ex) / torch.linalg.matrix_norm(G_ex)).median()


def g_error(models: dict, n_dist: int, n_pose: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    dists = torch.linspace(0.31, 1.2, n_dist, dtype=torch.float64)
    out = {name: [] for name in ["far-field", *models]}
    for i, d in enumerate(dists):
        u = torch.randn(n_pose, 3, generator=gen, dtype=torch.float64)
        r = d * u / u.norm(dim=1, keepdim=True)
        C = torch.from_numpy(Rotation.random(n_pose, random_state=seed + i).as_matrix())
        G_ex = coil_G(r, C, A)
        out["far-field"].append(rel_error(farfield_G(r, C), G_ex))
        for name, net in models.items():
            with torch.no_grad():
                out[name].append(rel_error(assemble_G(net, r, C, A, a_nn=A_NN), G_ex))
    return dists, {k: torch.stack(v) for k, v in out.items()}


def plot_g_error(dists, errs, path: Path):
    colors = {
        "far-field": BLUE,
        "learned, no distance scaling": ORANGE,
        "learned, distance scaling": AQUA,
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    style(ax)
    for name, e in errs.items():
        ax.plot(dists, 100 * e, color=colors.get(name, INK2), lw=2, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("distance between coil centers [m]  (a = 0.15 m, contact at 0.30 m)", color=INK)
    ax.set_ylabel("median relative error of G [%]", color=INK)
    ax.set_title("Error of G against the exact model", color=INK, loc="left")
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_docking(hist_path: Path, panels: dict, a: float, path: Path):
    d = torch.load(hist_path, weights_only=False)
    t, hist = d["t"], d["hist"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2), dpi=150, sharey=True)
    for ax, (key, (title, color)) in zip(axes, panels.items(), strict=True):
        style(ax)
        dist = hist[key]["dist"]
        ax.plot(t, dist, color=color, lw=1, alpha=0.6)
        ax.axhline(2 * a, color=INK, lw=1, ls="--")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("time [s]", color=INK)
    axes[0].set_ylabel("distance between centers [m]", color=INK)
    axes[-1].text(t[0], 2 * a - 0.08, "contact (2a)", color=INK, fontsize=8, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scaled", default="weights/cgl_ds_sn0.pt")
    p.add_argument("--unscaled", default=None)
    p.add_argument("--docking", default="results/docking.pt")
    p.add_argument("--docking-scaled", default="learned:weights/cgl_ds_sn0.pt")
    p.add_argument("--docking-unscaled", default="learned:results/norm_sn0_e300/model.pt")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--n-dist", type=int, default=25)
    p.add_argument("--n-pose", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    models = {}
    if args.unscaled:
        models["learned, no distance scaling"] = load_model(args.unscaled).double()
    models["learned, distance scaling"] = load_model(args.scaled).double()
    dists, errs = g_error(models, args.n_dist, args.n_pose, args.seed)
    for i, dd in enumerate(dists):
        print(f"{dd:.3f} m  " + "  ".join(f"{k}: {100 * v[i]:.2f}%" for k, v in errs.items()))
    plot_g_error(dists, errs, out / "g_error.png")

    if Path(args.docking).exists():
        panels = {
            "far-field": ("far-field model", BLUE),
            args.docking_unscaled: ("learned, no distance scaling", ORANGE),
            args.docking_scaled: ("learned, distance scaling", AQUA),
            "exact": ("exact model", INK2),
        }
        hist = torch.load(args.docking, weights_only=False)["hist"]
        panels = {k: v for k, v in panels.items() if k in hist}
        plot_docking(Path(args.docking), panels, A, out / "docking.png")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
