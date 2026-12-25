"""Banner for the README and social preview image for GitHub.

    uv run python scripts/make_banner.py

Background: field lines of two coaxial loops (the docking geometry, axis horizontal),
computed with the closed-form loop field of exact.py. On top: the two three-axis coils
drawn as wireframes. Writes docs/figures/banner.png (1280 × 320, at 2×) and
docs/social-preview.png (1280 × 640; upload it in the repository's Settings → Social
preview, which has no API).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from coil_geometry_learning.exact import loop_field_integral  # noqa: E402

BG = "#0f1724"
INK, INK2 = "#efefef", "#9c9c9c"
COIL_K, COIL_J = "#338ced", "#e76624"  # dark-mode categorical slots 1 and 2
FIELD = LinearSegmentedColormap.from_list("field", ["#1c2a3d", "#3d5a80", "#9fc3e6"])
A = 1.0  # loop radius (drawing units)


def field_xz(X, Z, centers, signs):
    """Field in the x–z plane of loops with axis x at (cx, 0, 0); returns (Bx, Bz)."""
    Bx = np.zeros_like(X)
    Bz = np.zeros_like(X)
    for cx, s in zip(centers, signs, strict=True):
        # loop frame: its axis (x here) is the local z
        p = torch.from_numpy(np.stack([Z, np.zeros_like(X), X - cx], -1))
        b = loop_field_integral(p, A).numpy()
        Bx += s * b[..., 2]
        Bz += s * b[..., 0]
    return Bx, Bz


def rot(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Rz


def draw_coil(ax, center, att, view, color, lw):
    """Three orthogonal loops of radius A, attitude att, seen through view (orthographic)."""
    t = np.linspace(0, 2 * np.pi, 200)
    c, s, o = np.cos(t), np.sin(t), np.zeros_like(t)
    for loop in (np.stack([c, s, o]), np.stack([o, c, s]), np.stack([s, o, c])):
        p = view @ (att @ (A * loop))
        depth = p[1]
        # back half fainter, so the wireframe reads as 3D
        for front in (False, True):
            m = (depth < 0) if front else (depth >= 0)
            seg = np.where(m, 1.0, np.nan)
            ax.plot(
                center[0] + p[0] * seg,
                center[1] + p[2] * seg,
                color=color,
                lw=lw if front else lw * 0.6,
                alpha=1.0 if front else 0.35,
                solid_capstyle="round",
            )


def picture(ax, xlim, zlim, gap, fade_left=None, fade_top=None, density=(2.0, 1.0)):
    """Field lines and the two coils; coil k at x = 0, coil j at x = gap.

    The axes must have the same aspect as xlim/zlim. fade_left / fade_top: the field fades
    into the background left of x = fade_left[1] (fully hidden at fade_left[0]) or above
    z = fade_top[1], so text can sit on it.
    """
    x = np.linspace(*xlim, 800)
    z = np.linspace(*zlim, 300)
    X, Z = np.meshgrid(x, z)
    Bx, Bz = field_xz(X, Z, [0.0, gap], [1.0, 1.0])
    lm = np.log(np.hypot(Bx, Bz) + 1e-12)
    ax.streamplot(
        x,
        z,
        Bx,
        Bz,
        color=lm,
        cmap=FIELD,
        density=density,
        linewidth=0.7,
        arrowsize=0,
        broken_streamlines=False,
        zorder=1,
        norm=matplotlib.colors.Normalize(np.percentile(lm, 2), np.percentile(lm, 97)),
    )
    alpha = np.zeros_like(X)
    if fade_left:
        alpha = np.maximum(alpha, np.clip((fade_left[1] - X) / (fade_left[1] - fade_left[0]), 0, 1))
    if fade_top:
        alpha = np.maximum(alpha, np.clip((Z - fade_top[1]) / (fade_top[0] - fade_top[1]), 0, 1))
    edge = 0.12 * (zlim[1] - zlim[0])  # soft top and bottom edges
    alpha = np.maximum(alpha, np.clip((np.abs(Z) - (zlim[1] - edge)) / edge, 0, 1))
    rgba = np.zeros((*X.shape, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb(BG)
    rgba[..., 3] = alpha**1.5
    ax.imshow(
        rgba,
        extent=(*xlim, *zlim),
        origin="lower",
        zorder=2,
        aspect="auto",
        interpolation="bilinear",
    )
    view = rot(math.radians(-28), math.radians(18))
    draw_coil(ax, (0.0, 0.0), rot(math.radians(90), 0), view, COIL_K, 2.2)
    draw_coil(ax, (gap, 0.0), rot(math.radians(78), math.radians(12)), view, COIL_J, 2.2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.axis("off")


def banner(path: Path):
    fig = plt.figure(figsize=(12.8, 3.2), dpi=150, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    # aspect 4:1 -> 13.6 × 3.4 drawing units
    picture(ax, (-8.6, 5.0), (-1.7, 1.7), 3.2, fade_left=(-4.2, -1.6))
    fig.text(
        0.045,
        0.60,
        "coil-geometry-learning",
        color=INK,
        fontsize=30,
        fontweight="bold",
        family="DejaVu Sans",
        va="center",
        zorder=5,
    )
    fig.text(
        0.045,
        0.40,
        "Unofficial PyTorch implementation of\nCertified Coil Geometry Learning (arXiv:2507.03806)",
        color=INK2,
        fontsize=13,
        family="DejaVu Sans",
        va="center",
        linespacing=1.4,
        zorder=5,
    )
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def social(path: Path):
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    # aspect 2:1 -> 10.4 × 5.2 drawing units, coils in the lower part
    picture(ax, (-3.6, 6.8), (-1.9, 3.3), 3.2, fade_top=(1.75, 1.2), density=(2.0, 1.4))
    fig.text(
        0.06,
        0.86,
        "coil-geometry-learning",
        color=INK,
        fontsize=46,
        fontweight="bold",
        family="DejaVu Sans",
        va="center",
        zorder=5,
    )
    fig.text(
        0.06,
        0.74,
        "Unofficial PyTorch implementation of Certified Coil Geometry "
        "Learning (arXiv:2507.03806)\nGPU-batched exact Biot–Savart model · learned "
        "model with error bound · docking simulation",
        color=INK2,
        fontsize=17,
        family="DejaVu Sans",
        va="center",
        linespacing=1.5,
        zorder=5,
    )
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs")
    args = p.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    banner(out / "figures" / "banner.png")
    social(out / "social-preview.png")
    print(f"wrote {out}/figures/banner.png, {out}/social-preview.png")


if __name__ == "__main__":
    main()
