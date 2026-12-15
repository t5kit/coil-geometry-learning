"""Speed and accuracy of the exact model (Step 2).

    uv run python scripts/bench_exact.py                 # CPU, plus MPS / CUDA if present
    uv run python scripts/bench_exact.py --devices cuda  # e.g. on a free GPU service

Prints Markdown tables and writes them as JSON to results/ (git-ignored).

Accuracy: random poses in the paper's regions (Table I, ||r|| as multiples of 2a):
S_A = [1.0005, 1.075], S_B = [1.4, 1.9], S_C = [1.046, 4.0]. Reference: float64 on CPU,
method "semi" with n = 512. Error per (sample, axis pair) = max |g - g_ref| / max |g_ref|
over the 6 components.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from scipy.spatial.transform import Rotation

from coil_geometry_learning.exact import g_loops

A_COIL = 0.3
REGIONS = {"S_A": (1.0005, 1.075), "S_B": (1.4, 1.9), "S_C": (1.046, 4.0)}


def poses(batch: int, lo: float, hi: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(batch, 3, generator=g, dtype=torch.float64)
    u /= u.norm(dim=1, keepdim=True)
    d = 2 * A_COIL * (lo + (hi - lo) * torch.rand(batch, 1, generator=g, dtype=torch.float64))
    C = torch.tensor(Rotation.random(batch, random_state=seed).as_matrix())
    return u * d, C


def sync(device: str):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def rate(device, dtype, batch, reps=3, **kw) -> float:
    r, C = poses(batch, 1.0005, 4.0, seed=0)
    r, C = r.to(device, dtype), C.to(device, dtype)
    g_loops(r[:32], C[:32], A_COIL, **kw)  # warm-up
    sync(device)
    t = time.perf_counter()
    for _ in range(reps):
        g_loops(r, C, A_COIL, **kw)
    sync(device)
    return batch * reps / (time.perf_counter() - t)


def rel_err(g, ref):
    return (g - ref).abs().amax(-1) / ref.abs().amax(-1)


def main():
    accel = [d for d, ok in (("mps", torch.backends.mps.is_available()),
                             ("cuda", torch.cuda.is_available())) if ok]  # fmt: skip
    p = argparse.ArgumentParser()
    p.add_argument("--devices", nargs="+", default=["cpu", *accel])
    p.add_argument("--batch", type=int, default=4096, help="samples per timing run")
    p.add_argument("--acc-batch", type=int, default=1024, help="samples per region")
    p.add_argument("--out", default="results/bench_exact.json")
    args = p.parse_args()

    configs = []
    for dev in args.devices:
        dtypes = [torch.float32] if dev == "mps" else [torch.float64, torch.float32]
        configs += [(dev, dt) for dt in dtypes]

    speed = []
    print("## Speed (samples/s, all 9 axis pairs)\n")
    print("| device | dtype | semi n=64 | semi n=128 | semi n=256 | double n=64 |")
    print("|---|---|---|---|---|---|")
    for dev, dt in configs:
        row = {"device": dev, "dtype": str(dt).removeprefix("torch.")}
        for n in (64, 128, 256):
            row[f"semi_n{n}"] = rate(dev, dt, args.batch, n=n)
        row["double_n64"] = rate(dev, dt, max(args.batch // 16, 32), n=64, method="double")
        speed.append(row)
        vals = " | ".join(f"{row[k]:,.0f}" for k in ("semi_n64", "semi_n128", "semi_n256",
                                                     "double_n64"))  # fmt: skip
        print(f"| {dev} | {row['dtype']} | {vals} |", flush=True)

    accuracy = []
    print("\n## Error vs float64 semi n=512 (max / median over samples and axis pairs)\n")
    print("| region | case | max | median |")
    print("|---|---|---|---|")
    for i, (name, (lo, hi)) in enumerate(REGIONS.items()):
        r, C = poses(args.acc_batch, lo, hi, seed=100 + i)
        ref = g_loops(r, C, A_COIL, n=512)
        cases = [(f"cpu float64 n={n}", "cpu", torch.float64, n) for n in (64, 128, 256)]
        cases += [(f"{dev} float32 n=128", dev, torch.float32, 128)
                  for dev in args.devices]  # fmt: skip
        for label, dev, dt, n in cases:
            g = g_loops(r.to(dev, dt), C.to(dev, dt), A_COIL, n=n).cpu().double()
            e = rel_err(g, ref)
            accuracy.append({"region": name, "case": label, "max": e.max().item(),
                             "median": e.median().item()})  # fmt: skip
            print(f"| {name} | {label} | {e.max():.1e} | {e.median():.1e} |", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cuda_name = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    meta = {"torch": torch.__version__, "machine": platform.machine(), "cuda_device": cuda_name}
    report = {"meta": meta, "speed": speed, "accuracy": accuracy}
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
