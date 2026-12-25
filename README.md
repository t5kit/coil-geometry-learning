![coil-geometry-learning: field lines of two coaxial coils and two three-axis coils](docs/figures/banner.png)

# coil-geometry-learning

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t5kit/coil-geometry-learning/blob/main/notebooks/colab.ipynb)

Unofficial PyTorch implementation of

> Yuta Takahashi, Hayate Tajima, Shin-ichiro Sakai.
> *Certified Coil Geometry Learning for Short-Range Magnetic Actuation and Spacecraft
> Docking Application.* IEEE Robotics and Automation Letters, 2026.
> doi:10.1109/LRA.2026.3685510. arXiv:2507.03806.

This project is not affiliated with the authors. The paper lists an official repository,
[stateofyuta-y-cl/CGL](https://github.com/stateofyuta-y-cl/CGL); once official code is
available there, prefer it.

## What is here

| Part of the paper | Status | Code |
|---|---|---|
| Exact coil-to-coil model, Biot–Savart (eqs. 3–5) | done, batched on CPU / CUDA / MPS | `exact.py` |
| Far-field (dipole) model (Sec. II-C) | done | `farfield.py` |
| Input reduction 9 → 4 and radius scaling (eqs. 8–13) | done | `reduce.py` |
| Training data in S_A, S_B, S_C (Table I), 11 million samples | done | `dataset.py` |
| MLP with spectral-norm penalty (Sec. IV, V-A) | done | `model.py` |
| Certified error bound (eqs. 14–17, Thm IV.2) | done, see the caveats below | `bound.py` |
| AC decentralized allocation (eqs. 6–7) | done | `allocation.py` |
| Docking simulation, 30 initial states (Sec. V-B) | done, with our own settings | `docking.py` |
| Hardware experiment (Sec. V-C) | out of scope | ― |

Trained weights (about 150 KB each) are in [`weights/`](weights/): `cgl_ds_sn0.pt`
(λ_sn = 0) and `cgl_ds_sn1e-3.pt` (λ_sn = 1e-3, w = 3.5), both with the distance
scaling described below. Load them with `coil_geometry_learning.model.load_model`.

## Results

### Docking with the learned model

![Distance between the satellites in 30 docking runs per controller](docs/figures/docking.png)

30 random initial states, the same for every controller. The plant is always the exact
model; only the model inside the controller changes. Success means no collision
(distance < 2a) and, at 300 s, a position error < 5 mm and an attitude error < 1°.

| Model in the controller | Success | Collisions |
|---|---|---|
| far-field (dipole) | 4 / 30 | 17 |
| exact | 30 / 30 | 0 |
| learned, distance scaling, λ_sn = 0 | **30 / 30** | 0 |
| learned, distance scaling, λ_sn = 1e-3 | **28 / 30** | 0 |
| learned, no distance scaling, λ_sn = 0 | 10 / 30 | 0 |
| learned, no distance scaling, λ_sn = 1e-3 | 15 / 30 | 3 |

The two misses with λ_sn = 1e-3 ended 6.6 mm and 5.1 mm from the docking point, just
outside the 5 mm tolerance (the PD controller has no integral term). The simulation has
no contact model, so after a collision the bodies pass through each other; that is why
some far-field runs fly apart in the figure.

**The learned results vary between training runs.** A second pair of models, trained on
Colab (T4 GPU) with 200 + 5 epochs instead of 300 + 2, gave on the same 30 initial
states:

| Learned model, second training run | Success | Collisions | Failed runs |
|---|---|---|---|
| distance scaling, λ_sn = 0 | 26 / 30 | 0 | final error 6.1–9.6 mm (one also 1.5° in attitude) |
| distance scaling, λ_sn = 1e-3 | 29 / 30 | 1 | came within 0.290 m (contact at 0.300 m), final error 12.7 mm |

So the learned controller docks or nearly docks in every run, but a few runs miss the
5 mm tolerance, and one came 1 cm closer than contact. The far-field and exact results
were identical in both runs.

This matches the paper qualitatively: the far-field model collides, the learned model
docks. The settings are ours (see [Differences from the paper](#differences-from-the-paper)).

### Accuracy of the learned G

![Median relative error of G against distance](docs/figures/g_error.png)

Docking coils (a = 0.15 m, used through eq. 13 with γ = 0.5), random directions and
attitudes, 400 poses per distance. Without distance scaling, the learned model is worse
than the far-field model beyond about 0.6 m, and docking from 1 m fails. With distance
scaling the error stays at 1–4 % up to 1.1 m. Beyond about 1.15 m (3.8 · 2a) the
far-field model is better, which a controller could use by switching models.

### Training

| | Paper | Ours |
|---|---|---|
| Test loss, λ_sn = 0 | 4.11e-3 | 1.03e-4 |
| Test loss, λ_sn = 1e-3 | 5.29e-3 | 9.97e-5 |
| Product of the spectral norms, λ_sn = 1e-3 | 44.79 | 43.1 |

Our test losses are about 40 times smaller than the paper's. We could not find the
reason: input/output standardization (which we use, as W_di and W_dl in eq. 17) does not
explain it, and the loss definitions or data may differ. Do not read this as "better than
the paper".

### Exact model

| | Value |
|---|---|
| Relative error of the default method, float64, n = 128, down to ‖r‖ = 1.0005 · 2a | ≤ 8e-8 |
| float32 error near contact (S_A, n = 128; CPU, MPS and CUDA) | ≤ 3e-5 |

Speed of the default method (n = 128), poses per second, each with all 9 axis pairs
(`scripts/bench_exact.py`):

| Device | float64 | float32 |
|---|---|---|
| CPU | 2,500 | 3,700 |
| Apple Silicon GPU (MPS) | ― (no float64) | 10,900 |
| NVIDIA T4 (Colab, CUDA) | 4,900 | 16,500 |

The 11 million training labels need only one axis pair each, and take a few minutes on
the MPS GPU. The double integral as written runs faster on CUDA (34,000 poses/s in
float32 with n = 64), but with equally spaced nodes it converges slowly near contact,
so it is kept only as a reference.

### Speed in the controller

One pose (the full G ∈ R^{6×9}), CPU, float64:

| Model | Time |
|---|---|
| exact, double integral as written (n = 128) | 2.2 ms |
| exact, default method (closed-form inner integral) | 2.4 ms |
| far-field | 0.29 ms |
| learned | 0.29 ms |

The learned model is about 8 times faster than our exact model. The paper's "about
1/1000" compares with a MATLAB implementation; our exact model is already vectorized, so
the gap is smaller.

### Certified bound

Maximum error of the position part of g (a_NN = 0.3 m) for the λ_sn = 1e-3 model, on
350,000 fresh points per region:

| Region | Bound, paper formula (eqs. 14–17) | Bound, measured constants | Observed max error |
|---|---|---|---|
| S_A (near contact) | 4.2e9 | 1.8e4 | 63 |
| S_B | 34 | 2.3 | 0.12 |
| S_C (far) | 3.0e4 | 230 | 0.44 |

The bounds hold everywhere, but only S_B gives a useful number.

- The paper's L_0 = 2(2πa)²/r_min³ is huge in S_A, where r_min = 0.3 mm.
- The Lipschitz constant of the exact model, measured with finite differences, keeps
  growing as we sample closer to contact; we could not reproduce σ(L_g) = 40.47.
- The paper's covering radii (∝ N^(-1/4)) assume optimally placed points. The measured
  covering radii of the random training set are about 10 times larger in S_A.
- The "measured constants" column uses sampled Jacobians and nearest-neighbor distances:
  an estimate, not a proof. A point-wise check, Δg(x) ≤ Δg(x′) + L ‖x − x′‖ with x′ the
  nearest training point, held at 100 % of the check points.

## Differences from the paper

Things the paper does not specify, or that we changed:

- **Distance scaling (ours).** Labels are multiplied by (‖r̂‖ / 2a_NN)⁴ (force) and
  (‖r̂‖ / 2a_NN)³ (torque) before standardization, and divided back in the forward pass.
  Without it the learned model is not accurate enough far from contact (see the figure).
  Training flag `--dist-scale`. The eq. 17 bound does not cover this nonlinear output
  map; we report it as written.
- **Exact model.** The inner integral of eq. 3 is the field of a loop in closed form
  (elliptic integrals, Ortner et al., Magnetism 2023); the outer integral uses nodes
  clustered where the loops come closest. The double integral as written is kept as a
  reference.
- **Training data.** Table I proportions scaled to 11 million samples (S_A 82 %, S_B
  16 %, S_C 2 %), distance uniform in each region, directions uniform on the sphere.
  Huber loss with β = 1, w = 3.5, 300 + 2 epochs.
- **Algorithm 1, line 21** needs the sign of eq. 12 to map back; we apply it. In eq. 3
  we use C R_j for the torque arm (the frame of coil k).
- **Docking settings.** The paper defers them to its ref. [8] (IAC 2023), which we could
  not read. Ours: N_t = 200 turns, 10 kg and 0.15 kg m² per satellite, chaser current
  limit 10 A, start 0.9–1.1 m within 30° of the along-track axis, docking at 0.31 m,
  cubic Hermite reference over 240 s, PD (ω_n = 0.05 / 0.1 rad/s, ζ = 1), Hill–Clohessy–
  Wiltshire dynamics, 0.1 s control period, RK4. The target uses reaction wheels and
  the target coil currents of Assumption 3; the plant uses the period-averaged exact
  wrench (eq. 6).

## Usage

```
uv sync
uv run pytest -q
```

Run the docking simulation with the included weights (about 25 minutes on CPU for
30 runs; `--n-runs 3` for a quick look):

```
uv run python scripts/docking.py --models weights/cgl_ds_sn0.pt weights/cgl_ds_sn1e-3.pt
```

Full pipeline:

```
uv run python scripts/bench_exact.py                       # speed / accuracy of the exact model
uv run python scripts/make_dataset.py --out data/n11m      # 11 million samples + test set
uv run python scripts/train.py --data data/n11m --out results/ds_sn0 \
    --dist-scale --epochs-pre 300 --epochs-fine 2 [--lambda-sn 1e-3]
uv run python scripts/bound.py --data data/n11m --models results/ds_sn0/model.pt
uv run python scripts/docking.py --models results/ds_sn0/model.pt
uv run python scripts/plot.py                              # figures in docs/figures/
```

`--device` selects `cpu`, `cuda` or `mps`. MPS has no float64; labels are generated in
float32 there, which is accurate enough (table above).

On Google Colab, [notebooks/colab.ipynb](notebooks/colab.ipynb) runs the same steps on
a free GPU and saves results to Google Drive.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{takahashi2026certified,
  title   = {Certified Coil Geometry Learning for Short-Range Magnetic Actuation and
             Spacecraft Docking Application},
  author  = {Takahashi, Yuta and Tajima, Hayate and Sakai, Shin-ichiro},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3685510}
}
```

## License

MIT
