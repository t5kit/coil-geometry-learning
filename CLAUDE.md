# coil-geometry-learning

**Unofficial** implementation of "Certified Coil Geometry Learning for Short-Range Magnetic
Actuation and Spacecraft Docking Application" (Yuta Takahashi, Hayate Tajima,
Shin-ichiro Sakai / arXiv:2507.03806, IEEE RA-L 2026).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Magnetic actuation between satellites (electromagnetic formation flight / docking).
  Each satellite has a circular three-axis air-core coil (radius a, N_t turns)
- Far-field (dipole) model: cheap but wrong at short range (errors, sign flips, collisions)
- Exact model: Biot–Savart double circular integral. For axis pair (jv ← kw), the
  "coil geometry information" g ∈ R⁶ (eq. 3): position part ∮ g_inner × dl_j and rotation
  part ∮ R_j × (g_inner × dl_j), with g_inner(θ_j) = ∮ r × dl_k / ‖r‖³,
  r = r_{j←k} + C R_j(θ_j) − R_k(θ_k)
- Coil offset (eq. 4): [I 0; [r_off]× I] g. G_{j←k} ∈ R^{6×9} = A⁻² [g for all 9 axis
  pairs]. Force/torque u_{j←k} = μ0/(4π) G (μ_k ⊗ μ_j) (eq. 5)
- AC (sin/cos) currents and decentralized allocation without communication (eqs. 6–7)
- Learning (Sec. IV):
  - Reduce inputs from 9 to 4 by two rotations (eqs. 8–12): reference coil k in the x–y
    plane, coil j in the x⁺–z⁺ half-plane → input [r_x, r_z, ϕ_azimuth, ϕ_elevation],
    label g ∈ R⁶ (sign and rotation applied to the label, eq. 12). Only one axis pair
    (jz ← kz) is learned; the others come from the transforms
  - Other radii without retraining (Thm IV.1, eq. 13): a_inf = γ a_NN →
    g = diag(I, γI) g_NN([r/γ, ϕ])
  - Certified error bound (eqs. 14–17, Thm IV.2): training error + (L_true + L_MLP) ×
    covering radius; L_MLP from spectral norms of the layers
- Training setup (Sec. V-A): a_NN = 0.3 m; 11 million samples in three regions
  S_A, S_B, S_C (Table I: distance ranges as multiples of 2a_NN: 1.0005–1.075, 1.4–1.9,
  1.046–4.0); MLP 4 → 256 → 128 → 6 with LayerNorm and GELU; Adam; Huber (smooth L1)
  loss + spectral-norm penalty λ_sn Σ max(0, σ_max(W) − w)²; batch 131,072 (pre-training)
  and 1,024 (fine-tuning); cosine LR 1e−2 → 1e−6, then 1e−6 → 1e−9
  - Reported: λ_sn = 0: test loss 4.11e−3; λ_sn = 1e−3: test loss 5.29e−3,
    σ(L_g^SN) = 44.79 vs true σ(L_g) = 40.47 in S_A
- Docking simulation (Sec. V-B): PD control with spline references, settings from the
  paper's ref. [8]; 30 random initial states; learned model ≈ 1/1000 of the direct
  computation time (MATLAB, CPU). Hardware experiment (Sec. V-C) is out of scope
- Not specified in the paper (choose and document): quadrature for the double integral
  and how it adapts near contact, value of w and δ, the sampling inside each region,
  epochs, and the controller details from ref. [8]

## 2. Decisions
- PyTorch. The exact model is vectorized over samples and quadrature points so it runs
  batched on CPU, CUDA and MPS
- Precision: MPS has no float64. Generate validation labels in float64 on CPU (or CUDA)
  and measure the float32 error, especially near contact (distance ≈ 2a)
- Exact model, default method: the inner integral of eq. 3 is the field of loop k, in
  closed form with elliptic integrals (Ortner et al., Magnetism 2023; Bulirsch's cel);
  the outer integral uses nodes clustered where loop j comes closest to loop k. n = 128
  gives about 1e-7 relative error down to ||r|| = 1.0005 · 2a. The double integral as
  written (equally spaced nodes) is kept as a reference; it converges slowly near contact
- Training data (choices, not in the paper): Table I proportions scaled to 11 million
  (S_A 82 %, S_B 16 %, S_C 2 %) plus a test set of 1/10; distance uniform in each
  region, directions uniform on the sphere; labels g^d in float32 (MPS) from the exact
  model with n = 128. Shards with their own seeds, so interrupted runs resume
- MLP: Linear → LayerNorm → GELU per hidden layer; Huber with β = 1; the MLP input is ϕ
  (eq. 11), not the 3-vector normal of Algorithm 1; Algorithm 1, line 21 needs the sign
  of eq. 12 to map back (we apply it). Default w = 3.5. Inputs and labels standardized
  (mean 0, std 1 over the training set) as our form of W_di, W_dl in eq. 17; the loss is
  in standardized units; the statistics are buffers of the model
- Distance scaling (ours, not in the paper; `--dist-scale`): labels multiplied by
  (‖r̂‖/2a_NN)^4 (force) and ^3 (torque) before standardizing, undone in forward. Without
  it the learned G is worse than the far-field model beyond about 2 · 2a (relative error
  35 % at 0.7 m, 180 % at 1.1 m for a = 0.15 m) and docking fails; with it ≤ 5 %
- Certified bound (Step 5): the paper's eqs. 14–17 as written (L_0 pattern, heuristic
  N^(-1/4) covering radii, eq. 17 without LayerNorm), next to measured values: block
  Jacobian norms of the exact model (central differences, float64) and of the MLP over
  sampled points with a local search, covering radii from nearest training points of
  fresh check points (KD-tree), and the local check Δg(x) ≤ Δg(x') + L [Δr̂; Δϕ]. The
  measured values are estimates, not proofs; README says so
- Docking (Step 6; the paper defers the settings to its ref. [8], which we could not
  read, so these are ours): a = 0.15 m (γ = 0.5), N_t = 200, 10 kg and J = 0.15 kg m²
  each, chaser amplitude limit 10 A (whole vector scaled down), start 0.9–1.1 m within
  30° of the along-track axis, dock at 0.31 m, cubic Hermite reference over 240 s,
  PD (ω_n 0.05 / 0.1 rad/s, ζ = 1), 0.1 s control period, RK4; the plant uses the
  period-averaged exact wrench (eq. 6). Success: no collision (distance < 2a), final
  position error < 5 mm and attitude error < 1° at 300 s. 30 initial states
- Independent checks of the exact model: far-field limit at large distance, Newton's
  third law, and magpylib's force/torque for circular loops (dev dependency only)
- License: MIT

## 3. Working rules
- Ask before committing
- Everything must run for free: CPU/MPS locally; CUDA runs only on free GPU services
- Keep the paper's notation in code comments (g, G, C, R_j, μ, ϕ, γ) so the code can be
  checked against the paper

## 4. Design
```
src/coil_geometry_learning/
├── exact.py      # Biot–Savart integral → g (eq. 3), offset (eq. 4), G and u (eq. 5)
├── farfield.py   # dipole model (Sec. II-C)
├── reduce.py     # input reduction and label transforms (eqs. 8–12), radius scaling (eq. 13)
├── dataset.py    # sampling in S_A, S_B, S_C; batched label generation on GPU
├── model.py      # MLP, loss with spectral-norm penalty, training loop
├── bound.py      # Lipschitz constants and the certified bound (eqs. 14–17)
├── allocation.py # AC decentralized current allocation (eqs. 6–7)
└── docking.py    # two-satellite docking simulation
weights/          # trained weights shown in the README (distance scaling, λ_sn = 0 and 1e-3)
docs/figures/     # README figures (scripts/plot.py)
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | Exact model and far-field model | Far-field limit, Newton's third law, magpylib |
| 2 | GPU batching and timing (CPU / MPS / CUDA), float32 vs float64 near contact | Errors and speed table |
| 3 | Input reduction and radius scaling | Reduced-input labels match direct labels; eq. 13 holds |
| 4 | Dataset (S_A, S_B, S_C) and MLP training, with and without λ_sn | Test losses near the paper's |
| 5 | Certified bound | Bound ≥ observed error on held-out points |
| 6 | AC allocation and docking simulation | Far-field fails / learned model docks |
| 7 | README with results | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
uv run python scripts/bench_exact.py   # speed / accuracy tables → results/
uv run python scripts/make_dataset.py --out data/n11m
uv run python scripts/train.py --data data/n11m --out results/sn0 [--lambda-sn 1e-3]
uv run python scripts/bound.py --data data/n11m --models results/sn0/model.pt ...
uv run python scripts/docking.py --models results/sn0/model.pt ...   # 30 runs, ~25 min
uv run python scripts/plot.py      # README figures → docs/figures/
uv run python scripts/make_banner.py   # README banner and GitHub social preview → docs/
```
Colab: notebooks/colab.ipynb (results and checkpoints to Google Drive).
