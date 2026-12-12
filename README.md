# coil-geometry-learning

Unofficial PyTorch implementation of

> Yuta Takahashi, Hayate Tajima, Shin-ichiro Sakai.
> *Certified Coil Geometry Learning for Short-Range Magnetic Actuation and Spacecraft
> Docking Application.* IEEE Robotics and Automation Letters, 2026.
> doi:10.1109/LRA.2026.3685510. arXiv:2507.03806.

This project is not affiliated with the authors. The paper lists an official repository,
[stateofyuta-y-cl/CGL](https://github.com/stateofyuta-y-cl/CGL); once official code is
available there, prefer it.

**Status: work in progress.** Nothing here is validated yet.

## Goal

- Exact coil-to-coil interaction (Biot–Savart double circular integral) for circular
  three-axis coils, **batched on the GPU** (CUDA and Apple Silicon MPS), to generate
  training labels at scale.
- The paper's learned model: dimension reduction of the inputs to 4 variables, an MLP
  with spectral-norm regularization, reuse for other coil radii without retraining, and
  the certified error bound.
- Comparison with the far-field (dipole) model, and a two-satellite docking simulation.

## Install

```
uv sync
uv run pytest -q
```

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
