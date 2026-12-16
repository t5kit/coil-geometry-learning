"""MLP for the reduced coil geometry information, loss, and training (Sec. IV-C, V-A).

- MLP 4 → 256 → 128 → 6 with LayerNorm and GELU (Linear → LayerNorm → GELU per hidden
  layer; the order is our choice).
- Input and output normalization (the paper's W_di, W_dl in eq. 17; their form is not
  given): each input and each label component is standardized to mean 0 and standard
  deviation 1 with the statistics of the training set. The statistics are buffers of the
  model, so ``model(x)`` takes raw inputs and returns raw g^d. ``normalize=False`` keeps
  the raw values (identity W_di, W_dl).
- Distance scaling (ours, optional, ``dist_scale``): before the standardization the
  label is multiplied by (‖r̂‖ / 2a_NN)^p with p = 4 for the force part and p = 3 for the
  torque part, the far-field decay of g. Without it the labels in S_C are tiny and the
  relative error there is large (median about 35 %). The scaling is undone in
  ``forward``, so ``model(x)`` still returns g^d. Eq. (17) does not cover this output map.
- Loss: Huber (smooth L1, β = 1) on the normalized labels, plus the spectral-norm penalty
  λ_sn Σ_l max(0, σ_max(W_l) − w)^2 over the three weight matrices.
- Two phases (Sec. V-A): pre-training with batch 131,072 and a cosine learning rate
  1e-2 → 1e-6, then fine-tuning with batch 1,024 and 1e-6 → 1e-9. Adam.
  The numbers of epochs and w are not given in the paper; they are arguments here.

Training state is saved after every epoch, and ``train`` resumes from it, so a run that
is interrupted (e.g. a Colab disconnect) continues where it stopped.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class CoilMLP(nn.Module):
    def __init__(self, sizes: tuple[int, ...] = (4, 256, 128, 6)):
        super().__init__()
        layers: list[nn.Module] = []
        for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            layers.append(nn.Linear(m, n))
            if i < len(sizes) - 2:
                layers += [nn.LayerNorm(n), nn.GELU()]
        self.net = nn.Sequential(*layers)
        # x_n = (x − x_mean) / x_std, g = y_std ⊙ net(x_n) + y_mean (W_di, W_dl of eq. 17)
        self.register_buffer("x_mean", torch.zeros(sizes[0]))
        self.register_buffer("x_std", torch.ones(sizes[0]))
        self.register_buffer("y_mean", torch.zeros(sizes[-1]))
        self.register_buffer("y_std", torch.ones(sizes[-1]))
        # label ⊙ (‖r̂‖ / r_ref)^scale_pow before standardizing (zeros: no scaling)
        self.register_buffer("scale_pow", torch.zeros(sizes[-1]))
        self.register_buffer("r_ref", torch.tensor(1.0))

    def set_distance_scaling(self, r_ref: float = 0.6, p_pos: float = 4.0, p_rot: float = 3.0):
        """Scale labels by (‖r̂‖ / r_ref)^p (r_ref = 2 a_NN). Call before set_normalization."""
        self.r_ref.fill_(r_ref)
        self.scale_pow.copy_(torch.tensor([p_pos] * 3 + [p_rot] * 3))

    def label_scale(self, x: torch.Tensor) -> torch.Tensor:
        rho = x[:, :2].norm(dim=-1, keepdim=True) / self.r_ref
        return rho ** self.scale_pow.to(rho)

    def set_normalization(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Standardize with the statistics of the training set x (N, 4), y (N, 6)."""
        y = y * self.label_scale(x)
        for name, t in [("x", x), ("y", y)]:
            t = t.double()
            getattr(self, f"{name}_mean").copy_(t.mean(0))
            getattr(self, f"{name}_std").copy_(t.std(0))

    def normalize_y(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (y * self.label_scale(x) - self.y_mean) / self.y_std

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Network output in normalized label units (what the loss sees)."""
        return self.net((x - self.x_mean) / self.x_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.forward_normalized(x) * self.y_std + self.y_mean) / self.label_scale(x)

    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


def spectral_norms(model: CoilMLP) -> torch.Tensor:
    """σ_max(W_l) of every linear layer (exact, by SVD; the matrices are small)."""
    return torch.stack([torch.linalg.matrix_norm(m.weight, ord=2) for m in model.linear_layers()])


def sn_penalty(model: CoilMLP, w: float) -> torch.Tensor:
    """Σ_l max(0, σ_max(W_l) − w)^2."""
    return (spectral_norms(model) - w).clamp(min=0).pow(2).sum()


def huber(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred, target, beta=1.0)


def data_loss(model: CoilMLP, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Huber loss in normalized label units (raw units when normalize=False)."""
    return huber(model.forward_normalized(x), model.normalize_y(y, x))


def load_model(path: str | Path, map_location: str = "cpu") -> CoilMLP:
    """Load model.pt (also older files without the normalization buffers)."""
    state = torch.load(path, map_location=map_location)
    model = CoilMLP()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.endswith(("_mean", "_std", "scale_pow", "r_ref")) for k in missing):
        raise ValueError(f"bad state dict in {path}: {missing=} {unexpected=}")
    return model.eval()


@dataclass
class TrainConfig:
    lambda_sn: float = 0.0
    w: float = 3.5
    epochs_pre: int = 200
    batch_pre: int = 131_072
    lr_pre: tuple[float, float] = (1e-2, 1e-6)
    epochs_fine: int = 5
    batch_fine: int = 1_024
    lr_fine: tuple[float, float] = (1e-6, 1e-9)
    seed: int = 0
    eval_batch: int = 262_144
    normalize: bool = True
    dist_scale: bool = False


@torch.no_grad()
def evaluate(model: CoilMLP, x: torch.Tensor, y: torch.Tensor, batch: int) -> float:
    """Mean Huber loss over a dataset (no penalty), in the units of the training loss."""
    model.eval()
    total = 0.0
    for s in range(0, x.shape[0], batch):
        total += data_loss(model, x[s : s + batch], y[s : s + batch]).item() * min(
            batch, x.shape[0] - s
        )
    model.train()
    return total / x.shape[0]


def _cosine(step: int, total: int, lr0: float, lr1: float) -> float:
    return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * min(step, total) / total))


def train(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    cfg: TrainConfig,
    out_dir: str | Path,
    device: str = "cpu",
    log=print,
    max_epochs: int | None = None,
) -> CoilMLP:
    """Pre-train and fine-tune; save state each epoch in out_dir and resume from it.

    max_epochs: stop after this many epochs in this call (e.g. to fit a time limit); run
    again to continue. model.pt is written only when all epochs are done.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    torch.manual_seed(cfg.seed)
    model = CoilMLP()
    if cfg.dist_scale:
        model.set_distance_scaling()
    if cfg.normalize:
        model.set_normalization(x_train, y_train)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_pre[0])
    done = 0  # epochs finished, counting both phases
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        if state["config"] != asdict(cfg):
            raise ValueError(f"{ckpt_path} was made with another config: {state['config']}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        done = state["epochs_done"]
        log(f"resumed after epoch {done}")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)
    n = x_train.shape[0]
    g = torch.Generator().manual_seed(cfg.seed)
    phases = [("pre", cfg.epochs_pre, cfg.batch_pre, cfg.lr_pre),
              ("fine", cfg.epochs_fine, cfg.batch_fine, cfg.lr_fine)]  # fmt: skip
    epoch_global = 0
    for phase, epochs, batch, (lr0, lr1) in phases:
        steps_per_epoch = math.ceil(n / batch)
        total_steps = max(1, epochs * steps_per_epoch)
        for epoch in range(epochs):
            perm = torch.randperm(n, generator=g)  # drawn even when skipped: same order on resume
            epoch_global += 1
            if epoch_global <= done:
                continue
            t0 = time.perf_counter()
            perm = perm.to(device)
            run_loss, run_pen = 0.0, 0.0
            for b, s in enumerate(range(0, n, batch)):
                for pg in opt.param_groups:
                    pg["lr"] = _cosine(epoch * steps_per_epoch + b, total_steps, lr0, lr1)
                idx = perm[s : s + batch]
                loss = data_loss(model, x_train[idx], y_train[idx])
                pen = (
                    sn_penalty(model, cfg.w)
                    if cfg.lambda_sn > 0
                    else torch.zeros((), device=device)
                )
                opt.zero_grad(set_to_none=True)
                (loss + cfg.lambda_sn * pen).backward()
                opt.step()
                run_loss += loss.item()
                run_pen += pen.item()
            test = evaluate(model, x_test, y_test, cfg.eval_batch)
            sig = spectral_norms(model).tolist()
            rec = {"phase": phase, "epoch": epoch_global, "train_loss": run_loss / steps_per_epoch,
                   "penalty": run_pen / steps_per_epoch, "test_loss": test, "sigma": sig,
                   "lr": opt.param_groups[0]["lr"], "sec": time.perf_counter() - t0}  # fmt: skip
            with open(out_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"[{phase}] epoch {epoch_global}: train {rec['train_loss']:.3e} "
                f"test {test:.3e} σ {[round(v, 2) for v in sig]} ({rec['sec']:.0f}s)")  # fmt: skip
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epochs_done": epoch_global, "config": asdict(cfg)}, tmp)  # fmt: skip
            tmp.replace(ckpt_path)
            if max_epochs is not None and epoch_global - done >= max_epochs:
                log(f"stopped after epoch {epoch_global} (max_epochs)")
                return model
    torch.save(model.state_dict(), out_dir / "model.pt")
    return model
