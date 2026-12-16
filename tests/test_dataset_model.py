"""Dataset (S_A, S_B, S_C) and MLP training (Step 4)."""

import json
import math

import pytest
import torch

from coil_geometry_learning.dataset import (
    A_NN,
    REGIONS,
    generate,
    load,
    region_counts,
    sample_inputs,
)
from coil_geometry_learning.model import CoilMLP, TrainConfig, sn_penalty, spectral_norms, train
from coil_geometry_learning.reduce import reduce_inputs, reduced_exact, reduced_pose


def test_region_counts_follow_table_I():
    c = region_counts(11_000_000)
    assert sum(c.values()) == 11_000_000
    assert c["S_A"] / c["S_B"] == pytest.approx(5.0, rel=1e-4)
    assert c["S_B"] / c["S_C"] == pytest.approx(8.0, rel=1e-3)


@pytest.mark.parametrize("region", list(REGIONS))
def test_sample_inputs_in_region(region):
    lo, hi, _ = REGIONS[region]
    x = sample_inputs(20_000, region, torch.Generator().manual_seed(0))
    d = x[:, :2].norm(dim=-1) / (2 * A_NN)
    assert (d >= lo - 1e-12).all() and (d <= hi + 1e-12).all()
    assert (x[:, 0] >= 0).all() and (x[:, 1] >= 0).all()
    assert (x[:, 2].abs() <= math.pi).all()
    assert (x[:, 3] >= 0).all() and (x[:, 3] <= math.pi).all()
    # normal uniform on the sphere: cos ϕ_2 has mean 0 and variance 1/3
    c = torch.cos(x[:, 3])
    assert c.mean().abs() < 0.02 and (c.var() - 1 / 3).abs() < 0.02


def test_sample_inputs_are_fixed_points_of_reduction():
    """Reducing the pose built from a sample gives the sample back."""
    x = sample_inputs(500, "S_A", torch.Generator().manual_seed(1))
    r, C = reduced_pose(x)
    x2 = reduce_inputs(r, C, "z", "z")[0][:, 0, 0]
    # ϕ_1 is undefined when the normal is along z; skip those
    ok = torch.sin(x[:, 3]) > 1e-6
    assert torch.allclose(x2[ok], x[ok], atol=1e-10)


def test_generate_load_and_resume(tmp_path):
    paths = generate(tmp_path, 3000, shard_size=1000, verbose=False)
    assert len(paths) == 5  # S_A: 2449 → 3 shards, S_B: 490, S_C: 61
    mtimes = [p.stat().st_mtime_ns for p in paths]
    paths[1].unlink()
    generate(tmp_path, 3000, shard_size=1000, verbose=False)
    assert [p.stat().st_mtime_ns for i, p in enumerate(paths) if i != 1] == [
        m for i, m in enumerate(mtimes) if i != 1
    ]
    x, y = load(tmp_path)
    assert x.shape == (3000, 4) and y.shape == (3000, 6)
    assert x.dtype == y.dtype == torch.float32
    ref = reduced_exact(x[:50].double(), A_NN)
    assert torch.allclose(y[:50].double(), ref, rtol=1e-5, atol=1e-6 * ref.abs().max())


def test_regenerated_shard_is_identical(tmp_path):
    p = generate(tmp_path, 500, shard_size=1000, verbose=False)[0]
    first = torch.load(p)
    p.unlink()
    generate(tmp_path, 500, shard_size=1000, verbose=False)
    assert torch.equal(torch.load(p)["x"], first["x"])


def test_mlp_shape_and_penalty():
    model = CoilMLP()
    assert model(torch.randn(7, 4)).shape == (7, 6)
    assert [tuple(m.weight.shape) for m in model.linear_layers()] == [
        (256, 4),
        (128, 256),
        (6, 128),
    ]
    sig = spectral_norms(model).detach()
    assert sn_penalty(model, w=float(sig.max()) + 1).item() == 0.0
    pen = sn_penalty(model, w=0.0)
    assert pen.detach().item() == pytest.approx((sig**2).sum().item(), rel=1e-5)
    pen.backward()
    assert model.linear_layers()[0].weight.grad is not None


def _toy_data(n=4096):
    x = sample_inputs(n, "S_B", torch.Generator().manual_seed(2)).float()
    return x, reduced_exact(x.double(), A_NN, n=64).float()


def test_training_reduces_loss_and_resumes(tmp_path):
    x, y = _toy_data()
    cfg = TrainConfig(epochs_pre=4, batch_pre=512, epochs_fine=1, batch_fine=1024, lambda_sn=1e-3)
    logs = []
    train(x, y, x[:512], y[:512], cfg, tmp_path, log=logs.append)
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 5
    rec = [json.loads(s) for s in lines]
    assert rec[-1]["test_loss"] < rec[0]["test_loss"]
    # running again resumes: nothing left to do, no new log lines
    train(x, y, x[:512], y[:512], cfg, tmp_path, log=logs.append)
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 5
    assert any("resumed after epoch 5" in s for s in logs)


def test_resume_matches_uninterrupted(tmp_path):
    x, y = _toy_data(2048)
    cfg = TrainConfig(epochs_pre=3, batch_pre=256, epochs_fine=1, batch_fine=512, lambda_sn=1e-3)
    quiet = lambda s: None  # noqa: E731
    full = train(x, y, x[:256], y[:256], cfg, tmp_path / "a", log=quiet)
    part = train(x, y, x[:256], y[:256], cfg, tmp_path / "b", log=quiet, max_epochs=2)
    assert not (tmp_path / "b" / "model.pt").exists()
    resumed = train(x, y, x[:256], y[:256], cfg, tmp_path / "b", log=quiet)
    assert part is not resumed
    for k, v in full.state_dict().items():
        assert torch.allclose(v, resumed.state_dict()[k], rtol=1e-5, atol=1e-7), k


def test_distance_scaling_roundtrip():
    from coil_geometry_learning.model import CoilMLP, data_loss

    torch.manual_seed(0)
    x = torch.rand(256, 4) + 0.3
    y = torch.randn(256, 6) / x[:, :1] ** 4
    m = CoilMLP()
    m.set_distance_scaling(r_ref=0.6)
    m.set_normalization(x, y)
    rho = x[:, :2].norm(dim=-1, keepdim=True) / 0.6
    scale = torch.cat([rho.expand(-1, 3) ** 4, rho.expand(-1, 3) ** 3], -1)
    assert torch.allclose(m.label_scale(x), scale, rtol=1e-5)
    # the loss sees standardized scaled labels; forward maps back to raw g
    y_n = m.normalize_y(y, x)
    assert torch.allclose(y_n.mean(0), torch.zeros(6), atol=1e-4)
    with torch.no_grad():
        raw = (m.forward_normalized(x) * m.y_std + m.y_mean) / scale
        assert torch.allclose(m(x), raw, rtol=1e-5, atol=1e-6)
        assert data_loss(m, x, y) > 0
