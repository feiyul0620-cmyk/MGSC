"""Check the MGSC reference protocol, model and metrics with synthetic or prepared data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from demo import generate
from mgsc import CONFIG, MGSC, CityData
from mgsc.ablations import VARIANTS, build
from mgsc.metrics import by_category, errors, score
from mgsc.training import (
    EpochStats,
    balanced_batches,
    epoch_lr,
    gradient_norms,
    prediction_stats,
)
from train import on_device


def check_metrics():
    # Include a threshold tie, a false positive on a zero cell and a missed count.
    y = np.array([[[1, 2], [0, 1], [0, 0]]])
    p = np.array([[[0.5, 1.0], [0.7, 0.0], [0.1, 0.8]]])
    m = errors(y, p)
    np.testing.assert_allclose(
        [m["mae_pos"], m["mape_pos_pct"], m["mse_pos"]], [2.5 / 3, 200 / 3, 0.75]
    )
    np.testing.assert_allclose(score(m), 2.5 / 3 + np.sqrt(0.75))
    per_type = by_category(y, p, ["a", "b"])
    np.testing.assert_allclose([per_type["a"]["f1"], per_type["b"]["f1"]], [2 / 3, 1 / 2])


def check_schedule(city):
    train = CONFIG["training"]
    days = city.targets("train")
    assert len(days) == 578
    assert len(city.targets("val")) == 30 and len(city.targets("test")) == 92
    assert days[-1] < city.targets("val")[0] <= city.targets("val")[-1] < city.targets("test")[0]
    rates = [
        epoch_lr(i, train["epochs"], train["lr"], train["constant_epochs"], train["min_lr_ratio"])
        for i in range(1, train["epochs"] + 1)
    ]
    assert len(rates) == 60 and rates[:20] == [0.001] * 20
    assert all(a > b for a, b in zip(rates[19:], rates[20:]))
    np.testing.assert_allclose([rates[39], rates[-1]], [0.000525, 0.00005], rtol=1e-12)
    assert epoch_lr(1, 1, 0.001, 20, 0.05) == 0.001
    for seed in CONFIG["seeds"][city.city]:
        for e in range(len(rates)):
            shuffled = np.random.default_rng(seed + e).permutation(days)
            parts = balanced_batches(shuffled, train["batch_size"])
            assert [len(p) for p in parts] == [31] * 8 + [30] * 11
            np.testing.assert_array_equal(np.concatenate(parts), shuffled)
    for size, expected in [(1, [1]), (5, [3, 2]), (8, [4, 4])]:
        assert list(map(len, balanced_batches(days[:size], 4))) == expected
    stats = EpochStats()
    for n, value in [(3, 2.0), (2, 7.0)]:
        x = torch.tensor(value)
        stats.add(n, {"total": x}, {"sample": x}, x)
    summary = stats.result(5.0)
    assert summary["loss_terms"]["total"] == 4.0
    assert summary["grad_l2_preclip"]["clipped_steps"] == 1
    print(CONFIG["name"], city.city, "balanced batches, LR schedule and diagnostics OK")


def verify(city, device):
    check_schedule(city)
    torch.manual_seed(CONFIG["seeds"][city.city][0])
    model = MGSC(city).to(device)
    batch = on_device(city.batch(city.targets("train")[:2]), device)
    out = model(batch)
    assert len(out.levels) == 3
    truth = model.hierarchy.levels(batch["y"], axis=1)
    for j, level in enumerate(out.levels):
        assert level.point.shape == truth[j].shape
        assert level.law.rates.shape == (*truth[j].shape, 8)
        torch.testing.assert_close(level.point, level.law.mean)
        torch.testing.assert_close(truth[j].sum(1), truth[0].sum(1))
        assert torch.all((level.p_event >= 0) & (level.p_event <= 1.000001))
        assert torch.isfinite(level.point).all() and (level.point >= 0).all()
    h = [torch.randn(2, 2, y.size(1), 4, 1, device=device) for y in truth]
    a, b = model.hierarchy.maps

    def p(m, x):
        return m.pool(x, 2, average=True)

    def u(m, x):
        return x.index_select(2, m.ids)

    z = model.exchange(h, model.hierarchy.maps)
    torch.testing.assert_close(z[0], h[0] + 0.2 * u(a, h[1]) + 0.04 * u(a, u(b, h[2])))
    torch.testing.assert_close(z[1], h[1] + 0.8 * p(a, h[0]) + 0.2 * u(b, h[2]))
    torch.testing.assert_close(z[2], h[2] + 0.8 * p(b, h[1]) + 0.64 * p(b, p(a, h[0])))
    terms = model.loss(out, batch["y"])
    cfg = CONFIG["loss"]
    direct, diffs = [], []
    for j, (v, y) in enumerate(zip(out.levels, truth)):
        norm = getattr(model.hierarchy, f"scale_{j - 1}") if j else 1.0
        direct.append(((v.point - y) / norm).square().mean() + cfg["gamma"] * v.law.nll(y).mean())
        if j:
            agg = model.hierarchy.maps[j - 1].pool(out.levels[j - 1].point, 1)
            diffs.append(((agg - v.point) / norm).square().mean())
    expected = direct[0] + cfg["lambda"] * sum(direct[1:]) / 2 + cfg["eta"] * sum(diffs) / 2
    torch.testing.assert_close(terms["total"], expected)
    assert torch.isfinite(expected)
    terms["total"].backward()
    norms = gradient_norms(model)
    assert "heads.0" in norms and "graphs.0" in norms and "temporal_readout" in norms
    assert all(torch.isfinite(v) for v in norms.values())
    stats = prediction_stats(batch["y"].cpu().numpy(), out.point.detach().cpu().numpy())
    assert stats["spatial_sd"] >= 0 and stats["mean"] >= 0
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    print(
        CONFIG["name"],
        city.city,
        "grids",
        [v.shape[1] for v in truth],
        "parameters",
        sum(p.numel() for p in model.parameters()),
        "OK",
    )


def check_ablations(city, device):
    batch = on_device(city.batch(city.targets("train")[:1]), device)
    for variant in VARIANTS:
        if variant == "full":
            continue
        model = build(city, variant=variant).to(device)
        output = model(batch)
        assert output.point.shape == batch["y"].shape, variant
        terms = model.loss(output, batch["y"])
        assert torch.isfinite(terms["total"]), variant
        terms["total"].backward()
        norms = gradient_norms(model)
        assert norms and all(torch.isfinite(v) for v in norms.values()), variant
    print(city.city, "all ablations OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--data-root", type=Path, help="Use prepared data with the reference splits"
    )
    parser.add_argument(
        "--ablations", action="store_true", help="Check every ablation on a training batch"
    )
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Run verification without Python optimization flags")
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    device = torch.device(opt.device)
    check_metrics()
    with TemporaryDirectory() as temp:
        root = opt.data_root
        if root is None:
            root = Path(temp)
            generate(root)
            print("Verifying MGSC with synthetic inputs")
        for name in ("CHI", "NYC"):
            city = CityData(name, root=root)
            verify(city, device)
            if opt.ablations:
                check_ablations(city, device)


if __name__ == "__main__":
    main()
