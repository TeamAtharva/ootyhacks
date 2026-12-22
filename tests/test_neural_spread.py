"""Offline, CPU-only checks for the isolated PS1 comparison."""
import numpy as np
import pandas as pd
import pytest
import torch

from app.ps1.neural_spread.evaluate import split, summarize
from app.ps1.neural_spread.fit import train_member
from app.ps1.neural_spread.model import ResNet18UNet, TARGETS, constrain, small_unet


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("factory", [ResNet18UNet, small_unet])
def test_grid_and_constraints(factory):
    net = factory(3).cpu().eval()
    mask = torch.ones(2, 64, 64, dtype=torch.bool)
    mask[:, 1, 2] = False
    with torch.no_grad():
        logits = net(torch.zeros(2, 3, 64, 64))
        logits[:, :, 0, 0] = torch.tensor([1., -1., 1., -1.])
        p = constrain(logits.sigmoid(), mask)
    assert p.shape == (2, 4, 64, 64) and p.flatten(2).shape[-1] == 4096
    assert torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert (p[:, :, 1, 2] == 0).all()
    assert (p[:, 1] >= p[:, 0]).all() and (p[:, 3] >= p[:, 2]).all()


def test_cpu_training_repeats_with_seed():
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)

    def predict(seed):
        net = train_member(lambda c: ResNet18UNet(c, width=4), x, y, mask, seed, steps=2)
        with torch.no_grad():
            return net(x)

    first = predict(11)
    assert torch.equal(first, predict(11))
    assert not torch.equal(first, predict(12))


def test_split():
    train, held = split(range(6), range(6, 10))
    assert set(train).isdisjoint(held)
    assert held == ["SYN006", "SYN007", "SYN008", "SYN009"]
    for a, b in [([1], [1]), ([1, 1], [2]), ([], [2]), ([1], [])]:
        with pytest.raises(ValueError):
            split(a, b)


def test_zero_positives_excluded_only_from_pr_auc():
    truth = pd.DataFrame({"scenario_id": ["SYN006"] * 2 + ["SYN007"] * 2,
                          "cell_id": ["C0000", "C0001"] * 2, "cutoff_step": 18, "burnable": 1})
    pred = truth.drop(columns="burnable")
    for key in TARGETS:
        truth[key] = [0, 0, 0, 1]
        pred[key] = np.array([.5, .5, .0, 1.])
    summary = summarize(pred, truth, ["SYN006", "SYN007"])
    for key in TARGETS:
        assert summary["fires"]["SYN006"][key]["pr_auc"] is None
        assert summary["mean_pr_auc"][key] == 1
        assert summary["mean_brier"][key] == .125
    empty = summarize(pred, truth, ["SYN006"])
    assert all(v is None for v in empty["mean_pr_auc"].values())
