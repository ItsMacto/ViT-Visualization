import numpy as np
import pytest
import torch
from conftest import VARIANTS

from experiments import layers
from vitlens.trace import trace


def noise(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def cka(first, second):
    return layers.cka([first[:, None]], [second[:, None]]).item()


def test_cka_ignores_rotation_scale_and_offset():
    features = noise(50, 8)
    rotation, _ = torch.linalg.qr(noise(8, 8, seed=1))
    assert cka(features, features) == pytest.approx(1, abs=1e-5)
    assert cka(features, 3 * features @ rotation + 100) == pytest.approx(1, abs=1e-4)


def test_cka_of_independent_features_is_zero_even_with_few_rows():
    pairs = [(noise(60, 500, seed=2 * s), noise(60, 500, seed=2 * s + 1)) for s in range(40)]
    assert np.mean([cka(*pair) for pair in pairs]) == pytest.approx(0, abs=0.01)


def test_cka_matches_the_published_estimator():
    x, y = noise(12, 3).double(), noise(12, 5, seed=1).double()
    y[:, :3] += x

    def hsic(k, m):
        n, one = len(k), torch.ones(len(k), dtype=torch.float64)
        k, m = k - k.diag().diag(), m - m.diag().diag()
        total = (k @ m).trace() + (one @ k @ one) * (one @ m @ one) / ((n - 1) * (n - 2))
        return (total - 2 / (n - 2) * (one @ k @ m @ one)) / (n * (n - 3))

    k, m = x @ x.T, y @ y.T
    expected = hsic(k, m) / (hsic(k, k) * hsic(m, m)).sqrt()
    assert cka(x, y) == pytest.approx(expected.item(), abs=1e-9)


def test_shuffling_photos_removes_similarity_between_models():
    shared = noise(200, 1, 8)
    features = [shared + 0.1 * noise(200, 1, 8, seed=s + 1) for s in range(2 * layers.DEPTHS)]
    summary = layers.compare_models(features)
    assert summary["same_depth"]["mean"] > 0.95
    assert summary["photos_shuffled"] == pytest.approx(0, abs=0.05)
    assert np.array(summary["pairs_same_depth"]).shape == (2, 2)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([0, 1, 2, 3], 1), ([3, 2, 1, 0], 0), ([0, 2, 1, 3], 0.75), ([1, 1, 1, 1], 0.5)],
)
def test_auroc_by_hand(scores, expected):
    positive = torch.tensor([False, False, True, True])
    assert layers.auroc(torch.tensor(scores).float(), positive) == expected


def test_probe_minimises_the_stated_loss():
    rows, labels = noise(200, 4), (noise(200, seed=1) > 0).float()
    found = layers.fit_probe(rows, labels, 0.1).requires_grad_()
    logits = rows @ found[:-1] + found[-1]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    (loss + 0.05 * found[:-1].square().sum()).backward()
    assert found.grad.abs().max() < 1e-4


def test_separation_is_high_for_informative_features_and_chance_for_noise(monkeypatch):
    for name, bounds in {"FIT": (0, 15), "VALIDATION": (15, 20), "TRAIN": (0, 20)}.items():
        monkeypatch.setattr(layers, name, slice(*bounds))
    monkeypatch.setattr(layers, "TEST", slice(20, 50))
    masks = torch.zeros(50, 336, 336, dtype=torch.bool)
    for index, (row, col) in enumerate(np.random.default_rng(0).integers(0, 10, (50, 2)) * 24):
        masks[index, row : row + 96, col : col + 96] = True

    features = noise(50, 196, 6)
    assert layers.separation(features, masks).mean() == pytest.approx(0.5, abs=0.05)
    features[..., 2:3] += 8 * layers.patch_means(masks[:, None].float(), 14)
    informed = layers.separation(features, masks)
    assert informed.shape == (30,)
    assert informed.mean() > 0.95


def test_drop_after_best_is_not_inflated_by_choosing_the_block():
    assert np.allclose(layers.drop_after_best(np.outer([0.5, 0.9, 0.8], np.ones(10))), 0.1)
    noisy = np.random.default_rng(0).normal(size=(200, 12, 300))
    assert abs(np.mean([layers.drop_after_best(run) for run in noisy])) < 0.02


@pytest.mark.parametrize("name", VARIANTS)
def test_patch_tokens_match_the_trace(small, pixels, name):
    vit = small[name]
    tokens = layers.patch_tokens(vit, pixels)[0]
    assert torch.allclose(tokens, trace(vit, pixels).tokens[:, vit.num_prefix :], atol=1e-5)
