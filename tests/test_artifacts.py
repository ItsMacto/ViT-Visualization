import json

import numpy as np
import pytest
import torch

from experiments import artifacts
from experiments.artifacts_collect import measure, neighbour_cosine
from vitlens.heatmaps import raw_attention, token_norms
from vitlens.trace import trace


def planted(images=20, blocks=4, grid=4, spots=((1, 5),), blocks_with=(1, 2)):
    """Norms near 1 with a norm of 10 planted at each (image, patch) in the given blocks."""
    norms = np.random.default_rng(0).uniform(0.9, 1.1, (images, blocks, grid**2))
    for image, patch in spots:
        norms[image, list(blocks_with), patch] = 10
    return norms


def flag(norms, threshold=2.0):
    return artifacts.outliers(norms, np.median(norms, axis=(0, 2)), threshold)


def test_finds_exactly_the_planted_outliers():
    flags = flag(planted(spots=[(1, 5), (3, 0)]))
    assert np.argwhere(flags).tolist() == [[1, 1, 5], [1, 2, 5], [3, 1, 0], [3, 2, 0]]


def test_threshold_is_relative_to_each_block():
    norms = planted()
    scaled = norms * np.array([1, 100, 0.01, 7])[None, :, None]
    assert (flag(norms) == flag(scaled)).all()


@pytest.mark.parametrize(
    ("rates", "block"),
    [
        ([0, 0, 0.1, 0.2, 0.2, 0], 2),
        ([0.5, 0, 0, 0.2, 0.2, 0], 3),
        ([0.2, 0.2, 0.2, 0.2], 0),
        ([0.3, 0, 0, 0.4], None),
    ],
)
def test_onset(rates, block):
    assert artifacts.onset(np.array(rates)) == block


def test_percentile_rank_shares_ties():
    ranks = artifacts.percentile_rank(np.array([[1.0, 3.0, 2.0, 4.0], [5.0, 5.0, 5.0, 5.0]]))
    assert ranks.tolist() == [[0.125, 0.625, 0.375, 0.875], [0.5, 0.5, 0.5, 0.5]]


def test_position_control_separates_content_from_position():
    rng = np.random.default_rng(0)
    values = rng.uniform(size=(200, 16))
    # Content: the outlier is wherever the value is lowest, so other images do not share it.
    follows_content = values == values.min(axis=1, keepdims=True)
    own, elsewhere = artifacts.at_outliers(values, follows_content)
    assert own.mean() < 0.1
    assert elsewhere.mean() == pytest.approx(0.5, abs=0.05)

    # Position: patch 3 is always low and always the outlier, so the control matches it.
    values[:, 3] *= 0.1
    fixed = np.zeros_like(follows_content)
    fixed[:, 3] = True
    own, elsewhere = artifacts.at_outliers(values, fixed)
    assert own.mean() < 0.1
    assert own.mean() == pytest.approx(elsewhere.mean())


def test_position_control_leaves_the_image_itself_out():
    values = np.array([[1.0, 0.0], [0.0, 0.0], [0.5, 0.0]])
    flags = np.array([[True, False], [False, False], [False, False]])
    own, elsewhere = artifacts.at_outliers(values, flags)
    assert own.tolist() == [1.0]
    assert elsewhere.tolist() == [0.25]


def test_no_outliers_gives_empty_results():
    norms = planted(spots=())
    flags = flag(norms)[:, -2]
    own, elsewhere = artifacts.at_outliers(norms[:, -2], flags)
    assert len(own) == len(elsewhere) == 0
    assert artifacts.mean_interval(own) == {"mean": None, "low": None, "high": None, "n": 0}
    assert artifacts.sign_flip_p(own) is None


def test_mean_interval():
    result = artifacts.mean_interval(np.random.default_rng(0).normal(3, 1, 400))
    assert result["low"] < 3 < result["high"]
    assert result["high"] - result["low"] == pytest.approx(4 * 1 / 20, rel=0.15)
    assert artifacts.mean_interval(np.array([2.0]))["low"] is None


def test_sign_flip_p():
    rng = np.random.default_rng(0)
    assert artifacts.sign_flip_p(rng.normal(1, 1, 50)) < 0.001
    assert artifacts.sign_flip_p(np.array([1.0, -1.0, 2.0, -2.0])) == 1


def test_holm():
    assert artifacts.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert artifacts.holm([]) == []


def save_raw(folder, key, norms, ids):
    images, blocks, patches = norms.shape
    rng = np.random.default_rng(0)
    attention = rng.uniform(0.1, 0.2, (images, blocks, patches))
    attention[norms > 5] = 3
    attention[:, -1] = np.where(norms[:, -2] > 5, 3, attention[:, -1])
    arrays = {
        "photos/norms": norms,
        "photos/attention": attention,
        "photos/detail_cosine": rng.uniform(size=(images, patches)),
        "photos/detail_std": rng.uniform(size=(images, patches)),
        "noise/norms": norms[:3],
        "blank/norms": norms[3:6],
        "samples/norms": norms[:2],
    }
    np.savez(folder / f"{key}.npz", image_ids=ids, **arrays)


def test_summary_of_planted_and_clean_models(tmp_path):
    ids = np.array([f"n_{i}" for i in range(20)])
    save_raw(tmp_path, "fixed", planted(spots=[(i, 5) for i in range(20)]), ids)
    save_raw(tmp_path, "clean", planted(spots=()), ids)
    summary = artifacts._to_json(artifacts.summarise(tmp_path, ["fixed", "clean"]))
    json.dumps(summary, allow_nan=False)

    fixed = summary["models"]["fixed"]
    assert fixed["onset"]["block"] == 1
    assert fixed["images_with_outliers"] == 20
    assert fixed["position"]["fixed"] == [{"row": 1, "col": 1, "frequency": 1.0}]
    assert fixed["position"]["repeat_rate"]["mean"] == 1
    assert fixed["attention"]["top_is_outlier"]["mean"] == 1
    assert fixed["attention"]["top_was_outlier_by_block"] == [0, 1, 1, 0]
    assert fixed["other_inputs"]["noise"]["frequency_at_fixed"] == 1
    assert fixed["samples"] == [[0, 5], [1, 5]]
    assert fixed["detail_rank"]["moving"]["std"]["outliers"]["n"] == 0

    clean = summary["models"]["clean"]
    assert clean["onset"]["block"] is None
    assert clean["images_with_outliers"] == 0
    assert clean["detail_rank"]["all"]["std"]["outliers"]["mean"] is None
    assert clean["attention"]["outlier_share"]["mean"] is None


def test_summary_rejects_mismatched_photos(tmp_path):
    save_raw(tmp_path, "a", planted(), np.arange(20))
    save_raw(tmp_path, "b", planted(), np.arange(20) + 1)
    with pytest.raises(ValueError, match="different photos"):
        artifacts.summarise(tmp_path, ["a", "b"])


@pytest.mark.parametrize("name", ["cls", "registers", "no_cls", "eva"])
def test_batched_measures_match_trace(small, name):
    vit = small[name]
    pixels = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    found = measure(vit, iter([pixels]))
    for image in range(2):
        one = trace(vit, pixels[image : image + 1])
        for layer in range(3):
            norms = token_norms(one, vit, layer).flatten().numpy()
            attention = raw_attention(one, vit, layer).flatten().numpy()
            np.testing.assert_allclose(found["norms"][image, layer], norms, rtol=1e-4)
            np.testing.assert_allclose(found["attention"][image, layer], attention, rtol=1e-4)


def test_neighbour_cosine():
    # A 3x3 grid of identical patches with an opposite one in the top left corner.
    embedding = torch.ones(1, 9, 2)
    embedding[0, 0] = -1
    expected = [-1, 1 / 3, 1, 1 / 3, 1, 1, 1, 1, 1]
    assert neighbour_cosine(embedding, 3)[0].tolist() == pytest.approx(expected)
