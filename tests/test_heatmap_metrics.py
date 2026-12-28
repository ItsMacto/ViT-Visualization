import numpy as np
import pytest
import torch

from experiments.heatmap_metrics import (
    average_precision,
    confusion,
    curve_area,
    mean_iou,
    perturbation_curves,
    ranking,
    upsample,
)

GRID = 10
MASK = np.zeros((GRID, GRID), dtype=bool)
MASK[2:6, 3:8] = True  # 20 of 100 cells


def rng():
    return np.random.default_rng(0)


def test_perfect_map():
    assert average_precision(MASK.astype(float), MASK) == 1
    assert mean_iou(confusion(MASK.astype(float), MASK)) == 1


def test_inverted_map():
    # Every foreground cell ties at the bottom, so precision is 20/100 at the only useful threshold.
    assert average_precision(-MASK.astype(float), MASK) == pytest.approx(0.2)
    assert mean_iou(confusion(-MASK.astype(float), MASK)) == 0


def test_strictly_inverted_map_scores_below_chance():
    scores = MASK * -1000.0 + rng().random(MASK.shape)
    expected = np.mean([k / (80 + k) for k in range(1, 21)])
    assert average_precision(scores, MASK) == pytest.approx(expected)
    assert expected < 0.2


def test_constant_map_scores_the_foreground_fraction():
    constant = np.full(MASK.shape, 0.3)
    assert average_precision(constant, MASK) == pytest.approx(0.2)
    # Nothing is above the mean: foreground IoU 0, background IoU 80/100.
    assert mean_iou(confusion(constant, MASK)) == pytest.approx(0.4)


def test_random_maps_score_near_the_foreground_fraction():
    mask = np.zeros((200, 200), dtype=bool)
    mask[:80] = True
    scores = rng().random((20, 200, 200))
    assert np.mean([average_precision(s, mask) for s in scores]) == pytest.approx(0.4, abs=0.01)
    # Half the pixels are predicted: IoU is .2/.7 for foreground and .3/.8 for background.
    expected = (0.2 / 0.7 + 0.3 / 0.8) / 2
    total = sum(confusion(s, mask) for s in scores)
    assert mean_iou(total) == pytest.approx(expected, abs=0.01)


def test_average_precision_by_hand():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    mask = np.array([True, False, True, False])
    assert average_precision(scores, mask) == pytest.approx((1 + 2 / 3) / 2)


def test_average_precision_rejects_an_empty_mask():
    with pytest.raises(ValueError, match="foreground"):
        average_precision(np.ones(4), np.zeros(4, dtype=bool))


def test_upsample_keeps_orientation_and_constants():
    heatmap = np.zeros((14, 14))
    heatmap[2, 11] = 1
    row, col = np.unravel_index(upsample(heatmap, 224).argmax(), (224, 224))
    assert (row // 16, col // 16) == (2, 11)
    assert np.allclose(upsample(np.full((14, 14), 0.3), 224), 0.3)


def test_ranking_breaks_ties_at_random():
    heatmap = np.zeros((GRID, GRID))
    heatmap[4, 7] = 1
    order = ranking(heatmap, rng())
    assert order[0] == 47
    assert sorted(order) == list(range(100))
    assert not np.array_equal(order[1:], np.sort(order[1:]))


PATCH = 4


def visible_object(batch):
    """A classifier that uses only the masked cells: the share of them still showing."""
    cells = batch[:, 0, ::PATCH, ::PATCH]
    return cells[:, torch.from_numpy(MASK)].mean(dim=1)


def areas(heatmap):
    pixels = torch.ones(1, 3, GRID * PATCH, GRID * PATCH)
    orders = [ranking(heatmap, rng())]
    curves = [
        perturbation_curves(
            visible_object, pixels, torch.zeros_like(pixels), orders, GRID, reveal=reveal
        )[0]
        for reveal in (False, True)
    ]
    return curves, [curve_area(curve) for curve in curves]


def test_faithfulness_of_a_perfect_map():
    (deletion, insertion), _ = areas(MASK.astype(float))
    assert deletion == pytest.approx([1, 0.5] + [0] * 8)
    assert insertion == pytest.approx([0, 0.5] + [1] * 8)


def test_faithfulness_of_an_inverted_map():
    (deletion, insertion), _ = areas(-MASK.astype(float))
    assert deletion == pytest.approx([1] * 9 + [0.5])
    assert insertion == pytest.approx([0] * 9 + [0.5])


def test_constant_and_random_maps_fall_between():
    perfect, inverted = areas(MASK.astype(float))[1], areas(-MASK.astype(float))[1]
    for heatmap in (np.zeros(MASK.shape), np.random.default_rng(1).random(MASK.shape)):
        deletion, insertion = areas(heatmap)[1]
        assert perfect[0] < deletion < inverted[0]
        assert inverted[1] < insertion < perfect[1]
        assert deletion == pytest.approx(0.55, abs=0.1)


def test_curves_do_not_depend_on_batching():
    pixels = torch.rand(1, 3, GRID * PATCH, GRID * PATCH)
    orders = [ranking(np.random.default_rng(i).random(MASK.shape), rng()) for i in range(3)]
    small, large = (
        perturbation_curves(
            visible_object, pixels, pixels * 0, orders, GRID, reveal=True, batch_size=size
        )
        for size in (4, 1000)
    )
    assert np.array_equal(small, large)
    assert small.shape == (3, 10)
