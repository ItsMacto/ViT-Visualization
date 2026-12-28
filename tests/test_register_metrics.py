import numpy as np
import pytest

from experiments import test_time_registers as experiment


def test_average_precision():
    mask = np.array([[True, False], [True, False]])
    assert experiment.average_precision(np.array([[4, 2], [3, 1]]), mask) == 1
    # The two object pixels come second and fourth.
    assert experiment.average_precision(np.array([[3, 4], [1, 2]]), mask) == pytest.approx(0.5)


def test_mask_metrics_skip_empty_masks():
    attention = np.random.default_rng(0).random((3, 16), dtype=np.float32)
    masks = np.zeros((3, 32, 32), dtype=bool)
    masks[[0, 2], :16] = True
    metrics = experiment.mask_metrics(attention, masks)
    assert len(metrics["average_precision"]) == len(metrics["overlap"]) == 2


def test_miou_pools_counts_over_images():
    # A perfect small image and a large one without any overlap.
    overlap = np.array([[1, 1, 1, 1], [0, 0, 9, 9]])
    assert experiment.miou_interval(overlap)["mean"] == pytest.approx(0.1)
    assert experiment.miou_interval(overlap, overlap)["high"] == 0


def test_blanking_only_touches_outliers():
    attention = np.array([[0.7, 0.1, 0.1, 0.1]])
    norms = np.array([[600.0, 40.0, 50.0, 60.0]])
    assert experiment.blank_outliers(attention, norms).tolist() == [[0.1, 0.1, 0.1, 0.1]]
