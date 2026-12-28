"""Scores for a [grid, grid] heatmap: does it find the object, does it match the classifier?"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

STEPS = np.arange(10) / 10  # share of patches removed or revealed


def upsample(heatmap: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize to [size, size]."""
    grid = torch.as_tensor(heatmap, dtype=torch.float64)[None, None]
    return F.interpolate(grid, size=(size, size), mode="bilinear")[0, 0].numpy()


def average_precision(scores: np.ndarray, mask: np.ndarray) -> float:
    """Area under the precision-recall steps. Equal scores share one threshold.

    A constant map therefore scores the foreground fraction. The mask must not be empty.
    """
    scores, mask = scores.ravel(), mask.ravel()
    order = np.argsort(-scores)
    scores, mask = scores[order], mask[order]
    last_of_tie = np.append(np.flatnonzero(np.diff(scores)), len(scores) - 1)
    hits = np.cumsum(mask)[last_of_tie]
    if hits[-1] == 0:
        raise ValueError("average precision needs a mask with foreground")
    recall_steps = np.diff(hits, prepend=0) / hits[-1]
    return float(np.sum(recall_steps * hits / (last_of_tie + 1)))


def confusion(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixel shares [true positive, false positive, false negative, true negative].

    A pixel counts as predicted foreground when it is above the mean of the map.
    """
    predicted = scores > scores.mean()
    cells = (predicted & mask, predicted & ~mask, ~predicted & mask, ~predicted & ~mask)
    return np.array([cell.mean() for cell in cells])


def mean_iou(confusions: np.ndarray) -> np.ndarray:
    """Average of foreground and background IoU for summed confusions [..., 4]."""
    tp, fp, fn, tn = np.moveaxis(confusions, -1, 0)
    return (tp / (tp + fp + fn) + tn / (tn + fp + fn)) / 2


def ranking(heatmap: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Patch indices from most to least important, with ties in random order."""
    values = heatmap.ravel()
    return np.lexsort((rng.random(len(values)), -values))


def replaced_patches(order: np.ndarray, grid: int, *, reveal: bool) -> torch.Tensor:
    """Which patches show the fill at each step, as booleans [steps, 1, grid, grid].

    Deletion replaces the first patches in `order`; insertion (`reveal`) replaces all the others.
    """
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    counts = np.rint(STEPS * len(order)).astype(int)
    changed = rank < counts[:, None]
    replaced = ~changed if reveal else changed
    return torch.from_numpy(replaced.reshape(len(STEPS), 1, grid, grid))


def perturbation_curves(
    predict: Callable[[torch.Tensor], torch.Tensor],
    pixels: torch.Tensor,
    fill: torch.Tensor,
    orders: Sequence[np.ndarray],
    grid: int,
    *,
    reveal: bool,
    batch_size: int = 90,
) -> np.ndarray:
    """Score at each step for each patch order, [orders, steps].

    `predict` maps a batch of images to one score each. `pixels` and `fill` are [1, 3, H, W].
    The first step is the same image for every order, so it is computed once.
    """
    patch = pixels.shape[-1] // grid
    replaced = torch.stack([replaced_patches(order, grid, reveal=reveal) for order in orders])
    batch = torch.cat([replaced[0, :1], replaced[:, 1:].flatten(0, 1)])
    scores = []
    for part in batch.split(batch_size):
        part = part.to(pixels.device)
        part = part.repeat_interleave(patch, dim=-1).repeat_interleave(patch, dim=-2)
        scores.append(predict(torch.where(part, fill, pixels)).cpu())
    scores = torch.cat(scores).double().numpy()
    start = np.full((len(orders), 1), scores[0])
    return np.concatenate([start, scores[1:].reshape(len(orders), -1)], axis=1)


def curve_area(curves: np.ndarray) -> np.ndarray:
    """Mean height of [..., steps] between the first and last step."""
    return np.trapezoid(curves, STEPS, axis=-1) / (STEPS[-1] - STEPS[0])
