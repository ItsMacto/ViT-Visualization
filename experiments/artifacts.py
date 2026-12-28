"""Which models have outlier patches, from which block, and where in the image do they sit?

A patch is an outlier when its norm after a block is more than twice the median patch norm of that
model and block over all photos. Blocks are zero-based. Unless stated, outliers are taken at the
second-to-last block, because DINOv2-L loses them in the last one.

    uv run --group experiments python -m experiments.artifacts --raw DIR

Measurements are saved in DIR, outside the repository. Later runs only repeat the summary.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.artifacts_collect import SEED, collect
from vitlens.models import MODELS

RESULT = Path(__file__).parent / "results" / "artifacts.json"
THRESHOLDS = (2.0, 3.0)
RESAMPLES = 10_000
FIXED_FREQUENCY = 0.5
HISTOGRAM_EDGES = np.geomspace(0.25, 64, 49)

Interval = dict[str, float | int | None]


def outliers(norms: np.ndarray, medians: np.ndarray, threshold: float) -> np.ndarray:
    """Flag norms [images, blocks, patches] above `threshold` times the block's median."""
    return norms > threshold * medians[None, :, None]


def onset(rates: np.ndarray) -> int | None:
    """First block of the unbroken run, ending at the second-to-last block, with a settled rate.

    Settled means at least half the outlier rate of the second-to-last block. None if that is zero.
    """
    final = rates[-2]
    if final == 0:
        return None
    unsettled = np.flatnonzero(rates[:-1] < final / 2)
    return int(unsettled[-1]) + 1 if len(unsettled) else 0


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Rank of each patch within its image, 0 to 1 with mean 0.5. Ties share their mean rank."""
    ranks = np.empty(values.shape)
    for row, rank in zip(values, ranks, strict=True):
        ordered = np.sort(row)
        below = np.searchsorted(ordered, row, "left")
        up_to = np.searchsorted(ordered, row, "right")
        rank[:] = (below + up_to) / (2 * len(row))
    return ranks


def at_outliers(values: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean value at each image's outliers, and at the same positions in all the other images.

    Both inputs are [images, patches]. Images without outliers are left out of both results.
    """
    flags = flags[(present := flags.any(axis=1))].astype(float)
    count = flags.sum(axis=1)
    own = (flags * values[present]).sum(axis=1) / count
    everywhere = flags @ values.sum(axis=0) / count
    return own, (everywhere - own) / (len(values) - 1)


def mean_interval(values: np.ndarray) -> Interval:
    """Mean over images with a 95% bootstrap interval; no interval below two images."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        mean = float(values[0]) if len(values) else None
        return {"mean": mean, "low": None, "high": None, "n": len(values)}
    low, high = np.percentile(_resample(values[:, None])[:, 0], [2.5, 97.5])
    return {"mean": float(values.mean()), "low": low, "high": high, "n": len(values)}


def sign_flip_p(differences: np.ndarray) -> float | None:
    """Two-sided p-value for a zero mean difference, by flipping signs at random."""
    if len(differences) < 2:
        return None
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], (RESAMPLES, len(differences)))
    extreme = np.abs(signs @ differences) >= abs(differences.sum()) - 1e-12
    return float((extreme.sum() + 1) / (RESAMPLES + 1))


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(np.argsort(p_values, kind="stable")):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def summarise(raw: Path, keys: list[str]) -> dict:
    models: dict[str, dict] = {}
    image_ids: list[str] = []
    for key in keys:
        with np.load(raw / f"{key}.npz") as saved:
            data = dict(saved)
        ids = data.pop("image_ids").tolist()
        if models and ids != image_ids:
            raise ValueError(f"{key} was measured on different photos, delete {raw} and rerun")
        image_ids = ids
        models[key] = _summarise_model(data)
    _adjust_p_values(models)
    return {
        "seed": SEED,
        "photos": len(image_ids),
        "thresholds": THRESHOLDS,
        "resamples": RESAMPLES,
        "histogram_edges": HISTOGRAM_EDGES,
        "models": models,
        "image_ids": image_ids,
    }


def _summarise_model(data: dict[str, np.ndarray]) -> dict:
    norms = data["photos/norms"]
    medians = np.median(norms, axis=(0, 2))
    strict, flags = (outliers(norms, medians, t) for t in reversed(THRESHOLDS))
    late = flags[:, -2]
    detail = {name: percentile_rank(data[f"photos/detail_{name}"]) for name in ("cosine", "std")}
    frequency = late.mean(axis=0)
    moving = late & (frequency < FIXED_FREQUENCY)
    return {
        "blocks": {
            "median_norm": medians,
            "largest_over_median": _spread(norms.max(axis=2) / medians),
            "outlier_rate": _per_block(flags.mean(axis=2)),
            "outlier_rate_3x": _per_block(strict.mean(axis=2)),
        },
        "onset": _onset(flags),
        "onset_3x": _onset(strict),
        "outliers_per_image": mean_interval(late.sum(axis=1)),
        "images_with_outliers": int(late.any(axis=1).sum()),
        "histogram": np.histogram(norms[:, -2] / medians[-2], HISTOGRAM_EDGES)[0],
        "detail_rank": {
            subset: {name: _detail_test(ranks, chosen) for name, ranks in detail.items()}
            for subset, chosen in (("all", late), ("3x", strict[:, -2]), ("moving", moving))
        },
        "position": _positions(late, frequency),
        "attention": _attention(data["photos/attention"][:, -1], norms, flags),
        "other_inputs": {
            name: _other_input(data[f"{name}/norms"][:, -2] > THRESHOLDS[0] * medians[-2], late)
            for name in ("noise", "blank", "mirrored_photos", "mirrored_positions")
            if f"{name}/norms" in data
        },
        # [image, patch] pairs, with images in file name order and patches counted row by row.
        "samples": np.argwhere(data["samples/norms"][:, -2] > THRESHOLDS[0] * medians[-2]),
    }


def _detail_test(ranks: np.ndarray, flags: np.ndarray) -> dict:
    """Detail rank of the outliers (0 = flattest patch) against the same positions elsewhere."""
    own, elsewhere = at_outliers(ranks, flags)
    return {
        "outliers": mean_interval(own),
        "same_position": mean_interval(elsewhere),
        "difference": mean_interval(own - elsewhere),
        "p": sign_flip_p(own - elsewhere),
    }


def _positions(flags: np.ndarray, frequency: np.ndarray) -> dict:
    """How well an outlier's position in one photo predicts outliers in the others."""
    grid = round(len(frequency) ** 0.5)
    fixed = np.flatnonzero(frequency >= FIXED_FREQUENCY)
    return {
        "repeat_rate": mean_interval(at_outliers(flags.astype(float), flags)[1]),
        "chance": frequency.mean(),
        "fixed": [
            {"row": int(p // grid), "col": int(p % grid), "frequency": frequency[p]} for p in fixed
        ],
        "share_at_fixed": flags[:, fixed].sum() / flags.sum() if flags.any() else None,
        "frequency": frequency.reshape(grid, grid),
    }


def _attention(last: np.ndarray, norms: np.ndarray, flags: np.ndarray) -> dict:
    """Last-block attention over patches, and the history of the patch that receives the most."""
    share = last / last.sum(axis=1, keepdims=True)
    late = flags[:, -2]
    present = late.any(axis=1)
    images = np.arange(len(last))
    top = share.argmax(axis=1)
    top_was_outlier = flags[images, :, top]
    others = (late.sum(axis=0)[top] - late[images, top]) / (len(late) - 1)
    return {
        "outlier_share": mean_interval((share * late).sum(axis=1)[present]),
        "outlier_area": mean_interval(late.mean(axis=1)[present]),
        "top_share_with_outliers": mean_interval(share.max(axis=1)[present]),
        "top_share_without_outliers": mean_interval(share.max(axis=1)[~present]),
        "top_is_outlier": mean_interval(top_was_outlier[present, -2]),
        "top_is_outlier_same_position": mean_interval(others[present]),
        "top_was_outlier_by_block": top_was_outlier[present].mean(axis=0)
        if present.any()
        else None,
        "top_norm_rank_last_block": mean_interval(
            percentile_rank(norms[:, -1])[images, top][present]
        ),
    }


def _other_input(flags: np.ndarray, photo_flags: np.ndarray) -> dict:
    """Outliers on other inputs, judged by the norm threshold of the photos."""
    grid = round(flags.shape[1] ** 0.5)
    fixed = photo_flags.mean(axis=0) >= FIXED_FREQUENCY
    mirrored = fixed.reshape(grid, grid)[:, ::-1].ravel()
    return {
        "outliers_per_image": mean_interval(flags.sum(axis=1)),
        "images_with_outliers": int(flags.any(axis=1).sum()),
        "frequency_at_fixed": flags[:, fixed].mean() if fixed.any() else None,
        "frequency_at_mirrored_fixed": flags[:, mirrored].mean() if fixed.any() else None,
        "frequency": flags.mean(axis=0).reshape(grid, grid),
    }


def _onset(flags: np.ndarray) -> dict:
    rates = flags.mean(axis=2)
    resampled = [onset(row) for row in _resample(rates)]
    found = [block for block in resampled if block is not None]
    low, high = np.percentile(found, [2.5, 97.5]) if found else (None, None)
    return {"block": onset(rates.mean(axis=0)), "low": low, "high": high}


def _per_block(values: np.ndarray) -> dict[str, np.ndarray]:
    low, high = np.percentile(_resample(values), [2.5, 97.5], axis=0)
    return {"mean": values.mean(axis=0), "low": low, "high": high}


def _spread(values: np.ndarray) -> dict[str, np.ndarray]:
    low, middle, high = np.percentile(values, [10, 50, 90], axis=0)
    return {"p10": low, "median": middle, "p90": high}


def _resample(values: np.ndarray) -> np.ndarray:
    """Means over images drawn with replacement, [resamples, columns]."""
    n = len(values)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), RESAMPLES)
    return weights @ values.astype(float) / n


def _adjust_p_values(models: dict) -> None:
    tests = [
        test
        for model in models.values()
        for subset in model["detail_rank"].values()
        for test in subset.values()
        if test["p"] is not None
    ]
    for test, adjusted in zip(tests, holm([test["p"] for test in tests]), strict=True):
        test["p_holm"] = adjusted


def _to_json(value):
    """Plain types with four significant digits."""
    if isinstance(value, dict):
        return {key: _to_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_to_json(item) for item in value]
    if isinstance(value, float | np.floating):
        return float(f"{value:.4g}")
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True, help="folder for the measurements")
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    collect(args.raw, list(MODELS))
    summary = _to_json(summarise(args.raw, list(MODELS)))
    args.output.write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
