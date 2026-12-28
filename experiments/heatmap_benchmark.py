"""Benchmark heatmaps on vit, deit3 and clip with ImageNet-Segmentation masks.

Two separate questions: which map finds the object (localisation), and which map reflects what the
classifier uses (faithfulness)? Set VIT_DATA to the dataset, then:

    uv run --group experiments python -m experiments.heatmap_benchmark --work DIR

DIR holds one small file per image and must stay outside the repo. A rerun skips finished images.
"""

import argparse
import hashlib
import json
import subprocess
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from timm.data import ImageNetInfo
from torchvision.transforms import functional as TF

from experiments.dataset import Record, dataset_path, read, records
from experiments.heatmap_metrics import (
    average_precision,
    confusion,
    curve_area,
    mean_iou,
    perturbation_curves,
    ranking,
    upsample,
)
from vitlens.heatmaps import grad_rollout, legrad, raw_attention, rollout
from vitlens.models import ViT, load, square_crop
from vitlens.trace import trace

ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "experiments" / "results" / "heatmap_benchmark.json"

MODEL_KEYS = ("vit", "deit3", "clip")
MAPS = {
    "raw_attention": raw_attention,
    "rollout": rollout,
    "grad_rollout": grad_rollout,
    "legrad": legrad,
}
CLASS_MAPS = ("grad_rollout", "legrad")  # the maps that depend on the class explained
METHODS = (*MAPS, "centre_prior", "random")

SEED = 0
SIZE, GRID = 224, 14
RANDOM_DRAWS = 5
RESAMPLES = 10_000
LOCALISATION_IMAGES, FAITHFULNESS_IMAGES, BLACK_FILL_IMAGES = 1000, 200, 50
IMAGENET_MEAN = (0.485, 0.456, 0.406)
BLUR_SIGMA = 10


def object_mask(file: h5py.File, index: int) -> np.ndarray:
    _, mask = read(file, index)
    size = (SIZE, SIZE)
    return np.asarray(square_crop(mask).convert("L").resize(size, Image.Resampling.NEAREST)) > 0


def choose_images(file: h5py.File, all_records: list[Record]) -> tuple[list[int], dict[int, int]]:
    """Random sample for the main results, and the class of every image with an ImageNet-1k label.

    Images whose object is lost by the crop are skipped.
    """
    synsets = {synset: i for i, synset in enumerate(ImageNetInfo().label_names())}
    large = [record.index for record in all_records if record.short_side >= SIZE]
    shuffled = np.random.default_rng(SEED).permutation(large).tolist()
    sample = []
    for index in shuffled:
        if object_mask(file, index).any():
            sample.append(index)
        if len(sample) == LOCALISATION_IMAGES:
            break
    labels = {
        record.index: synsets[record.synset]
        for record in all_records
        if record.synset in synsets and object_mask(file, record.index).any()
    }
    return sample, labels


def centre_prior() -> np.ndarray:
    """Gaussian around the image centre, sigma a quarter of the image side."""
    offset = (np.arange(GRID) + 0.5) / GRID - 0.5
    return np.exp(-(offset[:, None] ** 2 + offset**2) / (2 * 0.25**2))


def random_maps(index: int) -> np.ndarray:
    return np.random.default_rng([SEED, index]).random((RANDOM_DRAWS, GRID, GRID))


def model_maps(vit: ViT, pixels: torch.Tensor, label: int | None) -> dict[str, np.ndarray]:
    """Every method for the predicted class, plus `<method>_label` for the true class if known."""
    with torch.inference_mode():
        predicted = int(vit.model(pixels).argmax())
    result = trace(vit, pixels, grad_target=predicted)
    maps = {name: method(result, vit) for name, method in MAPS.items()}
    if label is not None:
        if label != predicted:
            result = trace(vit, pixels, grad_target=label)
        maps |= {f"{name}_label": MAPS[name](result, vit) for name in CLASS_MAPS}
    return {"predicted": np.array(predicted)} | {name: m.numpy() for name, m in maps.items()}


def faithfulness_curves(
    vit: ViT, pixels: torch.Tensor, maps: dict[str, np.ndarray], index: int, *, black: bool
) -> dict[str, np.ndarray]:
    """Predicted-class probability at each step, [methods, steps]. Uses one random draw."""
    rng = np.random.default_rng([SEED, index, 1])
    heatmaps = [*(maps[name] for name in MAPS), centre_prior(), random_maps(index)[0]]
    orders = [ranking(heatmap, rng) for heatmap in heatmaps]
    target = int(maps["predicted"])

    @torch.inference_mode()
    def predict(batch: torch.Tensor) -> torch.Tensor:
        return vit.model(batch).softmax(dim=-1)[:, target]

    def curves(fill: torch.Tensor, reveal: bool) -> np.ndarray:
        return perturbation_curves(predict, pixels, fill, orders, GRID, reveal=reveal)

    result = {
        "deletion": curves(colour_fill(vit, IMAGENET_MEAN), False),
        "insertion": curves(blurred(pixels), True),
    }
    if black:
        result["deletion_black"] = curves(colour_fill(vit, (0, 0, 0)), False)
    return result


def colour_fill(vit: ViT, rgb: tuple[float, float, float]) -> torch.Tensor:
    config = vit.model.pretrained_cfg
    colour = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
    fill = TF.normalize(colour.expand(3, SIZE, SIZE), config["mean"], config["std"])
    return fill.unsqueeze(0).to(vit.device)


def blurred(pixels: torch.Tensor) -> torch.Tensor:
    return TF.gaussian_blur(pixels, kernel_size=6 * BLUR_SIGMA + 1, sigma=BLUR_SIGMA)


def cached(path: Path, compute) -> dict[str, np.ndarray]:
    """Load `path`, or compute and store it. A killed run never leaves half a file."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with partial.open("wb") as file:
            np.savez(file, **compute())
        partial.replace(path)
    with np.load(path) as saved:
        return dict(saved)


def measure(
    file: h5py.File, work: Path, key: str, indices: list[int], labels: dict[int, int]
) -> None:
    """Store the maps of every image, and the curves of the first ones."""
    vit = load(key)
    for position, index in enumerate(indices):
        pixels = vit.preprocess(read(file, index)[0])
        maps = cached(
            work / key / f"maps_{index}.npz", lambda: model_maps(vit, pixels, labels.get(index))
        )
        if position < FAITHFULNESS_IMAGES:
            black = position < BLACK_FILL_IMAGES
            cached(
                work / key / f"curves_{index}.npz",
                lambda: faithfulness_curves(vit, pixels, maps, index, black=black),
            )
        if (position + 1) % 50 == 0:
            print(f"{key}: {position + 1} of {len(indices)} images", flush=True)


def code_version() -> str:
    """Hash of the code behind the saved maps and curves, so that old ones are never reused."""
    digest = hashlib.sha256()
    for name in (
        "vitlens/models.py",
        "vitlens/trace.py",
        "vitlens/heatmaps.py",
        "experiments/heatmap_benchmark.py",
        "experiments/heatmap_metrics.py",
    ):
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()[:12]


def localisation_scores(maps: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """[maps, 5]: average precision, then the pixel confusion."""
    scores = [upsample(heatmap, SIZE) for heatmap in maps]
    return np.array([[average_precision(s, mask), *confusion(s, mask)] for s in scores])


def localise(
    file: h5py.File, work: Path, key: str, indices: list[int], suffix: str = ""
) -> np.ndarray:
    """[images, methods, 5]. Class-dependent maps use the predicted class unless suffix="_label"."""
    rows = []
    for index in indices:
        with np.load(work / key / f"maps_{index}.npz") as maps:
            names = [name + suffix if name in CLASS_MAPS else name for name in MAPS]
            heatmaps = np.stack([*(maps[name] for name in names), centre_prior()])
        scores = localisation_scores(
            np.concatenate([heatmaps, random_maps(index)]), object_mask(file, index)
        )
        rows.append(average_random_draws(scores))
    return np.array(rows)


def average_random_draws(scores: np.ndarray) -> np.ndarray:
    """Rows are the methods with random last, once per draw."""
    return np.concatenate([scores[:-RANDOM_DRAWS], scores[-RANDOM_DRAWS:].mean(0, keepdims=True)])


def curve_areas(work: Path, key: str, indices: list[int], kind: str) -> np.ndarray:
    """[images, methods]"""
    rows = []
    for index in indices:
        with np.load(work / key / f"curves_{index}.npz") as curves:
            rows.append(curve_area(curves[kind]))
    return np.array(rows)


def bootstrap_means(values: np.ndarray) -> np.ndarray:
    """Means of [images, ...] over resampled images, [RESAMPLES, ...]."""
    n = len(values)
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    return np.tensordot(counts / n, values, axes=1)


def interval(resampled: np.ndarray) -> list[float]:
    return np.percentile(resampled, [2.5, 97.5]).round(4).tolist()


def compare_methods(estimates: np.ndarray, resampled: np.ndarray) -> dict:
    """Scores with intervals, and the paired difference of every two methods.

    `estimates` is [methods] and `resampled` is [RESAMPLES, methods], on the same images.
    """
    scores = {
        name: {"mean": round(float(estimates[i]), 4), "ci": interval(resampled[:, i])}
        for i, name in enumerate(METHODS)
    }
    pairs = []
    for a, b in combinations(range(len(METHODS)), 2):
        difference = resampled[:, a] - resampled[:, b]
        tail = min((difference <= 0).sum(), (difference >= 0).sum())
        pairs.append(
            {
                "a": METHODS[a],
                "b": METHODS[b],
                "a_minus_b": round(float(estimates[a] - estimates[b]), 4),
                "ci": interval(difference),
                "p": min(1.0, 2 * (int(tail) + 1) / (RESAMPLES + 1)),
            }
        )
    return {"scores": scores, "pairs": pairs}


def compare_means(values: np.ndarray) -> dict:
    """`compare_methods` for per-image scores [images, methods]."""
    return {"n": len(values)} | compare_methods(values.mean(axis=0), bootstrap_means(values))


def add_holm(results: dict[str, dict]) -> dict[str, dict]:
    """Add Holm-corrected p values over all pairs and models of one metric."""
    pairs = sorted((pair for r in results.values() for pair in r["pairs"]), key=lambda x: x["p"])
    adjusted = 0.0
    for rank, pair in enumerate(pairs):
        adjusted = max(adjusted, min(1.0, pair["p"] * (len(pairs) - rank)))
        pair["p_holm"] = round(adjusted, 5)
    return results


def object_offsets(file: h5py.File, indices: list[int]) -> np.ndarray:
    """Distance from the image centre to the object's centroid, in image sides."""
    centres = [np.argwhere(object_mask(file, index)).mean(axis=0) for index in indices]
    return np.linalg.norm((np.array(centres) + 0.5) / SIZE - 0.5, axis=1)


def summarise(file: h5py.File, work: Path, sample: list[int], labels: dict[int, int]) -> dict:
    offsets = object_offsets(file, sample)
    centred = offsets <= np.median(offsets)
    metrics = {
        name: {}
        for name in (
            "average_precision",
            "average_precision_centred_objects",
            "average_precision_off_centre_objects",
            "mean_iou",
            "pixel_accuracy",
            "average_precision_true_class",
            "average_precision_mispredicted_true_class",
            "average_precision_mispredicted_predicted_class",
            "deletion",
            "insertion",
            "deletion_first_images",
            "deletion_black_first_images",
        )
    }
    for key in MODEL_KEYS:
        scores = localise(file, work, key, sample)
        precision, pixels = scores[..., 0], scores[..., 1:]
        metrics["average_precision"][key] = compare_means(precision)
        metrics["average_precision_centred_objects"][key] = compare_means(precision[centred])
        metrics["average_precision_off_centre_objects"][key] = compare_means(precision[~centred])
        metrics["mean_iou"][key] = {"n": len(sample)} | compare_methods(
            mean_iou(pixels.mean(axis=0)), mean_iou(bootstrap_means(pixels))
        )
        metrics["pixel_accuracy"][key] = compare_means(pixels[..., 0] + pixels[..., 3])

        labelled = list(labels)
        wrong = np.array([predicted_class(work, key, i) != labels[i] for i in labelled])
        true_class = localise(file, work, key, labelled, "_label")[..., 0]
        missed = [index for index, is_wrong in zip(labelled, wrong, strict=True) if is_wrong]
        metrics["average_precision_true_class"][key] = compare_means(true_class)
        metrics["average_precision_mispredicted_true_class"][key] = compare_means(true_class[wrong])
        metrics["average_precision_mispredicted_predicted_class"][key] = compare_means(
            localise(file, work, key, missed)[..., 0]
        )

        first = sample[:BLACK_FILL_IMAGES]
        for name, kind, indices in (
            ("deletion", "deletion", sample[:FAITHFULNESS_IMAGES]),
            ("insertion", "insertion", sample[:FAITHFULNESS_IMAGES]),
            ("deletion_first_images", "deletion", first),
            ("deletion_black_first_images", "deletion_black", first),
        ):
            metrics[name][key] = compare_means(curve_areas(work, key, indices, kind))
    return {name: add_holm(results) for name, results in metrics.items()}


def predicted_class(work: Path, key: str, index: int) -> int:
    with np.load(work / key / f"maps_{index}.npz") as maps:
        return int(maps["predicted"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True, help="cache folder outside the repo")
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(ROOT):
        parser.error("--work must be outside the repo")

    path = dataset_path()
    all_records = records(path)
    work = args.work / code_version()
    with h5py.File(path, "r") as file:
        sample, labels = choose_images(file, all_records)
        # The labelled images only answer the side question about the true class, so they go last.
        indices = [*sample, *(index for index in labels if index not in set(sample))]
        for key in MODEL_KEYS:
            measure(file, work, key, indices, labels)
        metrics = summarise(file, work, sample, labels)

    ids = {record.index: record.image_id for record in all_records}
    commit = ["git", "log", "-1", "--format=%H", "--", "vitlens"]
    result = {
        "settings": {
            "models": MODEL_KEYS,
            "methods": METHODS,
            "seed": SEED,
            "bootstrap_resamples": RESAMPLES,
            "random_draws": RANDOM_DRAWS,
            "insertion_blur_sigma_pixels": BLUR_SIGMA,
            "vitlens_commit": subprocess.check_output(commit, cwd=ROOT, text=True).strip(),
        },
        "metrics": metrics,
        "image_ids": [ids[index] for index in sample],
        "labelled_image_ids": [ids[index] for index in labels],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
