"""Does moving register-neuron activations to an extra token clean up DINOv2-L?

Follows Algorithms 1 and 2 of arXiv 2506.08010, plus the sparsity filter from the authors' public
code (see `find_register_neurons`). Paper and code disagree on the number of neurons for DINOv2-L
(45 and 50); this uses 50. Their photos are 224 pixels wide, ours 336.

    VIT_DATA=... uv run --group experiments python -m experiments.test_time_registers

Measurements are saved next to the dataset, so an interrupted run resumes and a finished one only
redoes the summary and figures. Delete that folder after changing the method.
"""

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter
from PIL import Image
from torch.nn import functional as F

from experiments.dataset import dataset_path, image_pool, read
from vitlens.heatmaps import raw_attention
from vitlens.models import ViT, load, square_crop
from vitlens.registers import Neuron, find_register_neurons, test_time_register
from vitlens.trace import trace

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "experiments" / "results" / "test_time_registers.json"
MAPS_FIGURE = ROOT / "assets" / "test_time_registers_maps.png"
METRICS_FIGURE = ROOT / "assets" / "test_time_registers_metrics.png"

SEED = 0
DETECTION_IMAGES = 100
TEST_IMAGES = 300
# Localisation differences are small, so it also uses these, except for the random neurons.
EXTRA_IMAGES = 700
SWEEP_IMAGES = 50
TOP_K = 50
SWEEP = (5, 10, 25, 50, 100)
RANDOM_DRAWS = 5
BATCH = 8
OUTLIER_BLOCK = 22  # Second to last. Outlier norms collapse in the last block.
OUTLIER_NORM = 150
MASK_SIZE = 224
RESAMPLES = 10_000

FIXED_SCALE = 0.01  # An even spread over 576 patches is 0.17% each.
ACCENT, NEUTRAL, MUTED = "#257de0", "#8a8a8a", "#666666"

Measurement = dict[str, np.ndarray]


def main() -> None:
    path = dataset_path()
    cache = path.parent / "test_time_registers"
    cache.mkdir(exist_ok=True)
    pool = image_pool(path)
    chosen = np.random.default_rng(SEED).permutation(len(pool))
    records = [pool[index] for index in chosen[: DETECTION_IMAGES + TEST_IMAGES + EXTRA_IMAGES]]
    detection, test = records[:DETECTION_IMAGES], records[DETECTION_IMAGES:]

    vit = load("dinov2")
    with h5py.File(path, "r") as file:
        detection_pixels = [vit.preprocess(read(file, r.index)[0]).cpu() for r in detection]
        test_pixels = [vit.preprocess(read(file, r.index)[0]).cpu() for r in test]
        masks = np.stack([load_mask(read(file, r.index)[1]) for r in test])

    detected = cached(cache / "detection.npz", lambda: measure(vit, detection_pixels))
    neurons = find_neurons(vit, detection_pixels, cache / "neurons.json")
    edits = {"empty": [], "moved": neurons[:TOP_K]}
    for draw in range(RANDOM_DRAWS):
        edits[f"random_{draw}"] = random_neurons(vit, neurons[:TOP_K], draw)

    first, extra = test_pixels[:TEST_IMAGES], test_pixels[TEST_IMAGES:]
    runs = {"original": cached(cache / "original.npz", lambda: measure(vit, first))}
    for name, chosen_neurons in edits.items():
        with test_time_register(vit, chosen_neurons):
            runs[name] = cached(cache / f"{name}.npz", lambda: measure(vit, first))
    sweep = {}
    for top_k in SWEEP:
        with test_time_register(vit, neurons[:top_k]):
            sweep[top_k] = cached(
                cache / f"sweep_{top_k}.npz", lambda: measure(vit, test_pixels[:SWEEP_IMAGES])
            )
    trained = load("dinov2_reg")
    runs["trained"] = cached(cache / "trained.npz", lambda: measure(trained, first))

    more = {
        "original": cached(cache / "original_extra.npz", lambda: measure(vit, extra)),
        "trained": cached(cache / "trained_extra.npz", lambda: measure(trained, extra)),
    }
    for name in ("empty", "moved"):
        with test_time_register(vit, edits[name]):
            more[name] = cached(cache / f"{name}_extra.npz", lambda: measure(vit, extra))
    attention = {
        name: np.concatenate([run["attention"], more[name]["attention"]])
        if name in more
        else run["attention"]
        for name, run in runs.items()
    }
    # Tells a better map apart from one that only lost its hot patch.
    norms = np.concatenate([runs["original"]["norms"], more["original"]["norms"]])
    attention["blanked"] = blank_outliers(attention["original"], norms)

    results = summarise(runs, sweep, attention, masks)
    results["detection"] = {
        "images": len(detection),
        "images_with_outliers": int((detected["norms"] > OUTLIER_NORM).any(axis=1).sum()),
    }
    results["neurons"] = neurons[:TOP_K]
    results["detection_ids"] = [record.image_id for record in detection]
    results["test_ids"] = [record.image_id for record in test]
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")

    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    draw_maps(vit, trained, neurons[:TOP_K])
    draw_metrics(results)


def cached(path: Path, compute) -> Measurement:
    if not path.exists():
        print(f"measuring {path.stem}", flush=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, **compute())
        partial.rename(path)
    with np.load(path) as saved:
        return dict(saved)


def find_neurons(vit: ViT, images: list[torch.Tensor], path: Path) -> list[Neuron]:
    if not path.exists():
        on_device = (pixels.to(vit.device) for pixels in images)
        path.write_text(json.dumps(find_register_neurons(vit, on_device, top_k=max(SWEEP))))
    return [tuple(neuron) for neuron in json.loads(path.read_text())]


def random_neurons(vit: ViT, neurons: list[Neuron], seed: int) -> list[Neuron]:
    """As many neurons per block as in `neurons`, drawn from the others in that block."""
    rng = np.random.default_rng(seed)
    drawn = []
    for block in sorted({block for block, _ in neurons}):
        real = [index for other, index in neurons if other == block]
        others = np.setdiff1d(np.arange(vit.model.blocks[block].mlp.fc1.out_features), real)
        drawn += [(block, int(i)) for i in rng.choice(others, len(real), replace=False)]
    return drawn


@torch.no_grad()
def measure(vit: ViT, images: list[torch.Tensor]) -> Measurement:
    """Per image: patch norms after OUTLIER_BLOCK, last-block CLS attention, final CLS token.

    `attention` holds the head mean over patches, before renormalising. A full trace would copy
    every layer's attention, which is far slower.
    """
    blocks, captured = vit.model.blocks, {}
    handles = [
        blocks[OUTLIER_BLOCK].register_forward_hook(
            lambda *call: captured.update(tokens=call[-1][:, vit.num_prefix :])
        ),
        blocks[-1].attn.attn_drop.register_forward_hook(
            lambda *call: captured.update(attention=call[-1][:, :, 0].mean(dim=1))
        ),
    ]
    found = {"norms": [], "attention": [], "cls": []}
    try:
        for start in range(0, len(images), BATCH):
            batch = torch.cat(images[start : start + BATCH]).to(vit.device)
            cls = vit.model.forward_features(batch)[:, 0]
            attention = captured["attention"]
            found["norms"].append(captured["tokens"].norm(dim=-1).cpu())
            found["attention"].append(attention[:, vit.num_prefix :].cpu())
            found["cls"].append(cls.cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(batches).numpy() for name, batches in found.items()}


def load_mask(mask: Image.Image) -> np.ndarray:
    resized = square_crop(mask).resize((MASK_SIZE, MASK_SIZE), Image.Resampling.NEAREST)
    return np.asarray(resized)[..., 0] > 0


def blank_outliers(attention: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Give outlier patches the median attention of their image."""
    return np.where(norms > OUTLIER_NORM, np.median(attention, axis=1, keepdims=True), attention)


def image_metrics(run: Measurement, original: Measurement) -> dict[str, np.ndarray]:
    """One value per image for every metric that needs no mask."""
    norms, attention = run["norms"], run["attention"]
    median = np.median(norms)
    return {
        "max_norm": norms.max(axis=1),
        "max_norm_over_median": norms.max(axis=1) / median,
        "outliers_over_150": (norms > OUTLIER_NORM).sum(axis=1),
        "outliers_over_2x_median": (norms > 2 * median).sum(axis=1),
        "largest_patch_share": attention.max(axis=1) / attention.sum(axis=1),
        "cls_cosine": cosine(run["cls"], original["cls"]),
    }


def mask_metrics(attention: np.ndarray, masks: np.ndarray) -> dict[str, np.ndarray]:
    """Per image: average precision, and [foreground, background] intersections and unions.

    Skips images whose object lies outside the crop.
    """
    visible = masks.any(axis=(1, 2))
    grid = int(attention.shape[1] ** 0.5)
    precision, overlap = [], []
    for values, mask in zip(attention[visible], masks[visible], strict=True):
        small = torch.from_numpy(values).reshape(1, 1, grid, grid)
        heatmap = F.interpolate(small, size=mask.shape, mode="bilinear")[0, 0].numpy()
        precision.append(average_precision(heatmap, mask))
        guess = heatmap > heatmap.mean()
        overlap.append(
            [
                (guess & mask).sum(),
                (~guess & ~mask).sum(),
                (guess | mask).sum(),
                (~guess | ~mask).sum(),
            ]
        )
    return {"average_precision": np.array(precision), "overlap": np.array(overlap)}


def average_precision(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """Mean precision at each foreground pixel, going from hottest to coldest."""
    hits = mask.ravel()[np.argsort(-heatmap.ravel(), kind="stable")]
    ranks = np.flatnonzero(hits) + 1
    return float((np.arange(1, len(ranks) + 1) / ranks).mean())


def summarise(
    runs: dict[str, Measurement],
    sweep: dict[int, Measurement],
    attention: dict[str, np.ndarray],
    masks: np.ndarray,
) -> dict:
    metrics = {name: image_metrics(run, runs["original"]) for name, run in runs.items()}
    # A different model, so its CLS token lives in another space.
    del metrics["trained"]["cls_cosine"]
    for name, maps in attention.items():
        metrics.setdefault(name, {}).update(mask_metrics(maps, masks[: len(maps)]))
    draws = [metrics.pop(f"random_{draw}") for draw in range(RANDOM_DRAWS)]
    metrics["random"] = {key: np.mean([d[key] for d in draws], axis=0) for key in draws[0]}

    grid = np.linspace(-1, 1, MASK_SIZE)
    centre = np.exp(-(grid[:, None] ** 2 + grid[None] ** 2) / (2 * 0.5**2))
    visible = masks[masks.any(axis=(1, 2))]
    centre_precision = np.array([average_precision(centre, mask) for mask in visible])
    cls = runs["original"]["cls"]
    rng = np.random.default_rng(SEED)

    return {
        "settings": {
            "top_k": TOP_K,
            "outlier_block": OUTLIER_BLOCK,
            "outlier_norm": OUTLIER_NORM,
            "random_draws": RANDOM_DRAWS,
            "seed": SEED,
            "interval": f"95% bootstrap over images, {RESAMPLES} resamples",
        },
        "conditions": {name: describe(values) for name, values in metrics.items()},
        "random_draws": [
            {key: float(np.mean(d[key])) for key in d if key != "overlap"} for d in draws
        ],
        "paired_differences": {
            f"moved_minus_{other}": {
                key: interval(paired_difference(metrics["moved"][key], metrics[other][key]))
                for key in metrics["moved"]
                if key in metrics[other] and key != "overlap"
            }
            | {"miou": miou_interval(metrics["moved"]["overlap"], metrics[other]["overlap"])}
            for other in ("original", "blanked", "empty", "random", "trained")
        },
        "sweep": {
            "images": SWEEP_IMAGES,
            "top_k": {
                top_k: describe(image_metrics(run, {"cls": runs["original"]["cls"][:SWEEP_IMAGES]}))
                for top_k, run in sweep.items()
            },
        },
        "references": {
            "cls_cosine_between_different_images": interval(
                cosine(cls, np.roll(cls[rng.permutation(len(cls))], 1, axis=0))
            ),
            "centre_prior_average_precision": interval(centre_precision),
            "foreground_fraction": interval(visible.mean(axis=(1, 2))),
        },
    }


def describe(metrics: dict[str, np.ndarray]) -> dict:
    described = {key: interval(values) for key, values in metrics.items() if key != "overlap"}
    if "overlap" in metrics:
        described["miou"] = miou_interval(metrics["overlap"])
    return described


def paired_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image difference. The shorter array covers the first images of the longer one."""
    count = min(len(a), len(b))
    return a[:count] - b[:count]


def interval(values: np.ndarray) -> dict[str, float]:
    """Mean over images with its bootstrap interval."""
    means = np.concatenate([values[rows].mean(axis=1) for rows in resamples(len(values))])
    return with_bounds(values.mean(), means, len(values))


def miou_interval(overlap: np.ndarray, minus: np.ndarray | None = None) -> dict[str, float]:
    """mIoU with counts pooled over images, or its difference from another condition."""

    def miou(counts):
        return (counts[..., :2] / counts[..., 2:]).mean(axis=-1)

    def score(rows):
        value = miou(overlap[rows].sum(axis=-2))
        return value if minus is None else value - miou(minus[rows].sum(axis=-2))

    count = len(overlap) if minus is None else min(len(overlap), len(minus))
    resampled = np.concatenate([score(rows) for rows in resamples(count)])
    return with_bounds(score(np.arange(count)), resampled, count)


def resamples(count: int):
    """Image indices for each bootstrap resample, in chunks. The same every time, so paired."""
    rng = np.random.default_rng(SEED)
    for _ in range(10):
        yield rng.integers(count, size=(RESAMPLES // 10, count))


def with_bounds(value: float, resampled: np.ndarray, count: int) -> dict[str, float]:
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {"mean": float(value), "low": float(low), "high": float(high), "n": count}


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def draw_maps(vit: ViT, trained: ViT, neurons: list[Neuron]) -> None:
    """Last-block CLS attention on the sample photos, on each map's own scale and on a fixed one."""
    images = [Image.open(path) for path in sorted((ROOT / "samples").glob("*.jpg"))]
    columns = {
        "DINOv2-L": [],
        "One token added,\n50 neurons moved": [],
        "Trained with\nregisters": [],
    }
    for image in images:
        pixels = vit.preprocess(image)
        before = attention_share(vit, pixels)
        with test_time_register(vit, neurons):
            after = attention_share(vit, pixels)
        for maps, share in zip(
            columns.values(), (before, after, attention_share(trained, pixels)), strict=True
        ):
            maps.append(share)

    cell, count = 1.45, len(columns)
    fig, axes = plt.subplots(
        len(images),
        2 * count + 2,
        figsize=(cell * (2 * count + 1.15), cell * len(images) + 2.2),
        gridspec_kw={"width_ratios": [1] * (count + 1) + [0.12] + [1] * count},
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.885, bottom=0.075, wspace=0.04, hspace=0.18)
    for ax in axes.flat:
        ax.set_axis_off()
    for row, image in enumerate(images):
        axes[row, 0].imshow(square_crop(image))
        for column, maps in enumerate(columns.values(), start=1):
            own, fixed = axes[row, column], axes[row, column + count + 1]
            own.imshow(maps[row], cmap="viridis", vmin=0)
            own.text(
                0.5,
                -0.03,
                f"max {maps[row].max():.1%}",
                transform=own.transAxes,
                ha="center",
                va="top",
                fontsize=9,
            )
            shown = fixed.imshow(maps[row], cmap="viridis", vmin=0, vmax=FIXED_SCALE)
    axes[0, 0].set_title("Photo", fontsize=10)
    for column, name in enumerate(columns, start=1):
        axes[0, column].set_title(name, fontsize=10)
        axes[0, column + count + 1].set_title(name, fontsize=10)

    left, right = (
        (axes[0, start].get_position().x0 + axes[0, start + count - 1].get_position().x1) / 2
        for start in (1, count + 2)
    )
    fig.text(left, 0.96, "Each map on its own scale", ha="center", fontsize=12, weight="bold")
    fig.text(right, 0.96, "All maps on one scale", ha="center", fontsize=12, weight="bold")
    fig.text(
        left,
        0.035,
        "max: largest share of the patch attention on one patch",
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
    )
    bar = fig.colorbar(
        shown, cax=fig.add_axes((right - 0.13, 0.045, 0.26, 0.012)), orientation="horizontal"
    )
    bar.set_ticks([0, FIXED_SCALE], labels=["0", f"{FIXED_SCALE:.0%} or more"])
    bar.ax.tick_params(labelsize=9, colors=MUTED, length=0)
    bar.outline.set_visible(False)
    fig.savefig(MAPS_FIGURE, dpi=150)
    plt.close(fig)


def attention_share(vit: ViT, pixels: torch.Tensor) -> torch.Tensor:
    heatmap = raw_attention(trace(vit, pixels), vit)
    return heatmap / heatmap.sum()


def draw_metrics(results: dict) -> None:
    labels = {
        "original": "DINOv2-L",
        "empty": "Empty token added",
        "random": "50 random neurons moved",
        "moved": "50 register neurons moved",
        "trained": "Trained with registers",
    }
    panels = {
        "max_norm_over_median": ("Largest patch norm\n(times the median)", "{:.1f}"),
        "largest_patch_share": ("Largest share of attention\non one patch", "{:.1%}"),
        "cls_cosine": ("Image output: cosine\nto DINOv2-L", "{:.3f}"),
        "average_precision": ("Object localisation\n(average precision)", "{:.3f}"),
    }
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.6), sharey=True)
    for ax, (metric, (title, style)) in zip(axes, panels.items(), strict=True):
        for row, name in enumerate(labels):
            entry = results["conditions"][name].get(metric)
            if entry is None:
                ax.text(0.5, row, "different model", ha="center", va="center", color=MUTED,
                        fontsize=9, transform=ax.get_yaxis_transform())  # fmt: skip
                continue
            color = ACCENT if name == "moved" else NEUTRAL
            ax.plot([entry["low"], entry["high"]], [row, row], color=color, linewidth=2)
            ax.plot(entry["mean"], row, "o", color=color, markersize=7)
            ax.annotate(style.format(entry["mean"]), (entry["mean"], row), (0, 8),
                        textcoords="offset points", ha="center", fontsize=9)  # fmt: skip
        counts = sorted({c[metric]["n"] for c in results["conditions"].values() if metric in c})
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel(f"n = {' to '.join(map(str, counts))} photos", fontsize=9, color=MUTED)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        ax.margins(x=0.15)
    for ax in axes[:2]:
        ax.set_xlim(left=0)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_yticks(range(len(labels)), labels.values(), fontsize=10, color="#191919")
    axes[0].set_ylim(len(labels) - 0.6, -0.7)
    fig.tight_layout(w_pad=2)
    fig.savefig(METRICS_FIGURE, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
