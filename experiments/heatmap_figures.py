"""Draw the heatmap benchmark figures from its saved results and the sample photos."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from PIL import Image
from timm.data import ImageNetInfo

from experiments.heatmap_benchmark import MAPS, MODEL_KEYS, OUTPUT, ROOT
from vitlens.heatmaps import normalize
from vitlens.models import MODELS, load, square_crop
from vitlens.trace import trace

ASSETS = ROOT / "assets"
INK, SECONDARY, GRID_LINE = "#191919", "#666666", "#e7e7e7"
COLOURS = dict(zip(MODEL_KEYS, ("#257de0", "#f47230", "#00b894"), strict=True))
MARKERS = dict(zip(MODEL_KEYS, "osD", strict=True))
LABELS = {
    "legrad": "LeGrad",
    "grad_rollout": "Gradient rollout",
    "raw_attention": "Raw attention",
    "rollout": "Rollout",
    "random": "Random",
}
# metric, panel title, whether a higher score is better
PANELS = (
    ("average_precision", "Finds the object\naverage precision", True),
    ("deletion", "Reflects the classifier: deletion\ndrop in area under the curve", False),
    ("insertion", "Reflects the classifier: insertion\ngain in area under the curve", True),
)


def gain_over_centre(result: dict, method: str, higher_is_better: bool) -> tuple[float, ...]:
    """(gain, low, high) of a method over the centre prior, positive when the method is better."""
    for pair in result["pairs"]:
        if {pair["a"], pair["b"]} == {method, "centre_prior"}:
            sign = 1 if (pair["a"] == method) == higher_is_better else -1
            low, high = sorted(sign * bound for bound in pair["ci"])
            return sign * pair["a_minus_b"], low, high
    raise KeyError(method)


def draw_panel(ax: Axes, results: dict, title: str, higher_is_better: bool) -> None:
    for row, method in enumerate(LABELS):
        for offset, key in zip((-0.22, 0, 0.22), MODEL_KEYS, strict=True):
            gain, low, high = gain_over_centre(results[key], method, higher_is_better)
            ax.plot([low, high], [row + offset] * 2, color=COLOURS[key], lw=2)
            ax.plot(
                gain,
                row + offset,
                MARKERS[key],
                color=COLOURS[key],
                ms=7,
                mec="white",
                mew=1,
                zorder=3,
            )
    ax.axvline(0, color=SECONDARY, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.set_title(f"{title}\nn = {results['vit']['n']:,} images", loc="left", fontsize=10.5)
    centre = ", ".join(
        f"{MODELS[key].name.split(' (')[0]} {results[key]['scores']['centre_prior']['mean']:.2f}"
        for key in MODEL_KEYS
    )
    if len({results[key]["scores"]["centre_prior"]["mean"] for key in MODEL_KEYS}) == 1:
        centre = f"{results['vit']['scores']['centre_prior']['mean']:.2f}"
    ax.set_xlabel(f"Better than centre prior \N{RIGHTWARDS ARROW}\n(centre prior: {centre})")
    ax.set_ylim(len(LABELS) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID_LINE, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SECONDARY)
    ax.spines[:].set_visible(False)


def scores_figure(metrics: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.9), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    for ax, (metric, title, higher_is_better) in zip(axes, PANELS, strict=True):
        draw_panel(ax, metrics[metric], title, higher_is_better)
    axes[0].set_yticks(range(len(LABELS)), LABELS.values(), color=INK, fontsize=10.5)
    handles = [
        plt.Line2D(
            [], [], color=COLOURS[key], marker=MARKERS[key], ms=7, lw=2, label=MODELS[key].name
        )
        for key in MODEL_KEYS
    ]
    fig.legend(handles=handles, loc="outside upper left", ncols=3, frameon=False)
    fig.supxlabel(
        "Dots: mean paired difference on the same images. Lines: 95% bootstrap intervals.",
        fontsize=9,
        color=SECONDARY,
    )
    return fig


def examples_figure() -> plt.Figure:
    """Maps for the class each model predicts, which is written beside them."""
    classes = ImageNetInfo()
    paths = sorted((ROOT / "samples").glob("*.jpg"))
    images = [Image.open(path) for path in paths]
    widths = [1, *([0.22] + [1] * len(MAPS)) * len(MODEL_KEYS)]
    fig, axes = plt.subplots(
        len(images),
        len(widths),
        figsize=(sum(widths) * 1.05, len(images) * 1.05 + 0.75),
        width_ratios=widths,
        gridspec_kw={
            "wspace": 0.04, "hspace": 0.04, "left": 0.005, "right": 0.995, "bottom": 0.01,
            "top": 0.885,
        },
    )  # fmt: skip
    for ax in axes.flat:
        ax.set_axis_off()
    axes[0, 0].set_title("Input", fontsize=10)
    for row, image in enumerate(images):
        axes[row, 0].imshow(square_crop(image))
    for block, key in enumerate(MODEL_KEYS):
        vit = load(key)
        first = 2 + block * (len(MAPS) + 1)
        middle = axes[0, first + 1].get_position().x1
        fig.text(middle, 0.965, vit.spec.name, ha="center", va="center", fontsize=12, color=INK)
        for column, name in enumerate(MAPS, start=first):
            axes[0, column].set_title(LABELS[name].replace(" ", "\n"), fontsize=10)
        for row, image in enumerate(images):
            pixels = vit.preprocess(image)
            with torch.inference_mode():
                predicted = int(vit.model(pixels).argmax())
            axes[row, first - 1].text(
                0.62, 0.5, classes.index_to_description(predicted).split(", ")[-1],
                rotation=90, ha="center", va="center", fontsize=8, color=SECONDARY,
            )  # fmt: skip
            result = trace(vit, pixels, grad_target=predicted)
            for column, method in enumerate(MAPS.values(), start=first):
                axes[row, column].imshow(normalize(method(result, vit)), cmap="viridis")
    return fig


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    metrics = json.loads(OUTPUT.read_text())["metrics"]
    save(scores_figure(metrics), ASSETS / "heatmap_scores.png")
    save(examples_figure(), ASSETS / "heatmap_examples.png")


if __name__ == "__main__":
    main()
