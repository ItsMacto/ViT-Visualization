"""Draw the two artifact figures from results/artifacts.json and the sample images."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, PercentFormatter
from PIL import Image

from experiments.artifacts import RESULT
from experiments.artifacts_collect import ROOT, sample_paths
from vitlens.models import MODELS, square_crop

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, GREY, ORANGE = "#257de0", "#8a8a8a", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
SHORT_NAMES = {"clip": "CLIP", "dinov2_reg": "DINOv2-L\n+ registers"}
DEPTH_ORDER = ("siglip2", "dinov2", "clip", "vit", "deit3", "dino", "dinov2_reg", "dinov3")
PLACES_ORDER = ("dinov2", "clip", "vit", "deit3", "siglip2", "dinov2_reg")
SAMPLES_SHOWN = ("balloon", "bicycle", "corgi", "sailboat")


def draw_depth(result: dict) -> plt.Figure:
    """Largest patch norm relative to a typical patch, block by block, for every model."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.765, bottom=0.095, wspace=0.09, hspace=0.42)
    for ax, key in zip(axes.flat, DEPTH_ORDER, strict=True):
        _draw_model_depth(ax, MODELS[key].name, result["models"][key])
    for ax in axes[:, 0]:
        ax.set_ylabel("Largest / median patch norm", color=MUTED)
    for ax in axes[1]:
        ax.set_xlabel("Depth in the network", color=MUTED)
        for label, align in zip(ax.get_xticklabels(), ("left", "center", "right"), strict=True):
            label.set_horizontalalignment(align)
    axes[1, 1].text(0, 2.15, "outliers lie above 2x", color=MUTED, fontsize=9)
    _title(
        fig,
        "Five of eight models grow a few patches with outsized norms",
        f"How the largest patch in a photo compares with the model's typical patch at each block. "
        f"Line: median of {result['photos']} photos. Band: middle 80%.\n"
        "Rates are the share of patches above 2x at the second-to-last block, with 95% intervals.",
    )
    return fig


def _draw_model_depth(ax: Axes, name: str, model: dict) -> None:
    ratio = model["blocks"]["largest_over_median"]
    colour = BLUE if model["images_with_outliers"] else GREY
    depth = np.linspace(0, 1, len(ratio["median"]))
    ax.axhline(2, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.fill_between(depth, ratio["p10"], ratio["p90"], color=colour, alpha=0.18, lw=0)
    ax.plot(depth, ratio["median"], color=colour, lw=2, marker="o", ms=3.5)
    ax.set_yscale("log", base=2)
    ax.set_ylim(1, 64)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], [f"{t}x" for t in (1, 2, 4, 8, 16, 32, 64)])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0, 0.5, 1], ["first", "middle", "last"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(name, loc="left", fontsize=12, color=INK, pad=20, weight="medium")
    ax.text(0, 1.035, _rate_text(model), transform=ax.transAxes, fontsize=9.5, color=MUTED)


def _rate_text(model: dict) -> str:
    if not model["images_with_outliers"]:
        return "no outliers"
    mean, low, high = (
        100 * model["blocks"]["outlier_rate"][k][-2] for k in ("mean", "low", "high")
    )
    return f"{mean:.2g}% of patches ({low:.2g} to {high:.2g})"


def draw_places(result: dict) -> plt.Figure:
    """Where outliers land: on sample photos, over all photos, and on random noise."""
    paths = sample_paths()
    shown = [i for i, path in enumerate(paths) if path.stem in SAMPLES_SHOWN]
    rows = len(shown) + 2
    fig, axes = plt.subplots(rows, len(PLACES_ORDER), figsize=(10.6, 1.53 * rows + 1.6))
    fig.subplots_adjust(left=0.125, right=0.995, top=0.885, bottom=0.075, wspace=0.05, hspace=0.05)
    norm = PowerNorm(0.5, 0, 1)
    for column, key in enumerate(PLACES_ORDER):
        model = result["models"][key]
        axes[0, column].set_title(SHORT_NAMES.get(key, MODELS[key].name), fontsize=11.5, color=INK)
        for ax, index in zip(axes[:, column], shown, strict=False):
            patches = [patch for image, patch in model["samples"] if image == index]
            _draw_outliers(
                ax, Image.open(paths[index]), patches, len(model["position"]["frequency"])
            )
        for ax, frequency in (
            (axes[-2, column], model["position"]["frequency"]),
            (axes[-1, column], model["other_inputs"]["noise"]["frequency"]),
        ):
            scale = ax.imshow(frequency, cmap=BLUES, norm=norm)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color("#c2c2c2")
    noise = result["models"]["vit"]["other_inputs"]["noise"]["outliers_per_image"]["n"]
    for ax, label in (
        (axes[0, 0], "Outlier\npatches in\none photo"),
        (axes[-2, 0], f"How often\neach position\nis an outlier,\n{result['photos']} photos"),
        (axes[-1, 0], f"Same, for\n{noise} images\nof random\nnoise"),
    ):
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=8, color=INK)
    bar = fig.colorbar(scale, cax=fig.add_axes((0.36, 0.045, 0.4, 0.013)), orientation="horizontal")
    bar.set_ticks([0, 0.05, 0.2, 0.5, 1])
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.outline.set_visible(False)
    fig.text(0.35, 0.051, "Images with an outlier here", ha="right", va="center", color=MUTED)
    _title(
        fig,
        "Outliers follow flat background, except in SigLIP 2, where they never move",
        "Orange patches have a norm above 2x the model's median at the second-to-last block.",
    )
    return fig


def _draw_outliers(ax: Axes, photo: Image.Image, patches: list[int], grid: int) -> None:
    grey = np.asarray(square_crop(photo).resize((336, 336)).convert("L")) / 255
    ax.imshow(0.35 + 0.65 * grey, cmap="gray", vmin=0, vmax=1, extent=(0, grid, grid, 0))
    for patch in patches:
        row, col = divmod(patch, grid)
        ax.add_patch(Rectangle((col, row), 1, 1, facecolor=ORANGE, edgecolor="white", lw=0.5))


def _title(fig: plt.Figure, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / height, title, fontsize=15, weight="bold", color=INK, va="top")
    fig.text(
        0.012, 1 - 0.47 / height, subtitle, fontsize=10.5, color=MUTED, va="top", linespacing=1.4
    )


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    result = json.loads(RESULT.read_text())
    for name, draw in (("artifacts_depth", draw_depth), ("artifacts_places", draw_places)):
        fig = draw(result)
        fig.savefig(ROOT / "assets" / f"{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
