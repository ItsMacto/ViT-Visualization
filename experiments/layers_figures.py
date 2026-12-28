"""Draw assets/layers_pca.png and assets/layers_separation.png.

uv run python -m experiments.layers_figures

The PCA picture needs only the sample photo. The chart reads experiments/results/layers.json.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.layers import RESULTS, ROOT, patch_tokens
from vitlens.models import MODELS, load, square_crop

ASSETS = ROOT / "assets"
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
NAMES = {
    "vit": "ViT",
    "deit3": "DeiT III",
    "clip": "CLIP*",
    "siglip2": "SigLIP 2",
    "dino": "DINO",
    "dinov2": "DINOv2-L",
    "dinov2_reg": "DINOv2-L\n+ registers",
    "dinov3": "DINOv3",
}
PCA_ROWS = 6
PCA_NOTE = (
    "Patches with similar features get similar colours. Colours are the three main directions in\n"
    "which a layer's features vary (PCA), aligned between layers so they can be followed down a\n"
    "column. Near-black patches have over twice the median feature norm.   * fine-tuned on ImageNet"
)


def components(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """First three principal components of [patches, dim] tokens at unit variance, and the inliers.

    Outliers, with over twice the median norm, would otherwise claim a component for themselves.
    """
    norms = tokens.norm(dim=-1)
    inlier = norms <= 2 * norms.median()
    unit = F.normalize(tokens, dim=-1)
    unit = unit - unit[inlier].mean(dim=0)
    _, _, axes = torch.linalg.svd(unit[inlier], full_matrices=False)
    scores = unit @ axes[:3].T
    return scores / scores[inlier].std(dim=0), inlier


def rotate_to(scores: torch.Tensor, target: torch.Tensor, inlier: torch.Tensor) -> torch.Tensor:
    """Rotate or mirror [patches, 3] scores as close to the target as possible (Procrustes)."""
    left, _, right = torch.linalg.svd(scores[inlier].T @ target[inlier])
    return scores @ (left @ right)


def reference_scores(tokens: torch.Tensor) -> torch.Tensor:
    """Components turned so that the first separates the centre of the photo from the rest."""
    scores, inlier = components(tokens)
    grid = round(len(tokens) ** 0.5)
    axis = (torch.arange(grid) + 0.5) / grid * 2 - 1
    weight = torch.exp(-3 * (axis[:, None] ** 2 + axis**2)).flatten() * inlier
    centre = weight @ scores / weight.sum()
    basis, _ = torch.linalg.qr(torch.column_stack([centre, torch.eye(3)[:, :2]]))
    basis[:, 0] = centre / centre.norm()
    return scores @ basis


def layer_colours(tokens: torch.Tensor, reference: torch.Tensor) -> np.ndarray:
    """Colours for [blocks, patches, dim] tokens of one photo: [blocks, grid, grid, 3].

    Works back from the last block, matching each to the one after it and the last to the reference.
    """
    grid = round(tokens.shape[1] ** 0.5)
    side = round(len(reference) ** 0.5)
    maps = reference.T.reshape(1, 3, side, side)
    target = F.interpolate(maps, (grid, grid), mode="bilinear", antialias=True)[0].flatten(1).T
    colours = []
    for block in reversed(tokens):
        scores, inlier = components(block)
        target = rotate_to(scores, target, inlier)
        rgb = to_rgb(target)
        rgb[~inlier] = 0.1
        colours.append(rgb.reshape(grid, grid, 3))
    return torch.stack(colours[::-1]).numpy()


def to_rgb(scores: torch.Tensor) -> torch.Tensor:
    """Map [patches, 3] scores linearly to OKLab, a perceptual colour space, then to sRGB.

    The first component runs from dark and cool to light and warm.
    """
    axes = torch.tensor([[0.15, 0.05, 0.075], [0.02, 0.11, -0.05], [-0.05, 0.06, 0.06]])
    lab = torch.tensor([0.63, 0, 0]) + 1.5 * torch.tanh(scores / 1.5) @ axes
    # Matrices from https://bottosson.github.io/posts/oklab/
    lms = lab @ torch.tensor([
        [1, 1, 1],
        [0.3963377774, -0.1055613458, -0.0894841775],
        [0.2158037573, -0.0638541728, -1.2914855480],
    ])  # fmt: skip
    linear = lms**3 @ torch.tensor([
        [4.0767416621, -1.2684380046, -0.0041960863],
        [-3.3077115913, 2.6097574011, -0.7034186147],
        [0.2309699292, -0.3413193965, 1.7076147010],
    ])  # fmt: skip
    linear = linear.clamp(0, 1)
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def draw_pca() -> None:
    photo = Image.open(ROOT / "samples" / "corgi.jpg")
    tokens = {}
    for key in MODELS:
        vit = load(key)
        tokens[key] = patch_tokens(vit, vit.preprocess(photo))[0].cpu()
    reference = reference_scores(tokens["dinov3"][-1])

    fig = plt.figure(figsize=(11, 10.1))
    header, body = fig.subfigures(2, 1, height_ratios=(1.65, 8.45))
    picture = header.add_axes((0.012, 0.02, 0.145, 0.96))
    picture.imshow(square_crop(photo))
    picture.set_axis_off()
    header.text(0.175, 0.8, "One photo through the layers of eight vision transformers",
                fontsize=19, color=INK, va="center")  # fmt: skip
    header.text(0.175, 0.34, PCA_NOTE, fontsize=12.5, color=MUTED, va="center", linespacing=1.45)

    axes = body.subplots(PCA_ROWS, len(MODELS), gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    body.subplots_adjust(left=0.075, right=0.995, bottom=0.005, top=0.915)
    for column, (key, blocks) in zip(axes.T, tokens.items(), strict=True):
        shown = layer_colours(blocks, reference)[
            len(blocks) // PCA_ROWS - 1 :: len(blocks) // PCA_ROWS
        ]
        column[0].set_title(NAMES[key], fontsize=13, color=INK)
        for ax, colours in zip(column, shown, strict=True):
            ax.imshow(colours, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
    for row, ax in enumerate(axes[:, 0], start=1):
        ax.set_ylabel(f"{row / PCA_ROWS:.0%}", rotation=0, ha="right", va="center", fontsize=13,
                      color=INK)  # fmt: skip
    body.text(0.066, 0.935, "Depth", ha="right", va="center", fontsize=12, color=MUTED)
    fig.savefig(ASSETS / "layers_pca.png", dpi=150)


def draw_separation(results: dict) -> None:
    curves = {
        key: np.array([[block["mean"], *block["ci"]] for block in model["auroc_by_block"]])
        for key, model in results["separation"].items()
    }
    depths = {key: np.arange(1, len(curve) + 1) / len(curve) for key, curve in curves.items()}
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), sharex=True, sharey=True)
    for ax, (key, curve) in zip(axes.flat, curves.items(), strict=True):
        for other, line in curves.items():
            ax.plot(depths[other], line[:, 0], color="#d4d4d4", linewidth=1)
        grid = 14 if MODELS[key].image_size == 224 else 24
        position = results["separation_baselines"][f"grid_{grid}"]["position"]
        ax.axhspan(*position["ci"], color=MUTED, alpha=0.2, linewidth=0)
        ax.axhline(position["mean"], color=MUTED, linewidth=1.5)
        ax.fill_between(depths[key], curve[:, 1], curve[:, 2], color=BLUE, alpha=0.2, linewidth=0)
        ax.plot(depths[key], curve[:, 0], color=BLUE, linewidth=2)
        best = results["separation"][key]["best_block"] - 1
        ax.plot(depths[key][best], curve[best, 0], "o", color=BLUE, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)  # fmt: skip
        ax.annotate(f"{curve[best, 0]:.3f}", (depths[key][best], curve[best, 2]), (0, 4),
                    textcoords="offset points", ha="center", fontsize=11, color=INK)  # fmt: skip
        ax.set_title(NAMES[key].replace("\n", " "), loc="left", fontsize=13, color=INK)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=11)
        ax.set_xticks([0.25, 0.5, 0.75, 1], ["25%", "50%", "75%", "100%"])
    axes[0, 0].text(1, position["mean"] + 0.01, "position in photo only", ha="right", fontsize=11,
                    color=MUTED)  # fmt: skip
    fig.supxlabel("Depth in the network", fontsize=12, color=MUTED, y=0.075)
    fig.supylabel("Foreground AUROC", fontsize=12, color=MUTED)
    fig.suptitle("How well a linear probe tells object from background at each layer", x=0.012,
                 ha="left", fontsize=17, color=INK)  # fmt: skip
    fig.text(0.012, 0.015, "Mean over 300 test photos, 95% bootstrap intervals; probe trained on "
             "200 others. Dot: best layer. Pale lines: the other models.  * fine-tuned on ImageNet",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(ASSETS / "layers_separation.png", dpi=150)


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    draw_pca()
    draw_separation(json.loads(RESULTS.read_text()))


if __name__ == "__main__":
    main()
