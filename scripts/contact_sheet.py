"""Draw last-layer attention for every model on every sample image."""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from vitlens.heatmaps import normalize, raw_attention
from vitlens.models import MODELS, load, square_crop
from vitlens.trace import trace

ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "assets" / "contact_sheet.png"


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    images = [Image.open(path) for path in sorted((ROOT / "samples").glob("*.jpg"))]
    cell = 1.7
    fig, axes = plt.subplots(
        len(images),
        len(MODELS) + 1,
        figsize=(cell * (len(MODELS) + 1), cell * len(images) + 0.45),
        squeeze=False,
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    for ax in axes.flat:
        ax.set_axis_off()

    axes[0, 0].set_title("Input", fontsize=11)
    for row, image in enumerate(images):
        axes[row, 0].imshow(square_crop(image))
    for column, key in enumerate(MODELS, start=1):
        vit = load(key)
        axes[0, column].set_title(vit.spec.name.replace(" (", "\n("), fontsize=11)
        for row, image in enumerate(images):
            heatmap = raw_attention(trace(vit, vit.preprocess(image)), vit)
            axes[row, column].imshow(normalize(heatmap), cmap="viridis")

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=130)


if __name__ == "__main__":
    main()
