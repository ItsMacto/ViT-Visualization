"""Read ImageNet-Segmentation (Guillaumin, Kuettel and Ferrari, IJCV 2014).

The file is gtsegs_ijcv.mat from https://calvin-vision.net/bigstuff/proj-imagenet/. No licence is
stated and the photos come from ImageNet, so never commit its images or figures that show them.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

# Exact copies of an earlier record.
DUPLICATES = frozenset({
    175, 170, 253, 243, 267, 1137, 1147, 1268, 2211, 2515, 2711, 2898, 3033,
})  # fmt: skip
# Smaller photos would be upsampled for the 336-pixel models, which looks like low detail.
POOL_SHORT_SIDE = 333
PILOT_SIZE = 48


@dataclass(frozen=True)
class Record:
    """One image. `synset` is its WordNet class, which is often not an ImageNet-1k class."""

    index: int
    image_id: str
    synset: str
    height: int
    width: int

    @property
    def short_side(self) -> int:
        return min(self.height, self.width)


def dataset_path() -> Path:
    """The .mat file, or the folder holding it, named by the VIT_DATA environment variable."""
    if "VIT_DATA" not in os.environ:
        raise RuntimeError("set VIT_DATA to the path of gtsegs_ijcv.mat or the folder holding it")
    path = Path(os.environ["VIT_DATA"])
    if path.is_dir():
        path = next(path.rglob("gtsegs_ijcv.mat"), path / "gtsegs_ijcv.mat")
    if not path.is_file():
        raise FileNotFoundError(f"no dataset at {path}")
    return path


def records(path: Path) -> list[Record]:
    """Every image without its exact duplicates, in file order."""
    with h5py.File(path, "r") as file:
        value = file["value"]
        found = []
        for index in range(len(value["img"])):
            if index in DUPLICATES:
                continue
            _, width, height = file[value["img"][index, 0]].shape
            image_id, synset = (_text(file, value[key][index, 0]) for key in ("id", "target"))
            found.append(Record(index, image_id, synset, height, width))
    return found


def image_pool(path: Path) -> list[Record]:
    """Large images, without the 48 that were used to choose the outlier thresholds."""
    # The pilot was drawn before duplicates were removed, so rebuild its list the same way.
    with h5py.File(path, "r") as file:
        short = np.array([min(file[ref].shape[1:]) for ref in file["value"]["img"][:, 0]])
    large = np.where(short >= POOL_SHORT_SIDE)[0]
    pilot = set(np.random.default_rng(0).choice(large, PILOT_SIZE, replace=False).tolist())
    return [
        record
        for record in records(path)
        if record.short_side >= POOL_SHORT_SIDE and record.index not in pilot
    ]


def read(file: h5py.File, index: int) -> tuple[Image.Image, Image.Image]:
    """The RGB image and its first foreground mask (mode "L", 0 or 255).

    Their resolutions often differ: crop each with `square_crop`, then resize the mask with NEAREST.
    """
    value = file["value"]
    image = file[value["img"][index, 0]][()].transpose(2, 1, 0)
    mask = file[file[value["gt"][index, 0]][0, 0]][()].T > 0
    return Image.fromarray(image), Image.fromarray(mask.astype(np.uint8) * 255)


def _text(file: h5py.File, reference: h5py.Reference) -> str:
    return "".join(map(chr, file[reference][()].ravel()))
