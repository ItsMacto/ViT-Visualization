"""Measure every patch of every photo once, and save it for `artifacts.py` to summarise."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.dataset import Record, dataset_path, image_pool, read
from vitlens.models import ViT, load

ROOT = Path(__file__).parents[1]
SEED = 1
PHOTOS = 500
SYNTHETIC = 50
MIRRORED = 100
BATCH = 8


def collect(raw: Path, keys: list[str]) -> None:
    """Save per-patch measurements for every model, skipping models that are already saved."""
    raw.mkdir(parents=True, exist_ok=True)
    missing = [key for key in keys if not (raw / f"{key}.npz").exists()]
    if not missing:
        return
    path = dataset_path()
    pool = image_pool(path)
    chosen = np.random.default_rng(SEED).choice(len(pool), PHOTOS, replace=False)
    photos = [pool[i] for i in chosen]
    for key in missing:
        with h5py.File(path, "r") as file:
            conditions = _measure_conditions(load(key), file, photos)
        arrays = {f"{c}/{name}": v for c, found in conditions.items() for name, v in found.items()}
        # Written under another name first, so an interrupted run leaves no partial file.
        partial = raw / f"{key}.partial.npz"
        np.savez(partial, image_ids=np.array([photo.image_id for photo in photos]), **arrays)
        partial.rename(raw / f"{key}.npz")
        print(f"{key}: saved", flush=True)


def _measure_conditions(
    vit: ViT, file: h5py.File, photos: list[Record]
) -> dict[str, dict[str, np.ndarray]]:
    size = vit.spec.image_size
    conditions = {
        "photos": measure(vit, _photo_batches(vit, file, photos)),
        "noise": measure(vit, _batched(vit, _noise(size))),
        "blank": measure(vit, _batched(vit, _blank(size))),
        "samples": measure(vit, _batched(vit, [Image.open(path) for path in sample_paths()])),
    }
    if vit.spec.key == "siglip2":
        some = photos[:MIRRORED]
        flipped = (pixels.flip(-1) for pixels in _photo_batches(vit, file, some))
        conditions["mirrored_photos"] = measure(vit, flipped)
        with _mirrored_positions(vit):
            conditions["mirrored_positions"] = measure(vit, _photo_batches(vit, file, some))
    return conditions


@torch.no_grad()
def measure(vit: ViT, batches: Iterator[torch.Tensor]) -> dict[str, np.ndarray]:
    """Per-patch values for each image; patches run row by row.

    norms: patch token norms after each block, before the final norm [images, layers, patches].
    attention: attention from the model's summary (CLS, or the mean over patches without a CLS)
        to each patch, averaged over heads [images, layers, patches].
    detail_cosine: 1 - mean cosine to the 4 neighbours after patch embedding [images, patches].
    detail_std: standard deviation of the patch's pixels, in 0-1 units [images, patches].
    """
    found: dict[str, list[torch.Tensor]] = {
        name: [] for name in ("norms", "attention", "detail_cosine", "detail_std")
    }
    for pixels in batches:
        with _record(vit) as recorded:
            vit.model(pixels)
        found["norms"].append(torch.stack(recorded["norms"], dim=1).cpu())
        found["attention"].append(torch.stack(recorded["attention"], dim=1).cpu())
        found["detail_cosine"].append(1 - neighbour_cosine(recorded["embedding"][0], vit.grid))
        found["detail_std"].append(_patch_std(vit, pixels))
    return {name: torch.cat(values).numpy() for name, values in found.items()}


def neighbour_cosine(embedding: torch.Tensor, grid: int) -> torch.Tensor:
    """Mean cosine similarity to the up, down, left and right neighbours, [images, patches]."""
    unit = F.normalize(embedding.float().cpu(), dim=-1).unflatten(1, (grid, grid))
    total = torch.zeros(unit.shape[:-1])
    count = torch.zeros(grid, grid)
    vertical = (unit[:, 1:] * unit[:, :-1]).sum(-1)
    horizontal = (unit[:, :, 1:] * unit[:, :, :-1]).sum(-1)
    for rows, cols, cosine in (
        (slice(1, None), slice(None), vertical),
        (slice(None, -1), slice(None), vertical),
        (slice(None), slice(1, None), horizontal),
        (slice(None), slice(None, -1), horizontal),
    ):
        total[:, rows, cols] += cosine
        count[rows, cols] += 1
    return (total / count).flatten(1)


@contextmanager
def _record(vit: ViT) -> Iterator[dict[str, list[torch.Tensor]]]:
    """Reduce activations on the device: whole attention matrices would not fit for a batch."""
    recorded: dict[str, list[torch.Tensor]] = {"norms": [], "attention": [], "embedding": []}

    def on_attention(module, inputs, attention):
        attention = attention.mean(dim=1)
        summary = attention[:, 0] if vit.has_cls else attention[:, vit.num_prefix :].mean(dim=1)
        recorded["attention"].append(summary[:, vit.num_prefix :])

    def on_block(module, inputs, tokens):
        recorded["norms"].append(tokens[:, vit.num_prefix :].norm(dim=-1))

    def on_embedding(module, inputs, patches):
        # DINOv3 keeps patches as [batch, rows, cols, dim] here.
        recorded["embedding"].append(patches.reshape(len(patches), -1, patches.shape[-1]))

    handles = [vit.model.patch_embed.register_forward_hook(on_embedding)]
    for block in vit.model.blocks:
        handles += [
            block.attn.attn_drop.register_forward_hook(on_attention),
            block.register_forward_hook(on_block),
        ]
    try:
        yield recorded
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _mirrored_positions(vit: ViT) -> Iterator[None]:
    """Give each patch the position embedding of its mirror image, left to right."""
    positions = vit.model.pos_embed
    original = positions.detach().clone()
    if original.shape[1] != vit.grid**2:
        raise ValueError(f"{vit.spec.name} has position embeddings for more than its patches")
    try:
        positions.copy_(original.unflatten(1, (vit.grid, vit.grid)).flip(2).flatten(1, 2))
        yield
    finally:
        positions.copy_(original)


def _patch_std(vit: ViT, pixels: torch.Tensor) -> torch.Tensor:
    size = vit.spec.image_size // vit.grid
    patches = pixels.cpu().unfold(2, size, size).unfold(3, size, size).flatten(4)
    scale = torch.tensor(vit.model.pretrained_cfg["std"])[None, :, None, None]
    return (patches.std(dim=-1, correction=0) * scale).mean(dim=1).flatten(1)


def _photo_batches(vit: ViT, file: h5py.File, photos: list[Record]) -> Iterator[torch.Tensor]:
    for start in range(0, len(photos), BATCH):
        batch = photos[start : start + BATCH]
        yield torch.cat([vit.preprocess(read(file, photo.index)[0]) for photo in batch])


def _batched(vit: ViT, images: list[Image.Image]) -> Iterator[torch.Tensor]:
    for start in range(0, len(images), BATCH):
        yield torch.cat([vit.preprocess(image) for image in images[start : start + BATCH]])


def sample_paths() -> list[Path]:
    return sorted((ROOT / "samples").glob("*.jpg"))


def _noise(size: int) -> list[Image.Image]:
    """Uniform random pixels, independent in every channel."""
    rng = np.random.default_rng(SEED)
    pixels = rng.integers(0, 256, (SYNTHETIC, size, size, 3), dtype=np.uint8)
    return [Image.fromarray(image) for image in pixels]


def _blank(size: int) -> list[Image.Image]:
    """Single-colour images: black, white, then random colours."""
    colours = np.random.default_rng(SEED).integers(0, 256, (SYNTHETIC, 3))
    colours[:2] = [[0, 0, 0], [255, 255, 255]]
    return [Image.new("RGB", (size, size), tuple(map(int, colour))) for colour in colours]
