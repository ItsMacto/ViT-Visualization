"""How features change with depth, how alike the models are, and where foreground separates.

VIT_DATA=/path/to/data uv run --group experiments python -m experiments.layers

Uses 500 object-centred photos from ImageNet-Segmentation. Patch features (42 GB) and scores are
cached in VIT_DATA/layers, so a stopped run resumes. Writes experiments/results/layers.json.
"""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.dataset import Record, dataset_path, image_pool, read
from vitlens.models import MODELS, ViT, load, square_crop

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "experiments" / "results" / "layers.json"

SEED = 0
FIT, VALIDATION, TEST = slice(0, 150), slice(150, 200), slice(200, 500)
TRAIN = slice(0, 200)
IMAGES = 500
MASK_SIZE = 336  # Divides evenly into both patch grids, 14 and 24.
PENALTIES = (0.01, 0.1, 1.0)
DEPTHS = 12
CKA_GRID = 7
CKA_CELLS = np.random.default_rng(SEED).choice(CKA_GRID**2, 4, replace=False)
JACKKNIFE_GROUPS = 20


def feature_dir() -> Path:
    return Path(os.environ["VIT_DATA"]) / "layers"


def choose_images(path: Path) -> list[Record]:
    """A random draw from the pool, keeping photos whose crop has foreground and background."""
    pool = image_pool(path)
    chosen = []
    with h5py.File(path, "r") as file:
        for position in np.random.default_rng(SEED).permutation(len(pool)):
            mask = crop_mask(read(file, pool[position].index)[1])
            if mask.any() and not mask.all():
                chosen.append(pool[position])
            if len(chosen) == IMAGES:
                break
    return chosen


def crop_mask(mask: Image.Image) -> np.ndarray:
    size = (MASK_SIZE, MASK_SIZE)
    return np.asarray(square_crop(mask).resize(size, Image.Resampling.NEAREST))[..., 0] > 0


@torch.inference_mode()
def patch_tokens(vit: ViT, pixels: torch.Tensor) -> torch.Tensor:
    """Patch tokens after every block, before the final norm: [images, blocks, patches, dim]."""
    blocks = vit.model.forward_intermediates(
        pixels, norm=False, output_fmt="NLC", intermediates_only=True
    )
    return torch.stack(blocks, dim=1)


def extract(photos: list[Image.Image], key: str) -> None:
    vit = load(key)
    shape = (len(photos), len(vit.model.blocks), vit.grid**2, vit.model.embed_dim)
    partial = feature_dir() / f"{key}.partial.npy"
    saved = np.lib.format.open_memmap(partial, "w+", np.float16, shape)
    for start in range(0, len(photos), 16):
        pixels = torch.cat([vit.preprocess(photo) for photo in photos[start : start + 16]])
        saved[start : start + 16] = patch_tokens(vit, pixels).cpu().numpy()
    partial.rename(feature_dir() / f"{key}.npy")


def fit_probe(rows: torch.Tensor, labels: torch.Tensor, penalty: float) -> torch.Tensor:
    """Logistic regression weights for [rows, dim], followed by the intercept.

    Minimises mean log loss + penalty / 2 * |weights|^2 with Newton's method. The solve runs on
    the CPU because Apple GPUs have no float64.
    """
    rows = torch.cat([rows, rows.new_ones(len(rows), 1)], dim=1)
    ridge = torch.full((rows.shape[1],), penalty, dtype=torch.float64)
    ridge[-1] = 0
    weights = torch.zeros(rows.shape[1], dtype=torch.float64)
    for _ in range(50):
        chance = torch.sigmoid(rows @ weights.float().to(rows.device))
        gradient = (rows.T @ (chance - labels)).cpu().double() / len(rows) + ridge * weights
        if gradient.abs().max() < 1e-5:
            return weights.float().to(rows.device)
        curved = rows * (chance * (1 - chance)).sqrt()[:, None]
        hessian = (curved.T @ curved).cpu().double() / len(rows) + ridge.diag()
        weights -= torch.linalg.solve(hessian, gradient)
    raise RuntimeError("the probe did not converge")


def auroc(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Chance that a positive outranks a negative, counting ties as half."""
    high, low = scores[positive], scores[~positive].sort().values
    below = torch.searchsorted(low, high)
    not_above = torch.searchsorted(low, high, right=True)
    return (below + not_above).sum().item() / (2 * len(high) * len(low))


def mask_aurocs(scores: torch.Tensor, masks: torch.Tensor) -> np.ndarray:
    """AUROC of each photo's [patches] scores, upsampled, against its full-size mask."""
    grid = round(scores.shape[1] ** 0.5)
    maps = scores.unflatten(1, (1, grid, grid))
    full = F.interpolate(maps, masks.shape[-2:], mode="bilinear")[:, 0]
    return np.array([auroc(s.flatten(), m.flatten()) for s, m in zip(full, masks, strict=True)])


def patch_means(images: torch.Tensor, grid: int) -> torch.Tensor:
    """Average [images, channels, height, width] within patches: [images, patches, channels]."""
    return F.adaptive_avg_pool2d(images, grid).flatten(2).transpose(1, 2)


def separation(features: torch.Tensor, masks: torch.Tensor) -> np.ndarray:
    """AUROC on each test photo of a linear foreground probe on [images, patches, dim] features.

    The penalty is the one that does best on the validation photos.
    """
    grid = round(features.shape[1] ** 0.5)
    labels = (patch_means(masks[:, None].float(), grid)[..., 0] > 0.5).float()

    def train_and_score(train: slice, test: slice, penalty: float) -> np.ndarray:
        rows = features[train].flatten(0, 1)
        std, mean = torch.std_mean(rows, dim=0)
        weights = fit_probe((rows - mean) / std, labels[train].flatten(), penalty)
        return mask_aurocs((features[test] - mean) / std @ weights[:-1], masks[test])

    best = max(PENALTIES, key=lambda p: train_and_score(FIT, VALIDATION, p).mean())
    return train_and_score(TRAIN, TEST, best)


def position_features(images: int, grid: int) -> torch.Tensor:
    """Row, column, their squares and the distance to the centre, the same for every photo."""
    axis = (torch.arange(grid) + 0.5) / grid * 2 - 1
    row, col = (axis.flatten() for axis in torch.meshgrid(axis, axis, indexing="ij"))
    features = torch.stack([row, col, row**2, col**2, (row**2 + col**2).sqrt()], dim=1)
    return features.expand(images, -1, -1)


def score_baselines(photos: torch.Tensor, masks: torch.Tensor, grid: int) -> dict:
    """Separation from position or colour alone, and from the true mask at patch resolution."""
    position = position_features(len(photos), grid).to(masks.device)
    truth = patch_means(masks[TEST, None].float(), grid)[..., 0]
    return {
        "position": separation(position, masks),
        "colour": separation(patch_means(photos, grid), masks),
        "true_mask": mask_aurocs(truth, masks[TEST]),
    }


def score_model(key: str, masks: torch.Tensor) -> dict[str, np.ndarray]:
    """Separation for every block, and the few rows per photo that CKA compares.

    CKA rows are taken at DEPTHS equal steps: the mean patch, and four cells of a coarse grid.
    """
    tokens = np.load(feature_dir() / f"{key}.npy", mmap_mode="r")
    blocks = tokens.shape[1]
    grid = round(tokens.shape[2] ** 0.5)
    aurocs, rows = [], {f"{level}_{scale}": [] for level, scale in CKA_VARIANTS}
    for block in range(blocks):
        raw = torch.from_numpy(tokens[:, block].astype(np.float32)).to(masks.device)
        scaled = {"raw": raw, "l2": F.normalize(raw, dim=-1)}
        aurocs.append(separation(scaled["l2"], masks))
        print(key, block, aurocs[-1].mean(), flush=True)
        if (block + 1) % (blocks // DEPTHS) == 0:
            for scale, features in scaled.items():
                maps = features.transpose(1, 2).unflatten(2, (grid, grid))
                rows[f"image_{scale}"].append(features.mean(dim=1, keepdim=True).cpu())
                rows[f"patch_{scale}"].append(patch_means(maps, CKA_GRID)[:, CKA_CELLS].cpu())
    return {"auroc": np.stack(aurocs)} | {name: np.stack(kept) for name, kept in rows.items()}


CKA_VARIANTS = [(level, scale) for level in ("image", "patch") for scale in ("raw", "l2")]


def centred_gram(features: torch.Tensor) -> torch.Tensor:
    """Flattened Gram matrix of [rows, dim] features, U-centred and scaled to unit length.

    The dot product of two of these is linear CKA (arXiv 1905.00414) with the unbiased HSIC
    estimator. Plain CKA is biased towards 1 when there are fewer rows than dimensions.
    """
    n = len(features)
    # Changes nothing in exact arithmetic, but keeps the float32 sums accurate.
    features = features - features.mean(dim=0)
    gram = (features @ features.T).fill_diagonal_(0)
    means = gram.sum(dim=0) / (n - 2)
    means = means - means.sum() / (2 * (n - 1))
    gram = (gram - means[:, None] - means[None]).fill_diagonal_(0)
    return F.normalize(gram.flatten(), dim=0)


def cka(first: list[torch.Tensor], second: list[torch.Tensor]) -> np.ndarray:
    """CKA between every pair of [images, rows, dim] features: [len(first), len(second)]."""
    grams = torch.stack([centred_gram(features.flatten(0, 1)) for features in first])
    others = (centred_gram(features.flatten(0, 1)) for features in second)
    return torch.stack([grams @ other for other in others], dim=1).cpu().numpy()


def compare_models(features: list[torch.Tensor]) -> dict:
    """Summarise CKA between models, from each model's DEPTHS features in turn."""
    models = len(features) // DEPTHS
    steps = np.abs(np.subtract.outer(np.arange(DEPTHS), np.arange(DEPTHS)))
    pairs = np.triu_indices(models, 1)

    def by_pair(matrix: np.ndarray) -> np.ndarray:
        return matrix.reshape(models, DEPTHS, models, DEPTHS).transpose(0, 2, 1, 3)

    def averages(matrix: np.ndarray) -> np.ndarray:
        blocks = by_pair(matrix)[pairs]
        same, apart = blocks[:, steps == 0].mean(), blocks[:, steps >= DEPTHS // 2].mean()
        return np.array([same, apart, same - apart])

    whole = cka(features, features)
    # Resampling with replacement would compare photos with themselves and push CKA up.
    group = torch.arange(len(features[0])) % JACKKNIFE_GROUPS
    kept = [[rows[group != left_out] for rows in features] for left_out in range(JACKKNIFE_GROUPS)]
    replicates = np.stack([averages(cka(rows, rows)) for rows in kept])
    margin = 1.96 * np.sqrt((JACKKNIFE_GROUPS - 1) * replicates.var(axis=0))

    order = torch.randperm(len(features[0]), generator=torch.Generator().manual_seed(SEED))
    shuffled = cka(features, [rows[order] for rows in features])
    names = ("same_depth", "half_network_apart", "difference")
    return {
        name: {"mean": round(float(mean), 3), "ci": np.round([mean - m, mean + m], 3).tolist()}
        for name, mean, m in zip(names, averages(whole), margin, strict=True)
    } | {
        "photos_shuffled": averages(shuffled)[0].round(3).item(),
        "pairs_same_depth": by_pair(whole)[..., steps == 0].mean(axis=-1).round(3).tolist(),
        "to_own_last_block": [
            by_pair(whole)[model, model, :, -1].round(3).tolist() for model in range(models)
        ],
    }


def bootstrap_means(values: np.ndarray) -> np.ndarray:
    """Means of [..., images] values over 10,000 resamples of the images: [..., 10000]."""
    count = values.shape[-1]
    draws = np.random.default_rng(SEED).multinomial(count, np.full(count, 1 / count), 10_000)
    return values @ draws.T / count


def estimate(values: np.ndarray) -> dict:
    """Mean over photos with its 95% bootstrap interval."""
    interval = np.percentile(bootstrap_means(values), (2.5, 97.5))
    return {"mean": round(float(values.mean()), 4), "ci": interval.round(4).tolist()}


def drop_after_best(aurocs: np.ndarray) -> np.ndarray:
    """AUROC each photo loses between the best block and the last, from [blocks, images].

    Choosing the best block on the photos it is measured on would exaggerate the drop, so each
    half of the photos is measured at the block chosen on the other half.
    """
    even = np.arange(aurocs.shape[1]) % 2 == 0
    drop = np.empty(aurocs.shape[1])
    for half in (even, ~even):
        best = aurocs[:, ~half].mean(axis=1).argmax()
        drop[half] = aurocs[best, half] - aurocs[-1, half]
    return drop


def summarise_model(aurocs: np.ndarray, position: np.ndarray) -> dict:
    best = bootstrap_means(aurocs).argmax(axis=0) + 1
    return {
        "auroc_by_block": [estimate(block) for block in aurocs],
        "best_block": int(aurocs.mean(axis=1).argmax()) + 1,
        "best_block_ci": np.percentile(best, (2.5, 97.5)).astype(int).tolist(),
        "best_gain_over_position": estimate(aurocs[aurocs.mean(axis=1).argmax()] - position),
        "drop_from_best_to_last": estimate(drop_after_best(aurocs)),
    }


def main() -> None:
    feature_dir().mkdir(exist_ok=True)
    path = dataset_path()
    records = choose_images(path)
    with h5py.File(path, "r") as file:
        photos, masks = zip(*(read(file, record.index) for record in records), strict=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    masks = torch.from_numpy(np.stack([crop_mask(mask) for mask in masks])).to(device)
    scores = {}
    for key in MODELS:
        if not (feature_dir() / f"{key}.npy").exists():
            extract(photos, key)
        saved = feature_dir() / f"{key}_scores.npz"
        if not saved.exists():
            np.savez(saved, **score_model(key, masks))
        scores[key] = dict(np.load(saved))

    small = [np.asarray(square_crop(photo).resize((MASK_SIZE, MASK_SIZE))) for photo in photos]
    colours = torch.from_numpy(np.stack(small)).to(device).permute(0, 3, 1, 2) / 255
    baselines = {grid: score_baselines(colours, masks, grid) for grid in (14, 24)}
    results = {
        "seed": SEED,
        "models": list(MODELS),
        "train_images": [record.image_id for record in records[TRAIN]],
        "test_images": [record.image_id for record in records[TEST]],
        "separation": {
            key: summarise_model(
                arrays["auroc"], baselines[14 if MODELS[key].image_size == 224 else 24]["position"]
            )
            for key, arrays in scores.items()
        },
        "separation_baselines": {
            f"grid_{grid}": {name: estimate(values) for name, values in rows.items()}
            for grid, rows in baselines.items()
        },
        "cka": {
            f"{level}_{scale}": compare_models(
                [
                    torch.from_numpy(block).to(device)
                    for arrays in scores.values()
                    for block in arrays[f"{level}_{scale}"]
                ]
            )
            for level, scale in CKA_VARIANTS
        },
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
