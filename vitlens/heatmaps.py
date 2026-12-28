"""Turn a trace into [grid, grid] maps over image patches.

Maps are returned unscaled; use `normalize` before display. "The model's summary" below means the
CLS query, or the mean over patch queries for models without a CLS token. A layer, head, row or
column out of range raises IndexError; only layers may be negative, counting from the end.
"""

import torch
from torch.nn import functional as F

from vitlens.models import ViT
from vitlens.trace import Trace


def raw_attention(trace: Trace, vit: ViT, layer: int = -1, head: int | None = None) -> torch.Tensor:
    """Attention from the model's summary to each patch, for one head or the head average."""
    return _summary_to_patches(_layer_attention(trace, layer, head), vit)


def rollout(trace: Trace, vit: ViT) -> torch.Tensor:
    """Attention rollout (arXiv 2005.00928): attention multiplied through all layers.

    Heads are averaged and the residual connection counts for half of each layer.
    """
    identity = torch.eye(trace.attention.shape[-1])
    flow = identity
    for attention in trace.attention.mean(dim=1):
        flow = (attention + identity) / 2 @ flow
    return _summary_to_patches(flow, vit)


def grad_rollout(trace: Trace, vit: ViT) -> torch.Tensor:
    """Gradient-weighted rollout, the self-attention rule of Chefer et al. (arXiv 2103.15679).

    Implements equations 5 and 6: R = R + mean_heads(relu(grad * attention)) @ R. The paper reads
    out the CLS row; the mean over patch rows for models without CLS is our extension.
    """
    grad = _require_grad(trace.attention_grad, vit)
    relevance = torch.eye(trace.attention.shape[-1])
    for weighted in (grad * trace.attention).clamp(min=0).mean(dim=1):
        relevance = relevance + weighted @ relevance
    return _summary_to_patches(relevance, vit)


def legrad(trace: Trace, vit: ViT) -> torch.Tensor:
    """LeGrad (arXiv 2404.03214): positive attention gradients averaged over all layers.

    Implements equations 3, 7 and 8, scoring each layer from the mean of all its tokens, CLS and
    registers included, as the authors' code does. That code defaults to the last two layers; all
    layers are used here, as in the paper. The min-max scaling of equation 9 is left to `normalize`.
    """
    grad = _require_grad(trace.layer_grad, vit)
    return _to_grid(grad.clamp(min=0).mean(dim=(0, 1, 2)), vit)


def patch_attention(
    trace: Trace, vit: ViT, row: int, col: int, layer: int, head: int | None = None
) -> torch.Tensor:
    """Attention from the patch at (row, col) to each patch."""
    query = vit.num_prefix + _patch_index(vit, row, col)
    return _to_grid(_layer_attention(trace, layer, head)[query], vit)


def patch_similarity(trace: Trace, vit: ViT, row: int, col: int, layer: int) -> torch.Tensor:
    """Cosine similarity between the patch at (row, col) and each patch after a layer."""
    patches = F.normalize(_patch_tokens(trace, vit, layer), dim=-1)
    return (patches @ patches[_patch_index(vit, row, col)]).reshape(vit.grid, vit.grid)


def token_norms(trace: Trace, vit: ViT, layer: int) -> torch.Tensor:
    """L2 norm of each patch token after a layer."""
    return _patch_tokens(trace, vit, layer).norm(dim=-1).reshape(vit.grid, vit.grid)


def pca_rgb(trace: Trace, vit: ViT, layer: int) -> torch.Tensor:
    """First three principal components of the patch tokens as RGB in [0, 1], [grid, grid, 3].

    Components are fitted per image, so colours are not comparable between images or models.
    """
    patches = _patch_tokens(trace, vit, layer)
    patches = patches - patches.mean(dim=0)
    _, _, components = torch.linalg.svd(patches, full_matrices=False)
    projected = (patches @ components[:3].T).reshape(vit.grid, vit.grid, 3)
    return torch.stack([normalize(channel) for channel in projected.unbind(-1)], dim=-1)


def normalize(heatmap: torch.Tensor) -> torch.Tensor:
    """Scale to [0, 1]. A constant map becomes all zeros."""
    low, high = heatmap.min(), heatmap.max()
    if high == low:
        return torch.zeros_like(heatmap)
    return (heatmap - low) / (high - low)


def _summary_to_patches(matrix: torch.Tensor, vit: ViT) -> torch.Tensor:
    """Read the summary row from a [queries, keys] matrix."""
    return _to_grid(matrix[0] if vit.has_cls else matrix[vit.num_prefix :].mean(dim=0), vit)


def _to_grid(values: torch.Tensor, vit: ViT) -> torch.Tensor:
    """Drop prefix positions from a per-token vector and lay the patches out as an image."""
    return values[vit.num_prefix :].reshape(vit.grid, vit.grid)


def _layer_attention(trace: Trace, layer: int, head: int | None) -> torch.Tensor:
    attention = trace.attention[_layer_index(trace, layer)]
    if head is None:
        return attention.mean(dim=0)
    _check_index("head", head, len(attention))
    return attention[head]


def _patch_tokens(trace: Trace, vit: ViT, layer: int) -> torch.Tensor:
    return trace.tokens[_layer_index(trace, layer), vit.num_prefix :]


def _patch_index(vit: ViT, row: int, col: int) -> int:
    _check_index("row", row, vit.grid)
    _check_index("col", col, vit.grid)
    return row * vit.grid + col


def _layer_index(trace: Trace, layer: int) -> int:
    layers = len(trace.attention)
    if not -layers <= layer < layers:
        raise IndexError(f"layer {layer} is out of range for {layers} layers")
    return layer


def _check_index(name: str, index: int, size: int) -> None:
    if not 0 <= index < size:
        raise IndexError(f"{name} {index} is out of range, must be 0 to {size - 1}")


def _require_grad(grad: torch.Tensor | None, vit: ViT) -> torch.Tensor:
    if not vit.has_classifier:
        raise ValueError(f"{vit.spec.name} has no classifier, so it has no class gradients")
    if grad is None:
        raise ValueError("this trace has no gradients, pass grad_target to trace()")
    return grad
