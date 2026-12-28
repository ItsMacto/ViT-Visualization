"""Turn a trace into [grid, grid] maps over image patches.

Attention is read from the CLS token, or averaged over all patches in models without one.
"""

import torch
from torch.nn import functional as F

from vitlens.models import ViT
from vitlens.trace import Trace


def raw_attention(trace: Trace, vit: ViT, layer: int = -1, head: int | None = None) -> torch.Tensor:
    """Attention to each patch in one layer, averaged over heads unless one is given."""
    return _read_out(_layer_attention(trace, layer, head), vit)


def rollout(trace: Trace, vit: ViT) -> torch.Tensor:
    """Attention rollout (arXiv 2005.00928)."""
    identity = torch.eye(trace.attention.shape[-1])
    flow = identity
    for attention in trace.attention.mean(dim=1):
        flow = (attention + identity) / 2 @ flow
    return _read_out(flow, vit)


def grad_rollout(trace: Trace, vit: ViT) -> torch.Tensor:
    """Gradient-weighted rollout by Chefer et al. (arXiv 2103.15679, equations 5 and 6)."""
    grad = _require_grad(trace.attention_grad, vit)
    relevance = torch.eye(trace.attention.shape[-1])
    for weighted in (grad * trace.attention).clamp(min=0).mean(dim=1):
        relevance = relevance + weighted @ relevance
    return _read_out(relevance, vit)


def legrad(trace: Trace, vit: ViT) -> torch.Tensor:
    """LeGrad (arXiv 2404.03214) over all layers; the authors' code defaults to the last two."""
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
    """First three principal components of this image's patches as colours, [grid, grid, 3]."""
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


def _read_out(matrix: torch.Tensor, vit: ViT) -> torch.Tensor:
    return _to_grid(matrix[0] if vit.has_cls else matrix[vit.num_prefix :].mean(dim=0), vit)


def _to_grid(values: torch.Tensor, vit: ViT) -> torch.Tensor:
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
