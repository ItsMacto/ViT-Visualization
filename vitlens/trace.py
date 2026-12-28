"""Record what happens inside a vision transformer during one forward pass."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vitlens.models import ViT


@dataclass(frozen=True)
class Trace:
    """Activations for one image, on the CPU. Prefix tokens are included everywhere.

    attention: softmax weights [layers, heads, queries, keys]; every row sums to 1.
    tokens: block outputs [layers, tokens, dim], before the model's final norm.
    logits: [classes], or None for a model without a classifier.
    attention_grad: gradient of the target logit with respect to `attention`.
    layer_grad: like `attention_grad`, but layer l is differentiated against LeGrad's score for
        that layer: the mean of all block l output tokens, passed through the final norm and
        classifier.
    """

    attention: torch.Tensor
    tokens: torch.Tensor
    logits: torch.Tensor | None = None
    attention_grad: torch.Tensor | None = None
    layer_grad: torch.Tensor | None = None


def trace(vit: ViT, pixels: torch.Tensor, grad_target: int | None = None) -> Trace:
    """Run the model on one preprocessed image, with gradients of class `grad_target` if given.

    Uses temporary hooks, so concurrent calls on the same model need a lock.
    """
    size = vit.spec.image_size
    if pixels.shape != (1, 3, size, size):
        raise ValueError(f"expected pixels of shape (1, 3, {size}, {size}), got {pixels.shape}")
    if grad_target is not None:
        _check_target(vit, grad_target)

    with torch.set_grad_enabled(grad_target is not None), _capture(vit) as (attention, tokens):
        # The weights are frozen, so the graph has to start from the input.
        pixels = pixels.detach().requires_grad_(grad_target is not None)
        output = vit.model(pixels)

    attention_grad = layer_grad = None
    if grad_target is not None:
        attention_grad = _stack(
            torch.autograd.grad(output[0, grad_target], attention, retain_graph=True)
        )
        layer_grad = _stack(_layer_grads(vit, attention, tokens, grad_target))
    return Trace(
        attention=_stack(attention),
        tokens=_stack(tokens),
        logits=output[0].detach().cpu() if vit.has_classifier else None,
        attention_grad=attention_grad,
        layer_grad=layer_grad,
    )


@contextmanager
def _capture(vit: ViT) -> Iterator[tuple[list[torch.Tensor], list[torch.Tensor]]]:
    """Collect each block's attention weights and output tokens.

    With fused attention off, every timm attention class passes its softmax output through
    `attn_drop`, which does nothing in eval mode.
    """
    attention: list[torch.Tensor] = []
    tokens: list[torch.Tensor] = []
    handles = []
    for block in vit.model.blocks:
        handles += [
            block.attn.attn_drop.register_forward_hook(lambda *call: attention.append(call[-1])),
            block.register_forward_hook(lambda *call: tokens.append(call[-1])),
        ]
    try:
        yield attention, tokens
    finally:
        for handle in handles:
            handle.remove()


def _layer_grads(
    vit: ViT, attention: list[torch.Tensor], tokens: list[torch.Tensor], target: int
) -> list[torch.Tensor]:
    model = vit.model
    grads = []
    for weights, output in zip(attention, tokens, strict=True):
        # timm applies either `norm` or `fc_norm`; the other is an identity.
        logit = model.head(model.fc_norm(model.norm(output.mean(dim=1))))[0, target]
        grads += torch.autograd.grad(logit, weights, retain_graph=True)
    return grads


def _check_target(vit: ViT, target: int) -> None:
    if not vit.has_classifier:
        raise ValueError(f"{vit.spec.name} has no classifier, so it has no class gradients")
    if not 0 <= target < vit.model.num_classes:
        raise IndexError(f"class {target} is out of range for {vit.model.num_classes} classes")


def _stack(batches: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.cat([batch.detach() for batch in batches]).cpu()
