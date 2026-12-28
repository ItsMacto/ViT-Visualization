"""Test-time registers: give a trained model one extra token to hold its outliers.

Written from Algorithms 1 and 2 of "Vision Transformers Don't Need Trained Registers"
(arXiv 2506.08010). A few MLP neurons ("register neurons") create the high-norm patches that show up
as artifacts in attention maps. Moving their activation to an extra token moves the artifacts too.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from timm.models.vision_transformer import VisionTransformer

from vitlens.models import ViT

# (block, index in the block's MLP hidden layer)
Neuron = tuple[int, int]

# A neuron counts as inactive on a token when its activation is within this distance of zero.
INACTIVE = 0.5


@torch.no_grad()
def find_register_neurons(
    vit: ViT,
    images: Iterable[torch.Tensor],
    top_k: int = 50,
    norm_threshold: float = 150,
    outlier_block: int = 22,
    highest_block: int = 17,
) -> list[Neuron]:
    """The neurons that fire most on outlier patches, strongest first.

    `images` holds preprocessed [1, 3, H, W] tensors. An outlier is a patch whose norm after
    `outlier_block` exceeds `norm_threshold`; images without one are skipped. The defaults are for
    DINOv2-L. Neurons in blocks 0 to `highest_block` are scored by their mean activation over the
    outliers of an image, averaged over images. Only sparse neurons qualify, meaning those inactive
    on at least half of the tokens. That filter comes from the authors' code, not the paper.
    """
    _check_architecture(vit)
    blocks = vit.model.blocks
    activations: dict[int, torch.Tensor] = {}
    outputs: list[torch.Tensor] = []

    def record(block: int):
        return lambda module, inputs, output: activations.update({block: output[0]})

    handles = [
        blocks[block].mlp.act.register_forward_hook(record(block))
        for block in range(highest_block + 1)
    ]
    handles.append(
        blocks[outlier_block].register_forward_hook(lambda *call: outputs.append(call[-1][0]))
    )
    scores, inactive, used = 0, 0, 0
    try:
        for pixels in images:
            outputs.clear()
            vit.model(pixels)
            outliers = outputs[0][vit.num_prefix :].norm(dim=-1) > norm_threshold
            if not outliers.any():
                continue
            hidden = torch.stack([activations[block] for block in range(highest_block + 1)])
            scores += hidden[:, vit.num_prefix :][:, outliers].mean(dim=1)
            inactive += (hidden.abs() < INACTIVE).float().mean(dim=1)
            used += 1
    finally:
        for handle in handles:
            handle.remove()
    if not used:
        raise ValueError(f"no patch norm exceeds {norm_threshold} after block {outlier_block}")

    scores = scores.masked_fill(inactive / used < 0.5, -torch.inf)
    width = scores.shape[1]
    ranked = scores.flatten().topk(top_k)
    if ranked.values.isinf().any():
        raise ValueError(f"fewer than {top_k} neurons are sparse enough")
    return [divmod(index, width) for index in ranked.indices.tolist()]


@contextmanager
def test_time_register(vit: ViT, neurons: Iterable[Neuron]) -> Iterator[ViT]:
    """Add one zero token to the model and move the activation of `neurons` into it.

    At each neuron the new token gets the maximum over all tokens and every other token gets zero.
    The token sits after the existing prefix and counts as a register, so traces and heatmaps work
    unchanged and leave it out. The model is restored on exit. No neurons means an empty token.
    """
    _check_architecture(vit)
    model = vit.model
    position = vit.num_prefix
    by_block: dict[int, list[int]] = defaultdict(list)
    for block, neuron in neurons:
        by_block[block].append(neuron)

    def add_token(module, inputs):
        tokens = inputs[0]
        empty = torch.zeros_like(tokens[:, :1])
        return torch.cat([tokens[:, :position], empty, tokens[:, position:]], dim=1)

    def move(indices: list[int]):
        def hook(module, inputs, output):
            moved = output.clone()
            moved[..., indices] = 0
            moved[:, position, indices] = output[..., indices].amax(dim=1)
            return moved

        return hook

    handles = []
    prefix, registers = model.num_prefix_tokens, vit.num_registers
    try:
        handles.append(model.blocks[0].register_forward_pre_hook(add_token))
        for block, indices in by_block.items():
            handles.append(model.blocks[block].mlp.act.register_forward_hook(move(indices)))
        model.num_prefix_tokens = prefix + 1
        vit.num_prefix, vit.num_registers = position + 1, registers + 1
        yield vit
    finally:
        for handle in handles:
            handle.remove()
        model.num_prefix_tokens = prefix
        vit.num_prefix, vit.num_registers = position, registers


def _check_architecture(vit: ViT) -> None:
    # Eva, used by DINOv3, ties rotary position embeddings to the original token count.
    if not isinstance(vit.model, VisionTransformer):
        raise ValueError(f"test-time registers do not support {type(vit.model).__name__} models")
