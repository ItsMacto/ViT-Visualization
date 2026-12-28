import pytest
import timm
import torch
from conftest import PREFIX, VARIANTS

from vitlens.models import ModelSpec, ViT
from vitlens.trace import trace


@pytest.mark.parametrize("name", VARIANTS)
def test_shapes_and_rows_sum_to_one(small, pixels, name):
    result = trace(small[name], pixels)
    tokens = PREFIX[name] + 16
    assert result.attention.shape == (3, 4, tokens, tokens)
    assert result.tokens.shape == (3, tokens, 48)
    assert torch.allclose(result.attention.sum(-1), torch.ones(3, 4, tokens), atol=1e-5)
    assert result.attention_grad is None
    assert (result.logits is not None) == small[name].has_classifier


@pytest.mark.parametrize("arch", ["vit_tiny_patch16_224", "vit_small_patch16_dinov3"])
def test_capture_matches_the_untouched_fused_model(arch):
    model = timm.create_model(arch, pretrained=False, img_size=64, num_classes=10).eval()
    assert model.blocks[0].attn.fused_attn
    pixels = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = model(pixels)[0]
    result = trace(ViT(ModelSpec("small", "Small", arch, 64), model, "cpu"), pixels)
    assert torch.allclose(result.logits, expected, atol=1e-5)
    with torch.no_grad():
        from_tokens = model.forward_head(model.norm(result.tokens[-1:]))[0]
    assert torch.allclose(from_tokens, expected, atol=1e-5)


def test_hooks_are_removed(small, pixels):
    trace(small["cls"], pixels)
    assert not any(module._forward_hooks for module in small["cls"].model.modules())


def nudged_score(vit, pixels, score, index, amount):
    """The score after adding `amount` to one attention weight."""
    layer, *position = index

    def hook(module, inputs, output):
        output = output.clone()
        output[0, *position] += amount
        return output

    handle = vit.model.blocks[layer].attn.attn_drop.register_forward_hook(hook)
    try:
        return score(vit, pixels, layer)
    finally:
        handle.remove()


@torch.no_grad()
def final_logit(vit, pixels, layer):
    return vit.model(pixels)[0, 3].item()


@torch.no_grad()
def legrad_score(vit, pixels, layer):
    mean_token = trace(vit, pixels).tokens[layer].mean(dim=0, keepdim=True)
    return vit.model.head(vit.model.norm(mean_token))[0, 3].item()


@pytest.mark.parametrize("query", [0, 9])
@pytest.mark.parametrize(
    ("field", "score"), [("attention_grad", final_logit), ("layer_grad", legrad_score)]
)
@pytest.mark.parametrize("name", ["cls", "registers", "eva"])
def test_gradient_matches_finite_difference(small, pixels, name, field, score, query):
    vit = small[name]
    grad = getattr(trace(vit, pixels, grad_target=3), field)
    assert grad.shape == (3, 4, vit.num_prefix + 16, vit.num_prefix + 16)
    index, step = (1, 2, query, 7), 1e-2
    above = nudged_score(vit, pixels, score, index, step)
    below = nudged_score(vit, pixels, score, index, -step)
    assert grad[index].item() == pytest.approx((above - below) / (2 * step), rel=0.05, abs=1e-4)


def test_bad_requests_are_explained(small, pixels):
    with pytest.raises(ValueError, match="no classifier"):
        trace(small["no_cls"], pixels, grad_target=0)
    with pytest.raises(IndexError, match="class 10"):
        trace(small["cls"], pixels, grad_target=10)
    with pytest.raises(ValueError, match="expected pixels"):
        trace(small["eva"], torch.zeros(1, 3, 32, 32))
