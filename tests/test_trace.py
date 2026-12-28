import pytest
import timm
import torch
from conftest import PREFIX, VARIANTS, build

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
    result = trace(ViT(ModelSpec("small", "Small", arch, 64, "test"), model, "cpu"), pixels)
    assert torch.allclose(result.logits, expected, atol=1e-5)


@pytest.mark.parametrize("name", VARIANTS)
def test_hooks_are_removed(small, pixels, name):
    trace(small[name], pixels)
    assert not any(module._forward_hooks for module in small[name].model.modules())


@pytest.mark.parametrize("name", VARIANTS)
def test_block_outputs_lead_to_the_model_output(small, pixels, name):
    model = small[name].model
    result = trace(small[name], pixels)
    with torch.no_grad():
        assert torch.allclose(
            model.norm(result.tokens[-1:]), model.forward_features(pixels), atol=1e-5
        )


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
@pytest.mark.parametrize("name", ["cls", "registers", "eva_classifier"])
def test_gradient_matches_finite_difference(small, pixels, name, field, score, query):
    vit = small[name]
    grad = getattr(trace(vit, pixels, grad_target=3), field)
    assert grad.shape == (3, 4, vit.num_prefix + 16, vit.num_prefix + 16)
    index, step = (1, 2, query, 7), 1e-2
    above = nudged_score(vit, pixels, score, index, step)
    below = nudged_score(vit, pixels, score, index, -step)
    assert grad[index].item() == pytest.approx((above - below) / (2 * step), rel=0.05, abs=1e-4)


def test_layer_gradient_supports_average_pooled_models(pixels):
    vit = build(num_classes=10, global_pool="avg")
    model, result = vit.model, trace(vit, pixels, grad_target=3)
    assert isinstance(model.norm, torch.nn.Identity)
    assert result.layer_grad.abs().sum(dim=(1, 2, 3)).gt(0).all()


@pytest.mark.parametrize("name", ["no_cls", "eva"])
def test_gradient_needs_a_classifier(small, pixels, name):
    with pytest.raises(ValueError, match="no classifier"):
        trace(small[name], pixels, grad_target=0)


@pytest.mark.parametrize("target", [-1, 10])
def test_gradient_target_out_of_range(small, pixels, target):
    with pytest.raises(IndexError, match="class"):
        trace(small["cls"], pixels, grad_target=target)


@pytest.mark.parametrize("shape", [(2, 3, 64, 64), (1, 3, 32, 32), (3, 64, 64)])
def test_wrong_input_shape(small, shape):
    with pytest.raises(ValueError, match="expected pixels"):
        trace(small["eva"], torch.zeros(shape))
