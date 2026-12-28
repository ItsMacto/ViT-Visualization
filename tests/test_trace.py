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


@pytest.mark.parametrize("name", ["cls", "registers", "eva_classifier"])
def test_gradient_matches_finite_difference(small, pixels, name):
    vit = small[name]
    result = trace(vit, pixels, grad_target=3)
    assert result.attention_grad.shape == result.attention.shape
    layer, head, query, key, step = 1, 2, 0, 7, 1e-2

    def nudged(amount):
        def hook(module, inputs, output):
            output = output.clone()
            output[0, head, query, key] += amount
            return output

        handle = vit.model.blocks[layer].attn.attn_drop.register_forward_hook(hook)
        with torch.no_grad():
            logit = vit.model(pixels)[0, 3]
        handle.remove()
        return logit

    slope = (nudged(step) - nudged(-step)) / (2 * step)
    assert result.attention_grad[layer, head, query, key] == pytest.approx(slope.item(), rel=0.05)


def test_layer_gradient_equals_full_gradient_in_the_last_layer(small, pixels):
    result = trace(small["cls"], pixels, grad_target=3)
    assert torch.allclose(result.layer_grad[-1], result.attention_grad[-1], atol=1e-6)
    assert not torch.allclose(result.layer_grad[0], result.attention_grad[0], atol=1e-6)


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
