import pytest
import torch
from conftest import build

from vitlens import heatmaps, registers
from vitlens.registers import find_register_neurons
from vitlens.trace import trace

NEURONS = [(0, 3), (0, 7), (1, 5)]
SETTINGS = {"outlier_block": 1, "highest_block": 1}


@pytest.fixture
def vit():
    return build(num_classes=10)


def activations(vit, pixels, block):
    """The hidden MLP activations of one block, [tokens, neurons]."""
    seen = []
    handle = vit.model.blocks[block].mlp.act.register_forward_hook(
        lambda *call: seen.append(call[-1][0].clone())
    )
    with torch.no_grad():
        vit.model(pixels)
    handle.remove()
    return seen[0]


def hook_count(vit):
    return sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks)
        for module in vit.model.modules()
    )


def assert_restored(vit, pixels, expected):
    assert hook_count(vit) == 0
    assert (vit.num_prefix, vit.num_registers, vit.model.num_prefix_tokens) == (1, 0, 1)
    assert torch.equal(trace(vit, pixels).tokens, expected)


def test_activation_moves_to_the_extra_token(vit, pixels):
    with registers.test_time_register(vit, []):
        before = activations(vit, pixels, 0)
    with registers.test_time_register(vit, NEURONS):
        after = activations(vit, pixels, 0)
    moved = [3, 7]
    assert torch.equal(after[1, moved], before[:, moved].amax(dim=0))
    others = torch.arange(len(after)) != 1
    assert (after[others][:, moved] == 0).all()
    untouched = [index for index in range(after.shape[1]) if index not in moved]
    assert torch.equal(after[:, untouched], before[:, untouched])


def test_each_image_in_a_batch_uses_its_own_maximum(vit, pixels):
    batch = torch.cat([pixels, -2 * pixels])
    with registers.test_time_register(vit, NEURONS), torch.no_grad():
        together = vit.model(batch)
        apart = torch.cat([vit.model(image[None]) for image in batch])
    assert torch.allclose(together, apart, atol=1e-5)


def test_extra_token_is_left_out_of_every_map(vit, pixels):
    with registers.test_time_register(vit, NEURONS):
        result = trace(vit, pixels, grad_target=3)
        assert (vit.num_prefix, vit.num_registers) == (2, 1)
        assert result.attention.shape == (3, 4, 18, 18)
        attention = result.attention[-1].mean(dim=0)
        assert torch.equal(heatmaps.raw_attention(result, vit).flatten(), attention[0, 2:])
        assert torch.equal(
            heatmaps.token_norms(result, vit, 1).flatten(), result.tokens[1, 2:].norm(dim=-1)
        )
        for method in (heatmaps.rollout, heatmaps.grad_rollout, heatmaps.legrad):
            assert method(result, vit).shape == (4, 4)


def test_extra_token_follows_existing_registers(pixels):
    vit = build(reg_tokens=4, no_embed_class=True, num_classes=0)
    plain = trace(vit, pixels).tokens
    with registers.test_time_register(vit, NEURONS):
        assert (vit.num_prefix, vit.num_registers) == (6, 5)
        assert trace(vit, pixels).tokens.shape[1] == plain.shape[1] + 1
    assert torch.equal(trace(vit, pixels).tokens, plain)


def test_model_is_restored(vit, pixels):
    expected = trace(vit, pixels).tokens
    with registers.test_time_register(vit, NEURONS):
        assert not torch.equal(trace(vit, pixels).tokens[:, 2:], expected[:, 1:])
    assert_restored(vit, pixels, expected)


def test_model_is_restored_after_an_exception(vit, pixels):
    expected = trace(vit, pixels).tokens
    with pytest.raises(RuntimeError, match="boom"), registers.test_time_register(vit, NEURONS):
        raise RuntimeError("boom")
    assert_restored(vit, pixels, expected)
    with pytest.raises(IndexError), registers.test_time_register(vit, [(0, 3), (9, 0)]):
        pass
    assert_restored(vit, pixels, expected)


def test_finds_the_neuron_that_makes_the_outlier(vit, pixels):
    patch, neuron = 6, 11

    def fire(module, inputs, output):
        output = output.clone()
        output[:, 1 + patch, neuron] = 500
        return output

    handle = vit.model.blocks[0].mlp.act.register_forward_hook(fire)
    norms = trace(vit, pixels).tokens[1, 1:].norm(dim=-1)
    assert norms.argmax() == patch
    threshold = norms.topk(2).values.mean().item()
    found = find_register_neurons(vit, [pixels], top_k=3, norm_threshold=threshold, **SETTINGS)
    handle.remove()
    assert found[0] == (0, neuron)
    assert len(set(found)) == 3
    assert hook_count(vit) == 0


def test_dense_neurons_do_not_qualify(vit, pixels):
    handle = vit.model.blocks[0].mlp.act.register_forward_hook(
        lambda module, inputs, output: output.index_fill(-1, torch.tensor([11]), 500.0)
    )
    found = find_register_neurons(vit, [pixels], top_k=20, norm_threshold=0, **SETTINGS)
    handle.remove()
    assert (0, 11) not in found


def test_no_outliers_is_an_error(vit, pixels):
    with pytest.raises(ValueError, match="no patch norm exceeds"):
        find_register_neurons(vit, [pixels], norm_threshold=1e9, **SETTINGS)
    assert hook_count(vit) == 0


def test_unsupported_architecture(small, pixels):
    with pytest.raises(ValueError, match="Eva"), registers.test_time_register(small["eva"], []):
        pass
    with pytest.raises(ValueError, match="Eva"):
        find_register_neurons(small["eva"], [pixels])
