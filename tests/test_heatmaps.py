from types import SimpleNamespace

import pytest
import torch
from conftest import PREFIX, VARIANTS

from vitlens import heatmaps
from vitlens.trace import Trace, trace

LAYER_MAPS = {
    "raw_attention": lambda t, v, layer: heatmaps.raw_attention(t, v, layer),
    "patch_attention": lambda t, v, layer: heatmaps.patch_attention(t, v, 0, 0, layer),
    "patch_similarity": lambda t, v, layer: heatmaps.patch_similarity(t, v, 0, 0, layer),
    "token_norms": heatmaps.token_norms,
    "pca_rgb": heatmaps.pca_rgb,
}


def fake(prefix, grid=4, layers=2, heads=2, dim=8):
    """A trace with no signal, plus the layout the heatmaps need to read it."""
    count = prefix + grid**2
    vit = SimpleNamespace(
        spec=SimpleNamespace(name="Fake"),
        grid=grid,
        num_prefix=prefix,
        has_cls=prefix > 0,
        has_classifier=True,
    )
    result = Trace(
        attention=torch.zeros(layers, heads, count, count),
        tokens=torch.zeros(layers, count, dim),
        attention_grad=torch.zeros(layers, heads, count, count),
        layer_grad=torch.zeros(layers, heads, count, count),
    )
    return result, vit


@pytest.mark.parametrize("name", VARIANTS)
def test_every_map_is_a_finite_grid(small, pixels, name):
    vit = small[name]
    result = trace(vit, pixels)
    for make in LAYER_MAPS.values():
        heatmap = make(result, vit, -1)
        assert heatmap.shape[:2] == (4, 4)
        assert heatmap.isfinite().all()
    assert heatmaps.pca_rgb(result, vit, 0).shape == (4, 4, 3)
    assert heatmaps.rollout(result, vit).shape == (4, 4)


@pytest.mark.parametrize("name", VARIANTS)
def test_last_layer_map_matches_direct_indexing(small, pixels, name):
    vit, prefix = small[name], PREFIX[name]
    result = trace(vit, pixels)
    attention = result.attention[-1].mean(0)
    summary = attention[0] if vit.has_cls else attention.mean(0)
    assert torch.allclose(heatmaps.raw_attention(result, vit).flatten(), summary[prefix:])
    assert torch.allclose(
        heatmaps.patch_attention(result, vit, 2, 1, -1, head=3).flatten(),
        result.attention[-1, 3, prefix + 9, prefix:],
    )


@pytest.mark.parametrize("prefix", [0, 1, 5])
def test_prefix_tokens_do_not_shift_patches(prefix):
    result, vit = fake(prefix)
    target = prefix + 2 * 4 + 3  # Row 2, column 3.
    result.attention[..., target] = 1
    result.attention_grad[..., target] = 1
    result.layer_grad[..., target] = 1
    result.tokens[:, target] = 5
    maps = [
        heatmaps.raw_attention(result, vit),
        heatmaps.rollout(result, vit),
        heatmaps.grad_rollout(result, vit),
        heatmaps.legrad(result, vit),
        heatmaps.patch_attention(result, vit, 0, 0, 0),
        heatmaps.patch_similarity(result, vit, 2, 3, 0),
        heatmaps.token_norms(result, vit, 0),
    ]
    for heatmap in maps:
        assert heatmap.argmax() == 2 * 4 + 3


@pytest.mark.parametrize("name", VARIANTS)
def test_patch_position_in_the_image_reaches_the_same_cell(small, name):
    vit = small[name]
    images = torch.zeros(1, 3, 64, 64)
    before = trace(vit, images).tokens[0]
    images[:, :, 32:48, 48:64] = 3  # Row 2, column 3.
    after = trace(vit, images).tokens[0]
    change = (after - before).norm(dim=-1)[vit.num_prefix :]
    assert change.argmax() == 2 * 4 + 3


def test_rollout_by_hand():
    result, vit = fake(1, grid=1, heads=1)
    result.attention[:] = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
    mixed = torch.tensor([[0.75, 0.25], [0.1, 0.9]])
    assert heatmaps.rollout(result, vit).item() == pytest.approx((mixed @ mixed)[0, 1].item())


def test_grad_rollout_by_hand():
    result, vit = fake(1, grid=1, heads=2)
    result.attention[:] = 0.5
    result.attention_grad[:, 0] = 2
    result.attention_grad[:, 1] = -2  # Clamped away before the head average.
    step = torch.eye(2) + torch.full((2, 2), 0.5)
    assert heatmaps.grad_rollout(result, vit).item() == pytest.approx((step @ step)[0, 1].item())


def test_legrad_by_hand():
    result, vit = fake(1, grid=1, heads=2)
    result.layer_grad[0, 0] = torch.tensor([[1.0, 3.0], [0.0, -9.0]])
    # 3 over 2 heads and 2 queries, then averaged over 2 layers.
    assert heatmaps.legrad(result, vit).item() == pytest.approx(3 / 4 / 2)


@pytest.mark.parametrize("method", [heatmaps.legrad, heatmaps.grad_rollout])
def test_gradient_methods_explain_what_is_missing(small, pixels, method):
    with pytest.raises(ValueError, match="no classifier"):
        method(trace(small["eva"], pixels), small["eva"])
    with pytest.raises(ValueError, match="grad_target"):
        method(trace(small["cls"], pixels), small["cls"])


@pytest.mark.parametrize("make", LAYER_MAPS.values(), ids=LAYER_MAPS)
@pytest.mark.parametrize("layer", [-3, 2])
def test_layer_out_of_range(make, layer):
    with pytest.raises(IndexError, match="layer"):
        make(*fake(1), layer)


@pytest.mark.parametrize("head", [-1, 2])
def test_head_out_of_range(head):
    result, vit = fake(1)
    with pytest.raises(IndexError, match="head"):
        heatmaps.raw_attention(result, vit, head=head)
    with pytest.raises(IndexError, match="head"):
        heatmaps.patch_attention(result, vit, 0, 0, 0, head=head)


@pytest.mark.parametrize(("row", "col"), [(-1, 0), (0, -1), (4, 0), (0, 4)])
def test_patch_out_of_range(row, col):
    result, vit = fake(1)
    with pytest.raises(IndexError, match="row|col"):
        heatmaps.patch_attention(result, vit, row, col, 0)
    with pytest.raises(IndexError, match="row|col"):
        heatmaps.patch_similarity(result, vit, row, col, 0)


def test_normalize():
    scaled = heatmaps.normalize(torch.tensor([[2.0, 4.0], [6.0, 3.0]]))
    assert torch.allclose(scaled, torch.tensor([[0.0, 0.5], [1.0, 0.25]]))


def test_constant_maps_have_no_nan():
    result, vit = fake(1)
    assert torch.equal(heatmaps.normalize(torch.full((4, 4), 0.3)), torch.zeros(4, 4))
    assert torch.equal(heatmaps.pca_rgb(result, vit, 0), torch.zeros(4, 4, 3))
    assert heatmaps.patch_similarity(result, vit, 0, 0, 0).isfinite().all()


def test_similarity_to_itself_is_one(small, pixels):
    result = trace(small["registers"], pixels)
    heatmap = heatmaps.patch_similarity(result, small["registers"], 1, 2, 0)
    assert heatmap[1, 2] == pytest.approx(1)
