import pytest
import timm
import torch
from PIL import Image, ImageDraw

from vitlens import heatmaps
from vitlens.models import MODELS, load
from vitlens.server import describe
from vitlens.trace import trace

pytestmark = pytest.mark.slow

GRID_PREFIX_LAYERS_HEADS = {
    "vit": (14, 1, 12, 12),
    "deit3": (14, 1, 12, 12),
    "clip": (14, 1, 12, 12),
    "siglip2": (14, 0, 12, 12),
    "dino": (14, 1, 12, 12),
    "dinov2": (24, 1, 24, 16),
    "dinov2_reg": (24, 5, 24, 16),
    "dinov3": (24, 5, 12, 12),
}


def scene():
    image = Image.new("RGB", (480, 480), (120, 160, 90))
    ImageDraw.Draw(image).ellipse((100, 140, 300, 340), fill=(200, 60, 40))
    return image


@pytest.mark.parametrize("key", MODELS)
def test_pretrained_model(key):
    vit = load(key)
    pixels = vit.preprocess(scene())
    grid, prefix, layers, heads = GRID_PREFIX_LAYERS_HEADS[key]
    assert (vit.grid, vit.num_prefix) == (grid, prefix)
    info = describe(vit.spec)
    assert (info["grid"], info["layers"], info["heads"]) == (grid, layers, heads)
    assert info["registers"] == vit.num_registers
    assert (info["has_cls"], info["has_classifier"]) == (vit.has_cls, vit.has_classifier)

    spec = vit.spec
    untouched = timm.create_model(spec.timm_id, pretrained=True, img_size=spec.image_size)
    untouched = untouched.eval().to(vit.device)
    assert untouched.blocks[0].attn.fused_attn
    with torch.no_grad():
        expected = untouched.forward_features(pixels)

    result = trace(vit, pixels)
    count = prefix + grid**2
    assert expected.shape[1] == count
    assert result.attention.shape == (layers, heads, count, count)
    assert torch.allclose(result.attention.sum(-1), torch.ones(()), atol=1e-4)
    with torch.no_grad():
        captured = vit.model.norm(result.tokens[-1:].to(vit.device))
    assert (captured - expected).norm() / expected.norm() < 1e-3

    row, col, patch = 3, 9, spec.image_size // grid
    repainted = pixels.clone()
    repainted[:, :, row * patch : (row + 1) * patch, col * patch : (col + 1) * patch] = 2
    change = (trace(vit, repainted).tokens[0] - result.tokens[0]).norm(dim=-1)[prefix:]
    assert divmod(change.argmax().item(), grid) == (row, col)

    if vit.has_classifier:
        result = trace(vit, pixels, grad_target=result.logits.argmax().item())
        for method in (heatmaps.legrad, heatmaps.grad_rollout):
            heatmap = method(result, vit)
            assert heatmap.isfinite().all()
            assert heatmap.max() > heatmap.min()
