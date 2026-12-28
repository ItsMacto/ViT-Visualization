import pytest
import timm
import torch

from vitlens.models import ModelSpec, ViT

SMALL = {"img_size": 64, "patch_size": 16, "embed_dim": 48, "depth": 3, "num_heads": 4}


def build(arch="vit_base_patch16_224", **kwargs):
    """A small randomly initialised timm model wrapped as a ViT, on the CPU."""
    torch.manual_seed(0)
    model = timm.create_model(arch, pretrained=False, **{**SMALL, **kwargs})
    # Layer scale starts near zero, which would hide the blocks' effect on the output.
    for name, parameter in model.named_parameters():
        if "gamma" in name:
            torch.nn.init.ones_(parameter)
    return ViT(ModelSpec("small", "Small", arch, SMALL["img_size"], "test"), model, "cpu")


VARIANTS = {
    "cls": {"num_classes": 10},
    "registers": {"num_classes": 10, "reg_tokens": 4, "no_embed_class": True, "init_values": 1.0},
    "no_cls": {"num_classes": 0, "class_token": False, "global_pool": "map"},
    "eva": {"arch": "vit_base_patch16_dinov3", "num_classes": 0},
    "eva_classifier": {
        "arch": "vit_base_patch16_dinov3",
        "num_classes": 10,
        "global_pool": "token",
    },
}
PREFIX = {"cls": 1, "registers": 5, "no_cls": 0, "eva": 5, "eva_classifier": 5}


@pytest.fixture(scope="session")
def small():
    return {name: build(**kwargs) for name, kwargs in VARIANTS.items()}


@pytest.fixture
def pixels():
    return torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
