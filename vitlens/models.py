"""The models being compared, and the preprocessing they share."""

from dataclasses import dataclass

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.transforms import functional as F


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    timm_id: str
    image_size: int
    family: str


MODELS = {
    spec.key: spec
    for spec in (
        ModelSpec("vit", "ViT", "vit_base_patch16_224.augreg2_in21k_ft_in1k", 224, "supervised"),
        ModelSpec("deit3", "DeiT III", "deit3_base_patch16_224.fb_in1k", 224, "supervised"),
        ModelSpec(
            "clip",
            "CLIP (ImageNet fine-tuned)",
            "vit_base_patch16_clip_224.laion2b_ft_in1k",
            224,
            "image-text",
        ),
        ModelSpec("siglip2", "SigLIP 2", "vit_base_patch16_siglip_224.v2_webli", 224, "image-text"),
        ModelSpec("dino", "DINO", "vit_base_patch16_224.dino", 224, "self-supervised"),
        ModelSpec("dinov2", "DINOv2-L", "vit_large_patch14_dinov2.lvd142m", 336, "self-supervised"),
        ModelSpec(
            "dinov2_reg",
            "DINOv2-L + registers",
            "vit_large_patch14_reg4_dinov2.lvd142m",
            336,
            "self-supervised",
        ),
        ModelSpec("dinov3", "DINOv3", "vit_base_patch16_dinov3.lvd1689m", 384, "self-supervised"),
    )
}


class ViT:
    """A timm VisionTransformer or Eva with its token layout.

    Tokens are ordered CLS (if any), registers (if any), then `grid * grid` patches row by row.
    Fused attention is switched off so that attention weights can be read.
    """

    def __init__(self, spec: ModelSpec, model: nn.Module, device: str | torch.device):
        self.spec = spec
        self.device = torch.device(device)
        self.model = model.eval().requires_grad_(False).to(self.device)
        for block in self.model.blocks:
            block.attn.fused_attn = False
        self.grid: int = model.patch_embed.grid_size[0]
        self.num_prefix: int = model.num_prefix_tokens
        self.has_cls: bool = model.cls_token is not None
        self.num_registers = self.num_prefix - self.has_cls
        self.has_classifier: bool = model.num_classes > 0

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Square-crop, resize and normalise to [1, 3, image_size, image_size]."""
        size = self.spec.image_size
        resized = square_crop(image).resize((size, size), Image.Resampling.BICUBIC)
        config = self.model.pretrained_cfg
        pixels = F.normalize(F.to_tensor(resized), config["mean"], config["std"])
        return pixels.unsqueeze(0).to(self.device)


def load(key: str, device: str | torch.device | None = None) -> ViT:
    """Load pretrained weights, downloading them on first use."""
    if key not in MODELS:
        raise ValueError(f"unknown model {key!r}, choose from {', '.join(MODELS)}")
    spec = MODELS[key]
    model = timm.create_model(spec.timm_id, pretrained=True, img_size=spec.image_size)
    return ViT(spec, model, device or _default_device())


def square_crop(image: Image.Image) -> Image.Image:
    """Return the upright RGB centre square of an image, with transparency on white."""
    image = _to_rgb(ImageOps.exif_transpose(image))
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode.startswith("I;16"):
        # Pillow clips 16-bit values to 255 instead of scaling them.
        image = Image.fromarray((np.asarray(image) // 256).astype(np.uint8))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image)
    return image.convert("RGB")


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
