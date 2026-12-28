import numpy as np
import pytest
import torch
from conftest import PREFIX, VARIANTS
from PIL import Image

from vitlens.models import MODELS, load, square_crop


@pytest.mark.parametrize("name", VARIANTS)
def test_token_layout(small, name):
    vit = small[name]
    assert vit.grid == 4
    assert vit.num_prefix == PREFIX[name]
    assert vit.has_cls == (name != "no_cls")
    assert vit.num_registers == max(PREFIX[name] - 1, 0)
    assert vit.has_classifier == (VARIANTS[name]["num_classes"] > 0)


@pytest.mark.parametrize("size", [(300, 100), (100, 300), (1, 1), (7, 3), (64, 64)])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P", "1", "CMYK", "I;16"])
def test_preprocess_accepts_any_image(small, size, mode):
    pixels = small["cls"].preprocess(Image.new(mode, size))
    assert pixels.shape == (1, 3, 64, 64)
    assert pixels.isfinite().all()


def test_square_crop_takes_the_centre():
    image = Image.new("RGB", (300, 100), "red")
    image.paste("blue", (100, 0, 200, 100))
    crop = square_crop(image)
    assert crop.size == (100, 100)
    assert crop.getcolors() == [(10_000, (0, 0, 255))]


def test_square_crop_applies_exif_rotation_once():
    image = Image.new("RGB", (40, 40), "red")
    image.paste("blue", (0, 0, 40, 20))
    image.getexif()[0x0112] = 6  # Rotate 90 degrees clockwise to display.
    crop = square_crop(image)
    assert crop.getpixel((35, 20)) == (0, 0, 255)
    assert crop.getpixel((5, 20)) == (255, 0, 0)
    assert square_crop(crop).tobytes() == crop.tobytes()


def test_transparency_becomes_white():
    assert square_crop(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)


def test_sixteen_bit_greyscale_keeps_its_range():
    image = Image.fromarray(np.full((4, 4), 32768, dtype=np.uint16))
    assert square_crop(image).getpixel((0, 0)) == (128, 128, 128)


def test_preprocess_keeps_orientation(small):
    image = Image.new("RGB", (64, 64))
    image.paste("white", (0, 0, 16, 16))
    pixels = small["cls"].preprocess(image)
    assert torch.argmax(pixels[0, 0]) < 16 * 64
    assert pixels[0, :, :14, :14].mean() > pixels[0, :, 20:, :].mean()
    assert pixels[0, :, :14, :14].mean() > pixels[0, :, :, 20:].mean()


def test_registry():
    assert list(MODELS) == [
        "vit",
        "deit3",
        "clip",
        "siglip2",
        "dino",
        "dinov2",
        "dinov2_reg",
        "dinov3",
    ]
    assert all(spec.key == key for key, spec in MODELS.items())


def test_load_rejects_unknown_key():
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        load("nope")
