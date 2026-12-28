import pytest
import torch
from conftest import PREFIX, VARIANTS
from PIL import ExifTags, Image

from vitlens.models import load, square_crop


@pytest.mark.parametrize("name", VARIANTS)
def test_token_layout(small, name):
    vit = small[name]
    assert vit.grid == 4
    assert vit.num_prefix == PREFIX[name]
    assert vit.has_cls == (name != "no_cls")
    assert vit.has_classifier == (VARIANTS[name]["num_classes"] > 0)


@pytest.mark.parametrize(
    ("mode", "size"),
    [("RGB", (300, 100)), ("RGBA", (100, 300)), ("L", (7, 3)), ("P", (64, 64)), ("RGB", (1, 1))],
)
def test_preprocess_accepts_any_image(small, mode, size):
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
    image.getexif()[ExifTags.Base.Orientation] = 6
    crop = square_crop(image)
    assert crop.getpixel((35, 20)) == (0, 0, 255)
    assert crop.getpixel((5, 20)) == (255, 0, 0)
    assert square_crop(crop).tobytes() == crop.tobytes()


def test_transparency_becomes_white():
    assert square_crop(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)


def test_sixteen_bit_greyscale_keeps_its_range():
    assert square_crop(Image.new("I;16", (4, 4), 32768)).getpixel((0, 0)) == (128, 128, 128)


def test_preprocess_normalises_colours(small):
    vit = small["eva"]
    mean, std = (torch.tensor(vit.model.pretrained_cfg[key]) for key in ("mean", "std"))
    pixels = vit.preprocess(Image.new("RGB", (64, 64), "white"))
    assert torch.allclose(pixels[0, :, 0, 0], (1 - mean) / std)


def test_load_rejects_unknown_key():
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        load("nope")
