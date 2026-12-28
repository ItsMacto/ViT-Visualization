import pytest
from conftest import PREFIX, VARIANTS
from PIL import Image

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
    image.getexif()[0x0112] = 6  # Rotate 90 degrees clockwise to display.
    crop = square_crop(image)
    assert crop.getpixel((35, 20)) == (0, 0, 255)
    assert crop.getpixel((5, 20)) == (255, 0, 0)
    assert square_crop(crop).tobytes() == crop.tobytes()


def test_transparency_becomes_white():
    assert square_crop(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)


def test_load_rejects_unknown_key():
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        load("nope")
