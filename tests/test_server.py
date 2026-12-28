import io
import json
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vitlens import server
from vitlens.models import ModelSpec
from vitlens.trace import Trace

GRID, LAYERS, HEADS, DIM = 4, 3, 2, 8


class FakeViT:
    def __init__(self, info):
        self.grid = info.grid
        self.has_cls = info.has_cls
        self.has_classifier = info.has_classifier
        self.num_prefix = info.has_cls + info.registers
        self.spec = SimpleNamespace(key=info.key, name=info.name)

    def preprocess(self, image):
        return torch.tensor(list(image.resize((8, 8)).tobytes()), dtype=torch.float32)


class FakeModels:
    """Replaces model loading and tracing, recording every run."""

    def __init__(self):
        shape = {"family": "test", "grid": GRID, "layers": LAYERS, "heads": HEADS}
        self.info = {
            "classifier": server.ModelInfo(
                "classifier", "Classifier", registers=4, has_cls=True, has_classifier=True, **shape
            ),
            "plain": server.ModelInfo(
                "plain", "Plain", registers=0, has_cls=False, has_classifier=False, **shape
            ),
        }
        self.specs = {
            key: ModelSpec(key, info.name, "", 64, "test") for key, info in self.info.items()
        }
        self.runs = []
        self.delay = 0
        self.started = threading.Event()
        self.token_value = None

    def load(self, key):
        return FakeViT(self.info[key])

    def trace(self, vit, pixels, grad_target=None):
        self.runs.append((vit.spec.key, grad_target))
        self.started.set()
        time.sleep(self.delay)
        generator = torch.Generator().manual_seed(int(pixels.sum()))
        count = vit.num_prefix + GRID**2
        attention = torch.rand(LAYERS, HEADS, count, count, generator=generator).softmax(-1)
        tokens = torch.randn(LAYERS, count, DIM, generator=generator)
        if self.token_value is not None:
            tokens = torch.full_like(tokens, self.token_value)
        grad = None if grad_target is None else torch.rand_like(attention)
        logits = torch.tensor([0.0, 2.0, 1.0]) if vit.has_classifier else None
        return Trace(attention, tokens, logits, attention_grad=grad, layer_grad=grad)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    fake = FakeModels()
    picture((40, 20)).save(tmp_path / "sample.jpg")
    monkeypatch.setattr(server, "MODELS", fake.specs)
    monkeypatch.setattr(server, "SAMPLES", tmp_path)
    monkeypatch.setattr(server, "describe", lambda spec: fake.info[spec.key])
    monkeypatch.setattr(server, "load", fake.load)
    monkeypatch.setattr(server, "trace", fake.trace)
    return fake


@pytest.fixture
def client(fake):
    return TestClient(server.create_app(), raise_server_exceptions=False)


def picture(size=(40, 30), mode="RGB", colour=None):
    return Image.new(
        mode, size, colour or 128 if mode == "L" else colour or (200, 100, 50, 80)[: len(mode)]
    )


def encode(image, format="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, format, **options)
    return buffer.getvalue()


def upload(client, data):
    return client.post("/api/images", files={"file": ("image", data)})


def get_map(client, **params):
    return client.get("/api/map", params={"image_id": "sample", "model": "classifier", **params})


def assert_error(response, status, *words):
    assert response.status_code == status, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert detail.endswith(".")
    for word in words:
        assert word in detail


def test_models_lists_shape_and_token_layout(client):
    classifier, plain = client.get("/api/models").json()
    assert classifier == {
        "key": "classifier", "name": "Classifier", "family": "test", "grid": GRID, "layers": LAYERS,
        "heads": HEADS, "registers": 4, "has_cls": True, "has_classifier": True,
    }  # fmt: skip
    assert not plain["has_cls"] and not plain["has_classifier"]


def test_describe_reads_a_real_architecture_without_weights():
    spec = ModelSpec("reg", "Reg", "vit_large_patch14_reg4_dinov2.lvd142m", 336, "test")
    info = server.describe(spec)
    assert (info.grid, info.layers, info.heads, info.registers) == (24, 24, 16, 4)
    assert info.has_cls and not info.has_classifier


def test_sample_is_served_cropped_and_usable_as_an_image_id(client):
    (sample,) = client.get("/api/samples").json()
    image = Image.open(io.BytesIO(client.get(sample["url"]).content))
    assert image.size == (20, 20)
    assert get_map(client, image_id=sample["id"], kind="norms", layer=0).status_code == 200


PARAMS = {
    "attention": {"layer": 2},
    "rollout": {},
    "legrad": {},
    "grad_rollout": {},
    "patch_attention": {"layer": 0, "row": 3, "col": 0},
    "similarity": {"layer": 1, "row": 0, "col": 3},
    "norms": {"layer": 0},
    "pca": {"layer": 0},
}


@pytest.mark.parametrize("kind", server.KINDS)
def test_every_kind_returns_a_grid(client, kind):
    body = get_map(client, kind=kind, **PARAMS[kind]).json()
    values = torch.tensor(body["rgb" if kind == "pca" else "values"])
    assert body["grid"] == GRID
    assert values.shape == ((GRID, GRID, 3) if kind == "pca" else (GRID, GRID))


def test_similarity_peaks_at_the_requested_row_and_column(client):
    values = get_map(client, kind="similarity", layer=0, row=1, col=2).json()["values"]
    assert values[1][2] == pytest.approx(1) == max(map(max, values))


def test_no_head_is_the_mean_over_heads(client):
    def values(**params):
        return torch.tensor(get_map(client, kind="attention", layer=1, **params).json()["values"])

    mean = (values(head=0) + values(head=1)) / 2
    assert torch.allclose(values(), mean, rtol=2e-3)


@pytest.mark.parametrize(
    ("name", "value"), [("layer", LAYERS), ("head", HEADS), ("row", GRID), ("col", GRID)]
)
def test_out_of_range_index_is_explained(client, name, value):
    params = {"kind": "patch_attention", "layer": 0, "head": 0, "row": 0, "col": 0, name: value}
    assert_error(get_map(client, **params), 422, f"{name} {value} is out of range")


@pytest.mark.parametrize("name", ["layer", "head", "row", "col"])
@pytest.mark.parametrize("value", ["-1", "one", "1.5"])
def test_malformed_index_is_rejected(client, name, value):
    params = {"kind": "patch_attention", "layer": 0, "head": 0, "row": 0, "col": 0, name: value}
    assert_error(get_map(client, **params), 422, name)


@pytest.mark.parametrize("missing", ["layer", "row", "col"])
def test_missing_parameter_is_named(client, missing):
    params = {name: 0 for name in ("layer", "row", "col") if name != missing}
    assert_error(get_map(client, kind="similarity", **params), 422, missing)


def test_unknown_ids_and_kinds(client):
    assert_error(get_map(client, image_id="gone", kind="rollout"), 404, "Upload it again")
    assert_error(client.get("/api/images/gone"), 404, "Upload it again")
    assert_error(get_map(client, model="gpt", kind="rollout"), 404, "gpt")
    assert_error(get_map(client, kind="magic"), 422, "kind")
    assert_error(client.get("/api/map"), 422, "image_id")


@pytest.mark.parametrize("kind", ["legrad", "grad_rollout"])
def test_gradient_maps_need_a_classifier(client, fake, kind):
    assert_error(get_map(client, model="plain", kind=kind), 422, "Plain has no classifier")
    assert fake.runs == []


def test_gradients_target_the_top_class(client, fake):
    get_map(client, kind="legrad")
    get_map(client, kind="grad_rollout")
    assert fake.runs == [("classifier", None), ("classifier", 1)]


@pytest.mark.parametrize(
    "data",
    [
        encode(picture((90, 30))),
        encode(picture((1, 1))),
        encode(picture((1, 300))),
        encode(picture(mode="RGBA")),
        encode(picture(mode="L")),
        encode(picture(), "WEBP"),
    ],
    ids=["wide", "tiny", "thin", "rgba", "grey", "webp"],
)
def test_upload_accepts_unusual_images(client, data):
    body = upload(client, data).json()
    image = Image.open(io.BytesIO(client.get(body["url"]).content))
    assert image.width == image.height
    assert image.mode == "RGB"
    assert get_map(client, image_id=body["image_id"], kind="rollout").status_code == 200


def test_upload_applies_exif_rotation(client):
    image = Image.new("RGB", (60, 60), "white")
    image.paste("black", (0, 0, 60, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 90 degrees clockwise to view: the dark top becomes the right side.
    url = upload(client, encode(image, "JPEG", exif=exif)).json()["url"]
    shown = Image.open(io.BytesIO(client.get(url).content)).convert("L")
    assert shown.getpixel((50, 30)) < 50 < 200 < shown.getpixel((10, 30))


def test_large_image_is_scaled_down(client):
    url = upload(client, encode(picture((3000, 2000)))).json()["url"]
    assert Image.open(io.BytesIO(client.get(url).content)).size == (server.MAX_SIDE,) * 2


def test_corrupt_uploads_are_rejected(client):
    jpeg = encode(Image.effect_noise((200, 200), 80), "JPEG")
    assert_error(upload(client, b""), 415, "not a JPEG")
    assert_error(upload(client, b"not an image"), 415, "not a JPEG")
    assert_error(upload(client, encode(picture(), "TIFF")), 415, "not a JPEG")
    assert_error(upload(client, jpeg[: len(jpeg) // 2]), 400, "damaged")
    assert_error(client.post("/api/images"), 422, "file")


def test_upload_size_limits(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_PIXELS", 10_000)
    assert_error(upload(client, encode(picture((101, 100)))), 413, "megapixels")
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 2**20)
    assert_error(upload(client, bytes(2**20)), 413, "1 MB")


def test_body_limit_applies_without_a_content_length(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 2**20)
    sent = 0

    def chunks():
        nonlocal sent
        yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        for _ in range(40):
            sent += 1
            yield bytes(2**16)
        yield b"\r\n--x--\r\n"

    headers = {"Content-Type": "multipart/form-data; boundary=x"}
    assert_error(client.post("/api/images", content=chunks(), headers=headers), 413, "too large")


def test_oldest_upload_is_dropped(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOADS", 2)
    urls = [upload(client, encode(picture(colour=(i, 0, 0)))).json()["url"] for i in range(3)]
    assert [client.get(url).status_code for url in urls] == [404, 200, 200]


def test_trace_is_reused_across_views_layers_and_repeated_uploads(client, fake):
    data = encode(picture())
    for _ in range(2):
        image_id = upload(client, data).json()["image_id"]
        get_map(client, image_id=image_id, kind="attention", layer=0)
        get_map(client, image_id=image_id, kind="norms", layer=2)
    assert len(fake.runs) == 1


def test_simultaneous_requests_share_one_run(client, fake):
    fake.delay = 0.2
    codes = []

    def request(col):
        params = {"kind": "similarity", "layer": 0, "row": 0, "col": col}
        codes.append(get_map(client, **params).status_code)

    threads = [threading.Thread(target=request, args=(i % GRID,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert codes == [200] * 8
    assert len(fake.runs) == 1


def test_cached_maps_are_served_while_another_model_runs(client, fake):
    get_map(client, kind="norms", layer=0)
    fake.delay = 1
    fake.started.clear()
    slow = threading.Thread(
        target=get_map, args=(client,), kwargs={"model": "plain", "kind": "rollout"}
    )
    slow.start()
    assert fake.started.wait(5)
    start = time.perf_counter()
    assert get_map(client, kind="norms", layer=1).status_code == 200
    assert time.perf_counter() - start < 0.5
    slow.join()


def test_cache_evicts_the_least_recently_used_trace(client, fake, monkeypatch):
    size = server.trace_bytes(fake.trace(fake.load("classifier"), torch.zeros(1)))
    fake.runs.clear()
    monkeypatch.setattr(server, "CACHE_BYTES", 1.5 * size)  # Room for two fp16 traces, not three.
    a, b, c = (
        upload(client, encode(picture(colour=(i, 0, 0)))).json()["image_id"] for i in range(3)
    )
    for image_id in (a, b, a, c, a):
        get_map(client, image_id=image_id, kind="rollout")
    assert len(fake.runs) == 3
    get_map(client, image_id=b, kind="rollout")
    assert len(fake.runs) == 4


def test_abandoned_request_does_not_run_the_model(fake):
    tracer = server.Tracer()
    args = ("sample", picture((8, 8)), "plain", False)
    with pytest.raises(server.HTTPException) as error:
        tracer.get(*args, lambda: False)
    assert error.value.status_code == server.CLIENT_CLOSED_REQUEST
    assert fake.runs == []
    tracer.get(*args, lambda: True)
    assert len(fake.runs) == 1


def test_trace_larger_than_the_budget_is_still_kept(client, fake, monkeypatch):
    monkeypatch.setattr(server, "CACHE_BYTES", 1)
    for layer in range(LAYERS):
        get_map(client, kind="norms", layer=layer)
    assert len(fake.runs) == 1


def test_failed_run_does_not_block_the_next_request(client, fake, monkeypatch):
    def broken(key):
        raise OSError("no network")

    with monkeypatch.context() as patch:
        patch.setattr(server, "load", broken)
        assert_error(get_map(client, kind="rollout"), 503, "Classifier could not be loaded")
    assert get_map(client, kind="rollout").status_code == 200


def test_json_never_contains_nan(client, fake):
    def reject(constant):
        raise AssertionError(f"{constant} in response")

    fake.token_value = 0.0
    constant = get_map(client, kind="norms", layer=0)
    assert set(sum(json.loads(constant.text, parse_constant=reject)["values"], [])) == {0.0}

    fake.token_value = float("nan")
    assert_error(get_map(client, model="plain", kind="norms", layer=0), 500, "not finite")


def test_page_is_served(client):
    assert "<title>ViT explorer</title>" in client.get("/").text
    assert "javascript" in client.get("/app.js").headers["content-type"]
