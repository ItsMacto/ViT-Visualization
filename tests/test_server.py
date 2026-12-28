import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vitlens import server, trace_cache
from vitlens.models import MODELS
from vitlens.trace import Trace

GRID, LAYERS, HEADS, DIM = 4, 3, 2, 8
TIMEOUT = 10


class FakeViT:
    def __init__(self, info):
        self.grid = info["grid"]
        self.has_cls = info["has_cls"]
        self.has_classifier = info["has_classifier"]
        self.num_prefix = info["has_cls"] + info["registers"]
        self.spec = SimpleNamespace(key=info["key"], name=info["name"])

    def preprocess(self, image):
        return torch.tensor(list(image.resize((8, 8)).tobytes()), dtype=torch.float32)


class FakeModels:
    """Replaces model loading and tracing, recording every run."""

    def __init__(self):
        shape = {"grid": GRID, "layers": LAYERS, "heads": HEADS}
        self.info = {
            "classifier": {
                "key": "classifier", "name": "Classifier", **shape,
                "registers": 4, "has_cls": True, "has_classifier": True,
            },
            "plain": {
                "key": "plain", "name": "Plain", **shape,
                "registers": 0, "has_cls": False, "has_classifier": False,
            },
        }  # fmt: skip
        self.runs = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.token_value = None

    def load(self, key):
        return FakeViT(self.info[key])

    def trace(self, vit, pixels, grad_target=None):
        self.runs.append((vit.spec.key, grad_target))
        self.started.set()
        assert self.release.wait(TIMEOUT)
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
    specs = {key: SimpleNamespace(key=key) for key in fake.info}
    monkeypatch.setattr(server, "MODELS", specs)
    monkeypatch.setattr(server, "SAMPLES", tmp_path)
    monkeypatch.setattr(server, "describe", lambda spec: fake.info[spec.key])
    monkeypatch.setattr(trace_cache, "load", fake.load)
    monkeypatch.setattr(trace_cache, "trace", fake.trace)
    return fake


@pytest.fixture
def client(fake):
    return TestClient(server.create_app(), raise_server_exceptions=False)


def picture(size=(40, 30), mode="RGB", colour="olive"):
    return Image.new(mode, size, colour)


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
    for word in words:
        assert word in detail


def test_describe_reads_every_architecture_without_weights():
    info = [server.describe(spec) for spec in MODELS.values()]
    shapes = {i["key"]: (i["grid"], i["layers"], i["heads"], i["registers"]) for i in info}
    assert shapes["siglip2"] == (14, 12, 12, 0)
    assert shapes["dinov2_reg"] == (24, 24, 16, 4)
    assert shapes["dinov3"] == (24, 12, 12, 4)
    assert [i["key"] for i in info if not i["has_cls"]] == ["siglip2"]
    assert [i["key"] for i in info if i["has_classifier"]] == ["vit", "deit3", "clip"]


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
    monkeypatch.setattr(server, "MAX_MEGAPIXELS", 0.01)
    assert_error(upload(client, encode(picture((101, 100)))), 413, "megapixels")
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 1)
    assert_error(upload(client, bytes(2**20)), 413, "1 MB")


def test_body_limit_applies_without_a_content_length(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 1)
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


def test_trace_is_reused_across_views_layers_and_repeated_uploads(client, fake):
    data = encode(picture())
    for _ in range(2):
        image_id = upload(client, data).json()["image_id"]
        get_map(client, image_id=image_id, kind="attention", layer=0)
        get_map(client, image_id=image_id, kind="norms", layer=2)
    assert len(fake.runs) == 1


def test_simultaneous_requests_share_one_run(client, fake):
    fake.release.clear()
    with ThreadPoolExecutor() as pool:
        requests = [
            pool.submit(get_map, client, kind="similarity", layer=0, row=0, col=col)
            for col in range(GRID)
        ]
        assert fake.started.wait(TIMEOUT)
        fake.release.set()
        assert [request.result(TIMEOUT).status_code for request in requests] == [200] * GRID
    assert len(fake.runs) == 1


def test_cached_maps_are_served_while_another_model_runs(client, fake):
    get_map(client, kind="norms", layer=0)
    fake.started.clear()
    fake.release.clear()
    with ThreadPoolExecutor() as pool:
        slow = pool.submit(get_map, client, model="plain", kind="rollout")
        assert fake.started.wait(TIMEOUT)
        cached = pool.submit(get_map, client, kind="norms", layer=1)
        try:
            assert cached.result(TIMEOUT).status_code == 200
            assert not slow.done()
        finally:
            fake.release.set()


def test_abandoned_request_does_not_run_the_model(fake):
    cache = trace_cache.TraceCache()
    request = (("sample", "plain", False), picture((8, 8)))
    assert cache.get(*request, lambda: False) is None
    assert fake.runs == []
    assert cache.get(*request, lambda: True) is not None


def test_cache_evicts_the_least_recently_used_trace(client, fake, monkeypatch):
    size = trace_cache.trace_bytes(fake.trace(fake.load("classifier"), torch.zeros(1)))
    fake.runs.clear()
    monkeypatch.setattr(
        trace_cache, "MAX_BYTES", 1.5 * size
    )  # Room for two fp16 traces, not three.
    a, b, c = (
        upload(client, encode(picture(colour=(i, 0, 0)))).json()["image_id"] for i in range(3)
    )
    for image_id in (a, b, a, c, a):
        get_map(client, image_id=image_id, kind="rollout")
    assert len(fake.runs) == 3
    get_map(client, image_id=b, kind="rollout")
    assert len(fake.runs) == 4


def test_failed_run_does_not_block_the_next_request(client, fake, monkeypatch):
    def broken(key):
        raise OSError("no network")

    with monkeypatch.context() as patch:
        patch.setattr(trace_cache, "load", broken)
        assert_error(get_map(client, kind="rollout"), 503, "Classifier could not be loaded")
    assert get_map(client, kind="rollout").status_code == 200


def test_json_never_contains_nan(client, fake):
    def reject(constant):
        raise AssertionError(f"{constant} in response")

    fake.token_value = 0.0
    constant = get_map(client, kind="norms", layer=0)
    assert set(sum(json.loads(constant.text, parse_constant=reject)["values"], [])) == {0.0}

    fake.token_value = float("nan")
    assert get_map(client, model="plain", kind="norms", layer=0).status_code == 500


def test_page_is_served(client):
    assert "<title>ViT explorer</title>" in client.get("/").text
    assert "javascript" in client.get("/app.js").headers["content-type"]
