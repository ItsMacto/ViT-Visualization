"""HTTP server for the explorer page. Run with `python -m vitlens.server`."""

import hashlib
import io
import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import timm
import torch
import uvicorn
from anyio import from_thread
from fastapi import FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from vitlens import heatmaps
from vitlens.models import MODELS, ModelSpec, ViT, load, square_crop
from vitlens.trace import Trace, trace

logger = logging.getLogger(__name__)

WEB = Path(__file__).parent / "web"
SAMPLES = Path(__file__).parents[1] / "samples"

MAX_UPLOAD_BYTES = 20 * 2**20
MAX_PIXELS = 50_000_000
MAX_UPLOADS = 32
MAX_SIDE = 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
# One image takes roughly 1 GB across all eight models.
CACHE_BYTES = 3 * 2**30
CLIENT_CLOSED_REQUEST = 499

GRADIENT_KINDS = {"legrad", "grad_rollout"}
# kind: (function, required parameters, optional parameters)
KINDS = {
    "attention": (heatmaps.raw_attention, ("layer",), ("head",)),
    "rollout": (heatmaps.rollout, (), ()),
    "legrad": (heatmaps.legrad, (), ()),
    "grad_rollout": (heatmaps.grad_rollout, (), ()),
    "patch_attention": (heatmaps.patch_attention, ("layer", "row", "col"), ("head",)),
    "similarity": (heatmaps.patch_similarity, ("layer", "row", "col"), ()),
    "norms": (heatmaps.token_norms, ("layer",), ()),
    "pca": (heatmaps.pca_rgb, ("layer",), ()),
}


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    family: str
    grid: int
    layers: int
    heads: int
    registers: int
    has_cls: bool
    has_classifier: bool


@cache
def describe(spec: ModelSpec) -> ModelInfo:
    """Read a model's shape from timm without downloading or allocating its weights."""
    with torch.device("meta"):
        model = timm.create_model(spec.timm_id, pretrained=False, img_size=spec.image_size)
    has_cls = model.cls_token is not None
    return ModelInfo(
        key=spec.key,
        name=spec.name,
        family=spec.family,
        grid=model.patch_embed.grid_size[0],
        layers=len(model.blocks),
        heads=model.blocks[0].attn.num_heads,
        registers=model.num_prefix_tokens - has_cls,
        has_cls=has_cls,
        has_classifier=model.num_classes > 0,
    )


class ImageStore:
    """Square-cropped images by id. Samples stay; only the newest uploads are kept."""

    def __init__(self):
        self.samples = {
            path.stem: read_image(path.read_bytes()) for path in sorted(SAMPLES.glob("*.jpg"))
        }
        self._uploads: OrderedDict[str, Image.Image] = OrderedDict()
        self._lock = Lock()

    def add(self, data: bytes) -> str:
        # Naming uploads by content lets a repeated upload reuse its traces.
        image_id = hashlib.sha256(data).hexdigest()[:16]
        image = read_image(data)
        with self._lock:
            self._uploads[image_id] = image
            self._uploads.move_to_end(image_id)
            if len(self._uploads) > MAX_UPLOADS:
                self._uploads.popitem(last=False)
        return image_id

    def get(self, image_id: str) -> Image.Image:
        with self._lock:
            image = self.samples.get(image_id) or self._uploads.get(image_id)
        if image is None:
            raise HTTPException(404, "This image is no longer on the server. Upload it again.")
        return image


class Tracer:
    """Runs models on images one at a time, keeping recent traces within a memory budget."""

    def __init__(self):
        self._vits: dict[str, ViT] = {}
        self._traces: OrderedDict[tuple[str, str, bool], Trace] = OrderedDict()
        self._cache_lock = Lock()
        self._run_lock = Lock()

    def get(
        self,
        image_id: str,
        image: Image.Image,
        key: str,
        with_grad: bool,
        is_wanted: Callable[[], bool],
    ) -> tuple[ViT, Trace]:
        """Return a trace, with gradients of the top predicted class if `with_grad`.

        `is_wanted` is asked once the model is free, so abandoned requests do not run it.
        """
        name = (image_id, key, with_grad)
        result = self._cached(name)
        if result is None:
            with self._run_lock:
                # Another request may have finished this trace while we waited.
                result = self._cached(name)
                if result is None:
                    if not is_wanted():
                        raise HTTPException(CLIENT_CLOSED_REQUEST, "The request was cancelled.")
                    result = self._run(name, image)
        return self._vits[key], result

    def _cached(self, name: tuple[str, str, bool]) -> Trace | None:
        with self._cache_lock:
            if name in self._traces:
                self._traces.move_to_end(name)
            return self._traces.get(name)

    def _run(self, name: tuple[str, str, bool], image: Image.Image) -> Trace:
        image_id, key, with_grad = name
        vit = self._load(key)
        target = None
        if with_grad:
            plain = (image_id, key, False)
            logits = (self._cached(plain) or self._run(plain, image)).logits
            target = int(logits.argmax())
        result = trace(vit, vit.preprocess(image), grad_target=target)
        # Attention fits in fp16. Gradients would underflow and token norms could overflow.
        result = replace(result, attention=result.attention.half())
        self._store(name, result)
        return result

    def _load(self, key: str) -> ViT:
        if key not in self._vits:
            try:
                self._vits[key] = load(key)
            except OSError as error:
                logger.exception("loading %s failed", key)
                raise HTTPException(
                    503,
                    f"The weights for {MODELS[key].name} could not be loaded. "
                    "Check the network connection and disk space.",
                ) from error
        return self._vits[key]

    def _store(self, name: tuple[str, str, bool], result: Trace) -> None:
        with self._cache_lock:
            self._traces[name] = result
            # The newest trace stays even if it is over budget alone, or hovering would rerun it.
            while len(self._traces) > 1 and self._size() > CACHE_BYTES:
                self._traces.popitem(last=False)

    def _size(self) -> int:
        return sum(trace_bytes(result) for result in self._traces.values())


def trace_bytes(result: Trace) -> int:
    tensors = (getattr(result, field.name) for field in fields(result))
    return sum(tensor.nbytes for tensor in tensors if tensor is not None)


def read_image(data: bytes) -> Image.Image:
    """Decode an untrusted image and return its centre square, at most MAX_SIDE wide."""
    try:
        image = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise Image.DecompressionBombError
        image = square_crop(image)
    except Image.DecompressionBombError as error:
        limit = MAX_PIXELS // 1_000_000
        raise HTTPException(
            413, f"The image is too large. The limit is {limit} megapixels."
        ) from error
    except Image.UnidentifiedImageError as error:
        raise HTTPException(415, "This file is not a JPEG, PNG or WebP image.") from error
    except Exception as error:  # Pillow's decoders raise many types on corrupt data.
        logger.info("rejected a corrupt upload", exc_info=True)
        raise HTTPException(400, "The image is damaged and could not be read.") from error
    if image.width > MAX_SIDE:
        image = image.resize((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


class BodyLimit:
    """Stops reading a request once its body passes MAX_UPLOAD_BYTES."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_UPLOAD_BYTES:
                limit = MAX_UPLOAD_BYTES // 2**20
                raise HTTPException(413, f"The file is too large. The limit is {limit} MB.")
            return message

        await self.app(scope, limited_receive, send)


def map_arguments(kind: str, given: dict[str, int | None]) -> dict[str, int]:
    """Pick the parameters `kind` uses. Their range is checked by the heatmap functions."""
    _, required, optional = KINDS[kind]
    for name in required:
        if given[name] is None:
            raise HTTPException(422, f"A {kind} map needs a {name}.")
    return {name: given[name] for name in required + optional if given[name] is not None}


def image_url(image_id: str) -> str:
    return f"/api/images/{image_id}"


def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    first = error.errors()[0]
    message = f"{first['loc'][-1]}: {first['msg'][0].lower()}{first['msg'][1:]}."
    return JSONResponse({"detail": f"Invalid request, {message}"}, status_code=422)


Index = Annotated[int | None, Query(ge=0)]


def create_app() -> FastAPI:
    app = FastAPI(title="ViT explorer")
    app.add_middleware(BodyLimit)
    app.add_exception_handler(RequestValidationError, validation_error)
    images = ImageStore()
    tracer = Tracer()

    @app.get("/api/models")
    def list_models():
        return [asdict(describe(spec)) for spec in MODELS.values()]

    @app.get("/api/samples")
    def list_samples():
        return [{"id": image_id, "url": image_url(image_id)} for image_id in images.samples]

    @app.post("/api/images")
    def upload_image(file: UploadFile):
        image_id = images.add(file.file.read())
        return {"image_id": image_id, "url": image_url(image_id)}

    @app.get("/api/images/{image_id}")
    def get_image(image_id: str):
        buffer = io.BytesIO()
        images.get(image_id).save(buffer, "JPEG", quality=92)
        return Response(buffer.getvalue(), media_type="image/jpeg")

    @app.get("/api/map")
    def get_map(
        request: Request,
        image_id: str,
        model: str,
        kind: Literal[tuple(KINDS)],
        layer: Index = None,
        head: Index = None,
        row: Index = None,
        col: Index = None,
    ):
        image = images.get(image_id)
        if model not in MODELS:
            raise HTTPException(404, f"There is no model called {model}.")
        info = describe(MODELS[model])
        if kind in GRADIENT_KINDS and not info.has_classifier:
            raise HTTPException(
                422, f"{info.name} has no classifier, so it has no class gradients."
            )
        arguments = map_arguments(kind, {"layer": layer, "head": head, "row": row, "col": col})

        def is_wanted() -> bool:
            return not from_thread.run(request.is_disconnected)

        vit, result = tracer.get(image_id, image, model, kind in GRADIENT_KINDS, is_wanted)
        try:
            values = KINDS[kind][0](result, vit, **arguments)
        except (IndexError, ValueError) as error:
            raise HTTPException(422, f"Invalid request, {error}.") from error
        if not values.isfinite().all():
            raise HTTPException(500, f"{info.name} produced values that are not finite.")
        return JSONResponse(
            {"grid": info.grid, "rgb" if kind == "pca" else "values": values.tolist()}
        )

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
