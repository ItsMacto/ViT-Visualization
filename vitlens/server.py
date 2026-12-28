"""HTTP server for the explorer page. Run with `python -m vitlens.server`."""

import hashlib
import io
from collections import OrderedDict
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
from vitlens.models import MODELS, ModelSpec, square_crop
from vitlens.trace_cache import TraceCache

WEB = Path(__file__).parent / "web"
SAMPLES = Path(__file__).parents[1] / "samples"

MAX_UPLOAD_MB = 20
MAX_MEGAPIXELS = 50
MAX_UPLOADS = 32
MAX_SIDE = 1024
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

Index = Annotated[int | None, Query(ge=0)]


@cache
def describe(spec: ModelSpec) -> dict:
    """Read a model's shape from timm without downloading or allocating its weights."""
    with torch.device("meta"):
        model = timm.create_model(spec.timm_id, pretrained=False, img_size=spec.image_size)
    has_cls = model.cls_token is not None
    return {
        "key": spec.key,
        "name": spec.name,
        "grid": model.patch_embed.grid_size[0],
        "layers": len(model.blocks),
        "heads": model.blocks[0].attn.num_heads,
        "registers": model.num_prefix_tokens - has_cls,
        "has_cls": has_cls,
        "has_classifier": model.num_classes > 0,
    }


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
        image = self.samples.get(image_id) or self._uploads.get(image_id)
        if image is None:
            raise HTTPException(404, "This image is no longer on the server. Upload it again.")
        return image


def read_image(data: bytes) -> Image.Image:
    """Decode an untrusted image and return its centre square, at most MAX_SIDE wide."""
    try:
        image = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
        if image.width * image.height > MAX_MEGAPIXELS * 1_000_000:
            raise Image.DecompressionBombError
        image = square_crop(image)
    except Image.DecompressionBombError as error:
        message = f"The image is too large. The limit is {MAX_MEGAPIXELS} megapixels."
        raise HTTPException(413, message) from error
    except Image.UnidentifiedImageError as error:
        raise HTTPException(415, "This file is not a JPEG, PNG or WebP image.") from error
    except Exception as error:  # Pillow's decoders raise many types on corrupt data.
        raise HTTPException(400, "The image is damaged and could not be read.") from error
    if image.width > MAX_SIDE:
        image = image.resize((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


class BodyLimit:
    """Stops reading a request once its body passes MAX_UPLOAD_MB."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_UPLOAD_MB * 2**20:
                raise HTTPException(413, f"The file is too large. The limit is {MAX_UPLOAD_MB} MB.")
            return message

        await self.app(scope, limited_receive, send)


def map_arguments(kind: str, given: dict[str, int | None]) -> dict[str, int]:
    """Pick the parameters `kind` uses. The heatmap functions check their range."""
    _, required, optional = KINDS[kind]
    for name in required:
        if given[name] is None:
            raise HTTPException(422, f"A {kind} map needs a {name}.")
    return {name: given[name] for name in required + optional if given[name] is not None}


def image_url(image_id: str) -> str:
    return f"/api/images/{image_id}"


def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    first = error.errors()[0]
    return JSONResponse({"detail": f"Invalid {first['loc'][-1]}: {first['msg']}."}, status_code=422)


def create_app() -> FastAPI:
    app = FastAPI(title="ViT explorer")
    app.add_middleware(BodyLimit)
    app.add_exception_handler(RequestValidationError, validation_error)
    images = ImageStore()
    traces = TraceCache()

    @app.get("/api/models")
    def list_models():
        return [describe(spec) for spec in MODELS.values()]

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
        with_grad = kind in GRADIENT_KINDS
        if with_grad and not info["has_classifier"]:
            raise HTTPException(
                422, f"{info['name']} has no classifier, so it has no class gradients."
            )
        arguments = map_arguments(kind, {"layer": layer, "head": head, "row": row, "col": col})

        def is_wanted() -> bool:
            return not from_thread.run(request.is_disconnected)

        try:
            found = traces.get((image_id, model, with_grad), image, is_wanted)
        except OSError as error:
            message = f"The weights for {info['name']} could not be loaded: {error}"
            raise HTTPException(503, message) from error
        if found is None:
            return Response(status_code=CLIENT_CLOSED_REQUEST)
        vit, result = found
        try:
            values = KINDS[kind][0](result, vit, **arguments).tolist()
        except (IndexError, ValueError) as error:
            raise HTTPException(422, f"Invalid request: {error}.") from error
        # JSONResponse refuses NaN, which FastAPI would otherwise send as null.
        return JSONResponse({"grid": info["grid"], "rgb" if kind == "pca" else "values": values})

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
