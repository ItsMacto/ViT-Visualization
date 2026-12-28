"""Traces shared between requests, so that hovering over an image does not rerun a model."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import fields, replace
from threading import Lock

from PIL import Image

from vitlens.models import ViT, load
from vitlens.trace import Trace, trace

# One image takes roughly 1 GB across all eight models.
MAX_BYTES = 3 * 2**30

# (image id, model key, whether gradients are included)
Name = tuple[str, str, bool]


class TraceCache:
    """Runs one model at a time and keeps the most recently used traces."""

    def __init__(self):
        self._vits: dict[str, ViT] = {}
        self._traces: OrderedDict[Name, Trace] = OrderedDict()
        self._traces_lock = Lock()
        self._run_lock = Lock()

    def get(
        self, name: Name, image: Image.Image, is_wanted: Callable[[], bool]
    ) -> tuple[ViT, Trace] | None:
        """Return the model and its trace, or None if the caller gave up while waiting.

        Gradients are those of the top predicted class.
        """
        result = self._find(name)
        if result is None:
            with self._run_lock:
                # Another request may have finished this trace while we waited.
                result = self._find(name)
                if result is None:
                    if not is_wanted():
                        return None
                    result = self._run(name, image)
        return self._vits[name[1]], result

    def _find(self, name: Name) -> Trace | None:
        with self._traces_lock:
            if name in self._traces:
                self._traces.move_to_end(name)
            return self._traces.get(name)

    def _run(self, name: Name, image: Image.Image) -> Trace:
        image_id, key, with_grad = name
        if key not in self._vits:
            self._vits[key] = load(key)
        vit = self._vits[key]
        target = None
        if with_grad:
            plain = (image_id, key, False)
            result = self._find(plain) or self._run(plain, image)
            target = int(result.logits.argmax())
        result = trace(vit, vit.preprocess(image), grad_target=target)
        # Attention fits in fp16. Gradients would underflow and token norms could overflow.
        result = replace(result, attention=result.attention.half())
        with self._traces_lock:
            self._traces[name] = result
            while sum(map(trace_bytes, self._traces.values())) > MAX_BYTES:
                self._traces.popitem(last=False)
        return result


def trace_bytes(result: Trace) -> int:
    tensors = (getattr(result, field.name) for field in fields(result))
    return sum(tensor.nbytes for tensor in tensors if tensor is not None)
