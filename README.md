# vitlens

See what different vision transformers look at, side by side.

![Last-layer attention for eight models on five images](assets/contact_sheet.png)

Last-layer attention from the CLS token to each patch, averaged over heads. SigLIP 2 has no CLS
token, so its column averages over all patches. Each map is scaled to its own range.

## Use

Needs [uv](https://docs.astral.sh/uv/). Weights are downloaded from Hugging Face on first use, about
4 GB for all eight models.

```bash
uv run python scripts/contact_sheet.py  # redraw the figure above
uv run pytest                           # fast tests, no downloads
uv run pytest -m slow                   # check all eight pretrained models
```

```python
from PIL import Image

from vitlens.heatmaps import legrad, raw_attention
from vitlens.models import load
from vitlens.trace import trace

vit = load("deit3")
pixels = vit.preprocess(Image.open("samples/corgi.jpg"))
result = trace(vit, pixels, grad_target=263)  # ImageNet class: Pembroke corgi
raw_attention(result, vit)  # [14, 14]
legrad(result, vit)  # [14, 14]
```

## Licence

The code is [MIT](LICENSE). The sample images are CC0, as listed in
[samples/README.md](samples/README.md).
