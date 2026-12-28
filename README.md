# vitlens

A small tool for seeing what different vision transformers look at in the same image.

![Last-layer attention for eight models on five images](assets/contact_sheet.png)

Each square shows how much attention the model's CLS token pays to each part of the image in the last
layer. SigLIP 2 has no CLS token, so its column is the average over all patches. Colours are scaled
separately for each square.

## Running it

You need [uv](https://docs.astral.sh/uv/). The model weights, about 4 GB, download the first time.

To compare the models in your browser, run this and open http://127.0.0.1:8000:

```bash
uv run python -m vitlens.server
```

This redraws the picture above:

```bash
uv run python scripts/contact_sheet.py
```

To look at one image yourself:

```python
from PIL import Image

from vitlens.heatmaps import raw_attention
from vitlens.models import load
from vitlens.trace import trace

vit = load("dinov3")
pixels = vit.preprocess(Image.open("samples/corgi.jpg"))
heatmap = raw_attention(trace(vit, pixels), vit)
```

`uv run pytest` runs the quick tests. `uv run pytest -m slow` checks the real models.

## Licence

The code is [MIT](LICENSE). The sample images are CC0:
[balloon](https://commons.wikimedia.org/wiki/File:Red_and_orange_hot_air_balloon_(Unsplash).jpg) by
Aaron Burden,
[bicycle](https://commons.wikimedia.org/wiki/File:Old_Bicycle_meets_Designer_(Unsplash).jpg) by Sagar
Rana, and
[corgi](https://www.rawpixel.com/image/5923634/photo-image-background-public-domain-dog),
[geese](https://www.rawpixel.com/image/5938818/geese-and-duck-lake) and
[sailboat](https://www.rawpixel.com/image/5905788/photo-image-background-public-domain-ocean) from
rawpixel, listed as CC0 by Openverse.
