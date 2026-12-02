"""Regenerate text-embeddings.json from the reference descriptions in verdict.js.

The browser runs only CLIP's image half. The text half runs here, once, at full
precision, and its output ships with the site.

    pip install torch transformers
    python tools/make_text_embeddings.py
"""
import json
import pathlib
import re

import torch
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"  # same weights as Xenova/clip-vit-base-patch32
ROOT = pathlib.Path(__file__).resolve().parent.parent

# The keys of LABELS in verdict.js, in order.
block = re.search(r"export const LABELS = \{(.*?)\n\};", (ROOT / "verdict.js").read_text(), re.S).group(1)
labels = re.findall(r'^\s*(?:"([^"]+)"|\[UNCRUSTABLE\])\s*:', block, re.M)
uncrustable = re.search(r'export const UNCRUSTABLE = "([^"]+)"', (ROOT / "verdict.js").read_text()).group(1)
labels = [label or uncrustable for label in labels]

model = CLIPModel.from_pretrained(MODEL).eval()
processor = CLIPProcessor.from_pretrained(MODEL)
with torch.no_grad():
    features = model.get_text_features(**processor(text=labels, return_tensors="pt", padding=True))
    features = features / features.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())

out = {
    "model": MODEL,
    "logit_scale": round(scale, 4),
    "labels": labels,
    "embeddings": [[round(float(x), 6) for x in row] for row in features],
}
(ROOT / "text-embeddings.json").write_text(json.dumps(out))
print(f"Wrote {len(labels)} reference descriptions to text-embeddings.json")
