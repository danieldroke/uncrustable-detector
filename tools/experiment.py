"""Experiment: can phones run only CLIP's image half, with the label text precomputed?

1. Precompute normalized text embeddings for the app's labels (full-precision CLIP).
2. Score each test image with full-precision PyTorch CLIP (reference).
3. Score each test image with every ONNX vision-model variant the browser could load.
4. Write results/report.txt and results/text_embeddings.json.
"""
import json, os, urllib.request
import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

LABELS = [
    "a photo of a Smucker's Uncrustable",
    "a photo of a homemade crimped crustless sandwich",
    "a photo of a regular peanut butter and jelly sandwich",
    "a photo of a hot dog",
    "a photo of an empanada",
    "a photo of ravioli",
    "a photo of a hand pie",
    "a photo of a person",
    "a photo of an animal",
    "a photo of an object",
]
SHORT = ["U", "H", "P", "hotdog", "empanada", "ravioli", "handpie", "person", "animal", "object"]
REAL_URL = ("https://upload.wikimedia.org/wikipedia/commons/d/d3/"
            "Smucker%27s_Uncrustable_Cut_-_Day_26_of_100_Project_%288126561088%29.jpg")
ONNX_REPO = "Xenova/clip-vit-base-patch32"

os.makedirs("results", exist_ok=True)
out = []
log = lambda s="": (print(s), out.append(s))

# ---- images ----
imgs = {}
d = "tools/test-images"
for f in sorted(os.listdir(d)):
    imgs[f.rsplit(".", 1)[0]] = Image.open(os.path.join(d, f)).convert("RGB")
try:
    req = urllib.request.Request(REAL_URL, headers={"User-Agent": "uncrustable-detector-experiment/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open("/tmp/real.jpg", "wb") as fh:
        fh.write(r.read())
    imgs["REAL-uncrustable"] = Image.open("/tmp/real.jpg").convert("RGB")
except Exception as e:
    log(f"could not download real Uncrustable photo: {e}")

# ---- reference: full-precision PyTorch ----
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    t = proc(text=LABELS, return_tensors="pt", padding=True)
    text = model.get_text_features(**t)
    text = (text / text.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
    scale = float(model.logit_scale.exp())

json.dump({"model": "openai/clip-vit-base-patch32", "logit_scale": round(scale, 4), "labels": LABELS,
           "embeddings": [[round(float(x), 6) for x in row] for row in text]},
          open("results/text_embeddings.json", "w"))

def scores(img_emb):
    img_emb = img_emb / np.linalg.norm(img_emb)
    logits = scale * (text @ img_emb)
    e = np.exp(logits - logits.max())
    return e / e.sum()

def fmt(name, p):
    top = int(np.argmax(p))
    return (f"{name:22} top={SHORT[top]:8} {p[top]*100:5.1f}%  "
            f"U {p[0]*100:5.1f}  H {p[1]*100:5.1f}  P {p[2]*100:5.1f}")

log(f"logit_scale {scale:.4f}")
log("\n== reference: PyTorch fp32, full model ==")
pix = {}
for name, im in imgs.items():
    pv = proc(images=im, return_tensors="pt")["pixel_values"]
    pix[name] = pv.numpy().astype(np.float32)
    with torch.no_grad():
        emb = model.get_image_features(pixel_values=pv)[0].numpy()
    log(fmt(name, scores(emb)))

# ---- browser candidates: ONNX vision models ----
info = HfApi().model_info(ONNX_REPO, files_metadata=True)
sizes = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".onnx")}
log("\n== ONNX files available (MB) ==")
for f, s in sorted(sizes.items()):
    log(f"{f:40} {s/1e6:7.1f}")

for f in sorted(x for x in sizes if x.startswith("onnx/vision_model")):
    log(f"\n== {f} ({sizes[f]/1e6:.0f} MB) ==")
    try:
        sess = ort.InferenceSession(hf_hub_download(ONNX_REPO, f), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        names = [o.name for o in sess.get_outputs()]
        oi = names.index("image_embeds") if "image_embeds" in names else 0
        for name, x in pix.items():
            x_in = x.astype(np.float16) if "float16" in inp.type else x
            emb = sess.run(None, {inp.name: x_in})[oi][0].astype(np.float32)
            log(fmt(name, scores(emb)))
    except Exception as e:
        log(f"failed: {type(e).__name__}: {e}")

open("results/report.txt", "w").write("\n".join(out) + "\n")

# ---- export for an end-to-end browser test of the uint8 vision model ----
import shutil
os.makedirs("results/model/onnx", exist_ok=True)
for f in ["config.json", "preprocessor_config.json", "onnx/vision_model_uint8.onnx"]:
    shutil.copy(hf_hub_download(ONNX_REPO, f), f"results/model/{f}")
sess = ort.InferenceSession("results/model/onnx/vision_model_uint8.onnx", providers=["CPUExecutionProvider"])
names = [o.name for o in sess.get_outputs()]
oi = names.index("image_embeds") if "image_embeds" in names else 0
expected = {}
for name, x in pix.items():
    emb = sess.run(None, {sess.get_inputs()[0].name: x})[oi][0].astype(np.float32)
    p = scores(emb)
    expected[name] = {"embedding": [float(v) for v in emb],
                      "scores": {LABELS[i]: float(p[i]) for i in range(len(LABELS))}}
json.dump(expected, open("results/expected_uint8.json", "w"))
print("exported model + expected scores")
