import {
  AutoProcessor,
  CLIPVisionModelWithProjection,
  RawImage,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
import { LABELS, verdictFor, shortLabel } from "./verdict.js";
import { scoreLabels } from "./clip.js";

const MODEL = "Xenova/clip-vit-base-patch32";
// Photos are shrunk so their short side is at most this many pixels before
// processing. CLIP only looks at 224x224, and a full 12 MP phone photo costs
// tens of MB of memory to decode at full size.
const MAX_SHORT_SIDE = 448;

const SAMPLES = [
  { src: "samples/crimped-sandwich.jpg", name: "Suspicious crimped sandwich" },
  { src: "samples/pbj.jpg", name: "Peanut butter & jelly" },
  { src: "samples/hot-dog.jpg", name: "Hot dog" },
];

const $ = (id) => document.getElementById(id);
const status = $("status");
const statusText = $("status-text");
const bar = $("bar");

// ---- Model: start loading the moment the page opens ----
// Only CLIP's image half runs in the browser: the 4-bit build, 58 MB. The label
// text is precomputed at full precision in text-embeddings.json.
// History: the whole model at fp16 (304 MB) crashed iPhone Safari while loading.
// The whole model at 8-bit fit, but its 8-bit text half mistook a real
// Uncrustable for PB&J. Tested on the sample photos, a real Uncrustable and a
// homemade one, the 4-bit image half gets every verdict right.
const progress_callback = (p) => {
  if (p.status === "progress_total") {
    const pct = Math.round(p.progress);
    bar.style.width = `${pct}%`;
    statusText.textContent = `Calibrating crust sensors… ${pct}%`;
  }
};

let classifierPromise = Promise.all([
  fetch("text-embeddings.json").then((r) => {
    if (!r.ok) throw new Error(`text-embeddings.json: HTTP ${r.status}`);
    return r.json();
  }),
  AutoProcessor.from_pretrained(MODEL),
  CLIPVisionModelWithProjection.from_pretrained(MODEL, {
    dtype: "bnb4",
    progress_callback,
  }),
]).then(([text, processor, model]) => {
  const missing = Object.keys(LABELS).filter((l) => !text.labels.includes(l));
  if (missing.length) console.warn("Labels without embeddings:", missing);
  status.hidden = true;
  return async (src) => {
    const image = RawImage.fromCanvas(await shrink(src));
    const { pixel_values } = await processor(image);
    const { image_embeds } = await model({ pixel_values });
    return scoreLabels(image_embeds.data, text);
  };
});

classifierPromise.catch((err) => {
  console.error(err);
  statusText.textContent =
    "Crust sensors failed to load. Check your connection and reload.";
  bar.classList.add("error");
});

// Decode a photo and redraw it small, so a full-size phone photo never sits in memory.
async function shrink(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  const scale = Math.min(1, MAX_SHORT_SIDE / Math.min(img.naturalWidth, img.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  img.src = "";
  return canvas;
}

// ---- Sample gallery ----
const gallery = $("gallery");
for (const s of SAMPLES) {
  const btn = document.createElement("button");
  btn.className = "sample";
  btn.type = "button";
  btn.title = s.name;
  btn.innerHTML = `<img src="${s.src}" alt="${s.name}" loading="lazy">`;
  btn.addEventListener("click", () => judge(s.src));
  gallery.append(btn);
}

// ---- Getting a photo in: browse, drag and drop, or paste ----
const isImage = (f) => f && f.type.startsWith("image/");
const firstImage = (files) => [...(files ?? [])].find(isImage);
const submit = (file) => {
  if (!file) return false;
  judge(URL.createObjectURL(file));
  return true;
};

$("file").addEventListener("change", (e) => {
  submit(firstImage(e.target.files));
  e.target.value = "";
});

// Drop anywhere on the page; the drop zone lights up while a file is held over it.
const drop = $("drop");
let dragDepth = 0;
document.addEventListener("dragenter", (e) => {
  if (![...e.dataTransfer.types].includes("Files")) return;
  dragDepth++;
  drop.classList.add("over");
});
document.addEventListener("dragleave", () => {
  if (--dragDepth <= 0) { dragDepth = 0; drop.classList.remove("over"); }
});
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault(); // stop the browser from opening the file itself
  dragDepth = 0;
  drop.classList.remove("over");
  submit(firstImage(e.dataTransfer.files));
});

// Paste anywhere: a copied image (screenshot, "Copy Image") or a copied file (Finder, Explorer).
document.addEventListener("paste", (e) => {
  const cd = e.clipboardData;
  const file =
    firstImage(cd?.files) ??
    [...(cd?.items ?? [])].find((i) => i.kind === "file" && i.type.startsWith("image/"))?.getAsFile();
  if (submit(file)) e.preventDefault();
});

$("again").addEventListener("click", () => {
  $("result").hidden = true;
  $("pick").hidden = false;
});

// ---- Judging ----
let busy = false;
async function judge(src) {
  if (busy) return;
  busy = true;

  $("pick").hidden = true;
  $("result").hidden = false;
  $("photo").src = src;
  const banner = $("banner");
  banner.className = "banner pending";
  banner.textContent = "Authenticating…";
  $("line").textContent = "";
  $("scores").innerHTML = "";

  try {
    status.hidden = false;
    const classifier = await classifierPromise;
    status.hidden = false;
    statusText.textContent = "Inspecting crimp…";
    const results = await classifier(src);
    status.hidden = true;

    const v = verdictFor(results);
    banner.className = `banner ${v.isUncrustable ? "yes" : "no"}`;
    banner.innerHTML = `<span class="mark">${v.isUncrustable ? "✓" : "✗"}</span>${v.title}`;
    $("line").textContent = v.line;

    $("scores").innerHTML = results
      .slice(0, 5)
      .map(
        (r) =>
          `<li><span>${shortLabel(r.label)}</span><b>${(r.score * 100).toFixed(1)}%</b></li>`,
      )
      .join("");
  } catch (err) {
    console.error(err);
    banner.className = "banner no";
    banner.textContent = "Inconclusive";
    $("line").textContent = "The crust sensors jammed. Try another photo.";
  } finally {
    busy = false;
  }
}
