import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
import { LABELS, verdictFor, shortLabel } from "./verdict.js";

const MODEL = "Xenova/clip-vit-base-patch32";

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
// Half precision, not the default 8-bit build: 8-bit scored a real Uncrustable
// at 4.7% (called it PB&J); fp16 scores it at 39.9%, matching full precision.
let classifierPromise = pipeline("zero-shot-image-classification", MODEL, {
  dtype: "fp16",
  progress_callback: (p) => {
    if (p.status === "progress_total") {
      const pct = Math.round(p.progress);
      bar.style.width = `${pct}%`;
      statusText.textContent = `Calibrating crust sensors… ${pct}%`;
    }
  },
}).then((c) => {
  status.hidden = true;
  return c;
});

classifierPromise.catch((err) => {
  console.error(err);
  statusText.textContent =
    "Crust sensors failed to load. Check your connection and reload.";
  bar.classList.add("error");
});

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
    const results = await classifier(src, Object.keys(LABELS), {
      hypothesis_template: "{}",
    });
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
