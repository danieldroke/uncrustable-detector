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
let classifierPromise = pipeline("zero-shot-image-classification", MODEL, {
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

// ---- Upload ----
$("file").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) judge(URL.createObjectURL(file));
  e.target.value = "";
});

// ---- Paste (Ctrl/Cmd+V anywhere on the page) ----
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items ?? [])].find((i) =>
    i.type.startsWith("image/"),
  );
  const file = item?.getAsFile();
  if (!file) return;
  e.preventDefault();
  judge(URL.createObjectURL(file));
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
