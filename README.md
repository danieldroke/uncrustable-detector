# Uncrustable Detector 🥪

**Uncrustable / Not Uncrustable.**

Uncrustables are in short supply. Counterfeits are everywhere. Uncrustable Detector is an AI that tells you whether the sandwich in front of you is the real thing, in the proud tradition of *Silicon Valley*'s Not Hotdog.

Upload a photo (or try one of the sample specimens) and get a verdict.

## How it works

- [CLIP](https://github.com/openai/CLIP) (OpenAI's image–text model) scores your photo against a list of descriptions: "a Smucker's Uncrustable", "a homemade crimped crustless sandwich", "a regular peanut butter and jelly sandwich", "a hot dog", "ravioli", and a few more.
- If the Uncrustable description wins, it's an **Uncrustable**. Anything else is **Not Uncrustable**, with a note on what it thinks you're trying to pass off.
- Runs entirely in your browser with [Transformers.js](https://github.com/huggingface/transformers.js). No server, no uploads. Your sandwich never leaves your device.
- The first visit downloads the model (about 150 MB), after which the browser caches it.

**Accuracy not guaranteed. Neither is supply.** Our AI has never eaten an Uncrustable and is going entirely off vibes.

Honest disclaimer: CLIP is excellent at "is this a hot dog" and mediocre at "is this a real Uncrustable or a really good homemade one." So is everyone.

## Run it locally

It's a static site with no build step:

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Tweak it

- **Labels and roasts:** `verdict.js` (`LABELS` and `AUTHENTIC_LINES`)
- **Sample specimens:** drop a JPEG into `samples/` and add it to `SAMPLES` in `app.js`

## Deploy

Push to GitHub, then **Settings → Pages → Deploy from a branch → `main` / root**.

---

A parody. Not affiliated with or endorsed by The J.M. Smucker Company. "Uncrustables" and "Smucker's" are their trademarks. Results are for entertainment, not food safety.
