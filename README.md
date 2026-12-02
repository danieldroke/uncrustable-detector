# Uncrustable Detector

**Uncrustable / Not Uncrustable.**

In a world of Uncrustable scarcity, we can no longer afford to take sandwiches at crust value. Supply is constrained. Demand is not. Into that gap have stepped counterfeiters, opportunists, and people who own a sandwich sealer. Uncrustable Detector is a computer vision system that determines whether the sandwich in front of you is an Uncrustable, or Not Uncrustable.

## Why this matters

Every day, people are handed round, crimped, crustless objects and asked to trust them. Some of these are Uncrustables. Many are not. Without proper tooling, the difference is often discovered only at the first bite, by which point it is too late.

Scarcity also tests the genuine article. When demand outpaces production, standards anywhere can slip: a little less filling, a slightly softer crimp. Uncrustable Detector holds every sandwich to the same standard, regardless of who made it.

## How it works

1. You submit a photo of a sandwich, or select one of the reference specimens.
2. [CLIP](https://github.com/openai/CLIP), a model trained on 400 million image–text pairs, compares the photo against ten reference descriptions, including an Uncrustable, a homemade crimped sandwich, a standard peanut butter and jelly sandwich, a hot dog, ravioli and an empanada.
3. If the Uncrustable description ranks first, the sandwich is classified **Uncrustable**. All other outcomes are classified **Not Uncrustable**.

There is no third category. We considered one and decided against it.

All inference runs on your device, in your browser, via [Transformers.js](https://github.com/huggingface/transformers.js). No image is uploaded, stored or reviewed. We do not want your sandwich.

## Performance

| Specimen | Verdict | Confidence |
| --- | --- | --- |
| Hot dog | Not Uncrustable | 99.8% |
| Peanut butter and jelly sandwich | Not Uncrustable | 94.1% |
| Uncrustable | Uncrustable | 61.9% |

The system is most confident about the cases that matter least. We are monitoring this.

Earlier builds were either too large for a phone or identified a genuine Uncrustable as a peanut butter and jelly sandwich, which is technically correct and practically useless. The current build runs only the image half of the model, at 4-bit precision, against reference descriptions computed in advance at full precision. It is smaller than both of its predecessors and more decisive than either.

## Known limitations

- Accuracy is not guaranteed. Neither is supply.
- The model has never eaten an Uncrustable and is going entirely off vibes.
- A sufficiently skilled homemade Uncrustable will pass inspection. We regard this as the counterfeiter's achievement, not our failure.
- Uncrustable Detector cannot assess flavor, freshness or thaw status. Please consult the box.
- The first visit downloads the model (about 60 MB). Your browser keeps it after that, which is more than can be said for Uncrustables.

## Running locally

There is no build step.

```sh
python3 -m http.server 8000
# then open http://localhost:8000
```

## Deployment

Push to GitHub, then go to **Settings → Pages → Deploy from a branch → `main` / root**.

## Contributing

Additional reference specimens are welcome. Add a JPEG to `samples/` and list it in `SAMPLES` in `app.js`. Verdict wording lives in `verdict.js`.

Reference descriptions are precomputed. If you change the descriptions in `verdict.js`, regenerate `text-embeddings.json` with `tools/make_text_embeddings.py` (requires Python, PyTorch and `transformers`).

Please do not submit sandwiches by mail.

## License

MIT. See `LICENSE`.

---

Uncrustable Detector is an independent project and is not affiliated with, endorsed by, or in contact with The J.M. Smucker Company. "Uncrustables" and "Smucker's" are trademarks of The J.M. Smucker Company. Verdicts are not intended for food safety decisions.
