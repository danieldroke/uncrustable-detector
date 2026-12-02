// Zero-shot scoring against precomputed label embeddings. Pure math, no model.
//
// The label text never changes, so its CLIP embeddings are computed once at full
// precision (tools/make_text_embeddings.py) and shipped in text-embeddings.json.
// The browser then only has to run CLIP's image half, which keeps phones within
// their memory limits.

const normalize = (v) => {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return Array.from(v, (x) => x / n);
};

/**
 * Score an image embedding against every label, like CLIP's zero-shot pipeline.
 * @param {ArrayLike<number>} imageEmbedding raw image_embeds for one image
 * @param {{labels: string[], embeddings: number[][], logit_scale: number}} text
 * @returns {{label: string, score: number}[]} sorted best first, scores sum to 1
 */
export function scoreLabels(imageEmbedding, text) {
  const img = normalize(imageEmbedding);
  const logits = text.embeddings.map(
    (t) => text.logit_scale * t.reduce((sum, x, i) => sum + x * img[i], 0),
  );
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return text.labels
    .map((label, i) => ({ label, score: exps[i] / total }))
    .sort((a, b) => b.score - a.score);
}
