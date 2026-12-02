// Uncrustable Detector verdict logic. Pure functions, no DOM, no model: easy to test.

// The model prompt keeps the brand name: that's the wording tested in Colab.
export const UNCRUSTABLE = "a photo of a Smucker's Uncrustable";

// Every label CLIP chooses between, with the roast shown when it wins.
// The first seven are the labels tested in Colab; the last three catch non-food.
export const LABELS = {
  [UNCRUSTABLE]: null,
  "a photo of a homemade crimped crustless sandwich":
    "Counterfeit detected. Homemade. We can tell.",
  "a photo of a regular peanut butter and jelly sandwich":
    "This sandwich still has its crust. Disturbing.",
  "a photo of a hot dog": "That's a hot dog. Wrong app. Wrong show.",
  "a photo of an empanada": "Empanada. Respectfully, no.",
  "a photo of ravioli": "Ravioli. Nice crimp, wrong continent.",
  "a photo of a hand pie": "Hand pie. Sir, this is a crustless establishment.",
  "a photo of a person": "That's a person. People are not Uncrustables.",
  "a photo of an animal": "That's an animal. Please do not crimp the animal.",
  "a photo of an object": "Not food. Not an Uncrustable. Not okay.",
};

// Lines for a genuine one; they poke at the quality slipping during the shortage.
export const AUTHENTIC_LINES = [
  "Authentic. Filling levels within post-shortage tolerances.",
  "Authentic. Crimp integrity confirmed. Hoard responsibly.",
  "Authentic. Smucker's still cares. For now.",
  "Authentic. Do not let this one out of your sight.",
  "Authentic. Street value: one (1) childhood.",
];

const CLOSE_CALL = 0.25; // Uncrustable score above this on a NOT verdict gets a sly aside

/**
 * Turn CLIP's ranked results into a verdict.
 * @param {{label: string, score: number}[]} results sorted best first
 * @param {() => number} rand random source in [0, 1)
 */
export function verdictFor(results, rand = Math.random) {
  const top = results[0];
  const uncrustableScore =
    results.find((r) => r.label === UNCRUSTABLE)?.score ?? 0;
  const isUncrustable = top.label === UNCRUSTABLE;

  let line;
  if (isUncrustable) {
    line = AUTHENTIC_LINES[Math.floor(rand() * AUTHENTIC_LINES.length)];
  } else {
    line = LABELS[top.label] ?? "Not an Uncrustable.";
    if (uncrustableScore > CLOSE_CALL) line += " Suspiciously close, though.";
  }

  return {
    isUncrustable,
    title: isUncrustable ? "Uncrustable" : "Not Uncrustable",
    line,
    uncrustableScore,
    topLabel: top.label,
  };
}

// "a photo of a hot dog" -> "hot dog", for the score breakdown.
export const shortLabel = (label) =>
  label === UNCRUSTABLE ? "Uncrustable" : label.replace(/^a photo of (an? )?/, "");
