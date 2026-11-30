"""Label suggestion for a newly drawn shape: "bottle? 82 %".

The crop under the box is embedded with CLIP and compared with
* the label NAMES (and synonyms): zero-shot CLIP, works from the first box;
* the project's own boxes of each label: training-free few-shot as in
  Tip-Adapter (Zhang et al., ECCV 2022): affinity exp(-BETA (1 - cos)) to the
  cached example crops, averaged per label, added to the zero-shot logits
  with weight ALPHA.
Labels without examples fall back to their names.

How much to trust names vs examples depends on the project: names work for
everyday objects ("bottle"), examples for things names describe badly (game
glitches). eval/clip_eval.py: on COCO names alone are best, on game screenshots
examples alone (top-1 0.38 -> 0.78). So the weight is chosen PER PROJECT by
leave-one-out on its own boxes (`choose_alpha`): each example is predicted from
the others with every candidate weight, the most accurate one is used.
"""

from __future__ import annotations

import numpy as np

LOGIT_SCALE = 100.0  # CLIP's learned temperature for ViT-B/32
ALPHA = 10.0  # default until the project has enough examples to choose
ALPHAS = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0]
EXAMPLES_ONLY = -1.0  # pseudo-weight: ignore the names
MIN_LOO = 6  # examples needed (in >= 2 labels) before choosing the weight
BETA = 5.5  # Tip-Adapter's default sharpness
MAX_EXAMPLES = 10  # per label (most recent); as in the evaluation (K = 10)


def label_probs(crop: np.ndarray, text: np.ndarray, examples: np.ndarray | None = None,
                example_labels: np.ndarray | None = None, alpha: float = ALPHA, beta: float = BETA,
                use_text: bool = True) -> np.ndarray:
    """Probabilities over labels. crop (D,), text (L, D), examples (N, D) with label
    index per row. All embeddings L2-normalised."""
    n_labels = len(text)
    logits = LOGIT_SCALE * (text @ crop) if use_text else np.zeros(n_labels)
    if examples is not None and len(examples):
        aff = np.exp(-beta * (1 - examples @ crop))
        for c in range(n_labels):
            m = example_labels == c
            if m.any():
                logits[c] += alpha * aff[m].mean()
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def _probs_for(alpha: float, crop, text, examples, labels):
    if alpha == EXAMPLES_ONLY:
        return label_probs(crop, text, examples, labels, alpha=1.0, use_text=False)
    return label_probs(crop, text, examples if alpha > 0 else None, labels, alpha=alpha)


def choose_alpha(text: np.ndarray, examples: np.ndarray, labels: np.ndarray, beta: float = BETA) -> float:
    """Weight (or EXAMPLES_ONLY) with the best leave-one-out top-1 accuracy on the
    project's own examples; ties go to the smaller weight. ALPHA if too few examples.
    Vectorised: same result as calling label_probs once per left-out example."""
    if len(examples) < MIN_LOO or len(set(labels.tolist())) < 2:
        return ALPHA
    n, n_labels = len(examples), len(text)
    onehot = np.zeros((n, n_labels))
    onehot[np.arange(n), labels] = 1
    aff = np.exp(-beta * (1 - examples @ examples.T))
    np.fill_diagonal(aff, 0)  # leave the example itself out
    counts = onehot.sum(0)[None, :] - onehot
    mean = np.divide(aff @ onehot, counts, out=np.zeros((n, n_labels)), where=counts > 0)
    zero_shot = LOGIT_SCALE * (examples @ text.T)
    best, best_acc = ALPHA, -1.0
    for a in [*ALPHAS, EXAMPLES_ONLY]:
        logits = mean if a == EXAMPLES_ONLY else zero_shot + a * mean
        acc = float((logits.argmax(1) == labels).mean())
        if acc > best_acc + 1e-9:
            best, best_acc = a, acc
    return best


def suggest(crop: np.ndarray, text: np.ndarray, examples: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Label probabilities with the project's own best weight. Returns (probs, weight)."""
    a = choose_alpha(text, examples, labels)
    return _probs_for(a, crop, text, examples, labels), a
