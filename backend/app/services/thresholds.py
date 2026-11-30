"""Per-label confidence thresholds learned from the user's accept / reject decisions.

Open-vocabulary detectors score classes very differently (an unfamiliar class
may be right at 0.08, a familiar one wrong at 0.4), so one global slider fits
no class. For each label with enough decisions we pick the threshold that best
separates accepted from rejected suggestions (maximum F1, accepted = positive).
"""

from __future__ import annotations

MIN_DECISIONS = 20  # fewer decisions: not enough evidence, use the global slider
MIN_EACH = 3  # need some accepts AND some rejects


def learn_threshold(scores: list[float], accepted: list[bool]) -> float | None:
    """Threshold t (suggestions with score >= t are shown) maximising F1, or None."""
    n_pos = sum(accepted)
    if len(scores) < MIN_DECISIONS or n_pos < MIN_EACH or len(scores) - n_pos < MIN_EACH:
        return None
    pairs = sorted(zip(scores, accepted), key=lambda p: -p[0])
    best_t, best_f1 = None, -1.0
    tp = fp = 0
    for k, (score, acc) in enumerate(pairs):
        tp, fp = tp + acc, fp + (not acc)
        # Only cut between different scores (ties are all shown or all hidden).
        if k + 1 < len(pairs) and pairs[k + 1][0] == score:
            continue
        f1 = 2 * tp / (2 * tp + fp + (n_pos - tp))
        if f1 > best_f1:
            best_t, best_f1 = score, f1
    return round(best_t, 4) if best_t is not None else None
