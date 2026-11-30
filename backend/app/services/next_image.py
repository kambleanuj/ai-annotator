"""'Label this one next': which unfinished image teaches the project model the most.

Active learning (Settles, "Active Learning Literature Survey", 2009) with the two
classic signals, combined as in Ash et al. (BADGE, ICLR 2020) and Sener & Savarese
(core-set, ICLR 2018):

* **Unlike anything labelled** (diversity): 1 - cosine similarity between the
  image's CLIP embedding and its nearest finished image. Works from the very
  first image, before any model exists, for any kind of image.
* **The AI is unsure** (uncertainty): once a project model exists, the sum over
  its detections of 1 - |2 s - 1| (s = confidence): 1 for a 50 % detection,
  0 for a certain one or none. Images with many half-sure objects score high.

Score = diversity / max diversity + uncertainty / max uncertainty over the
candidates. Picking several in a row updates "nearest finished image" with the
images already picked, so a batch does not contain near-copies (greedy k-centre).

**Mixed with random picks later on.** Measured against random order with
eval/active_eval.py: the smart order is clearly better up to ~16 images, even at
24, but on game screenshots random order was better at 32 (0.89 vs 0.80 mAP@0.5):
diversity sampling keeps choosing unusual images once the common cases are
covered, while most images are ordinary (a known weakness of pure
uncertainty/diversity sampling; mixing in random picks is the usual remedy, e.g.
the epsilon-greedy / hybrid strategies in Settles 2009). So from MIX_AFTER
finished images on, every second pick is a random unfinished image.
"""

from __future__ import annotations

import random

import numpy as np

UNCERTAIN_MIN_CONF = 0.05  # detections below this are noise, not uncertainty
MIX_AFTER = 24  # finished images from which every second pick is random


def uncertainty(scores: list[float]) -> float:
    s = np.asarray([x for x in scores if x >= UNCERTAIN_MIN_CONF], dtype=np.float64)
    return float((1 - np.abs(2 * s - 1)).sum()) if s.size else 0.0


def _norm(v: np.ndarray) -> np.ndarray:
    m = float(v.max()) if v.size else 0.0
    return v / m if m > 0 else np.zeros_like(v)


def is_random_turn(finished: int, mix_after: int = MIX_AFTER) -> bool:
    """Whether the pick made when `finished` images are done is a random one:
    every second pick (odd counts) from `mix_after` on."""
    return finished >= mix_after and finished % 2 == 1


def rank(candidates: np.ndarray, labelled: np.ndarray, unc: np.ndarray | None = None,
         k: int = 1, rng: random.Random | None = None,
         mix_after: int = MIX_AFTER) -> list[tuple[int, float, float, float, bool]]:
    """Pick k candidates. `candidates` (N, D) and `labelled` (M, D) are L2-normalised
    embeddings, `unc` (N,) uncertainties or None (no model yet). With `rng`, picks
    made on a random turn (is_random_turn) are random; without it, all are smart.
    Returns [(index, score, diversity, uncertainty, random_pick)] in picking order."""
    n = len(candidates)
    if n == 0:
        return []
    nearest = (candidates @ labelled.T).max(1) if len(labelled) else np.full(n, -1.0)
    u = _norm(np.asarray(unc, dtype=np.float64)) if unc is not None else np.zeros(n)
    chosen: list[tuple[int, float, float, float, bool]] = []
    free = np.ones(n, dtype=bool)
    for j in range(min(k, n)):
        div = np.clip(1 - nearest, 0, 2)
        score = _norm(np.where(free, div, 0)) + u
        score = np.where(free, score, -np.inf)
        lucky = rng is not None and is_random_turn(len(labelled) + j, mix_after)
        i = rng.choice(np.flatnonzero(free).tolist()) if lucky else int(score.argmax())
        chosen.append((i, float(score[i]), float(div[i]), float(unc[i]) if unc is not None else 0.0, lucky))
        free[i] = False
        nearest = np.maximum(nearest, candidates @ candidates[i])
    return chosen
