"""Contamination test calibrated on the train set itself.

A benchmark often reuses its own problems: new numbers in an old template,
the same diagram with a new question. Held-out train items are then as
similar to the rest of train as uncontaminated test items are, and a fixed
similarity level calls both copies. This test scores a random reference
subset of train against the remaining train items and flags a test item only
when it is more similar to train than all but ``level`` of the reference
items. Under the null that the test split was drawn from the same pool as
train, each per-item p-value is a conformal p-value (Bates et al. 2023,
Ann. Statist.), so P(p <= level) <= level.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

from .._validate import InputError, check_fraction, check_int, text_list
from .text import ngram_containment

_PHI_INV = NormalDist().inv_cdf


def _unit_rows(x, name: str, rows: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[0] != rows:
        raise InputError(f"{name} must have shape ({rows}, dim), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise InputError(f"{name} contains NaN or infinite values")
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise InputError(f"{name} contains a zero vector")
    return a / norm


def _max_cosine(index: np.ndarray, items: np.ndarray, block: int = 2048) -> np.ndarray:
    best = np.full(items.shape[0], -1.0)
    for i in range(0, index.shape[0], block):
        best = np.maximum(best, (items @ index[i : i + block].T).max(axis=1))
    return best


def _normal_scores(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Normal quantile of each value's rank among the reference values."""
    r = np.sort(ref)
    u = (np.searchsorted(r, x, side="right") + 0.5) / (r.size + 1.0)
    return np.array([_PHI_INV(float(v)) for v in u])


def _binom_upper(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k, n + 1)
    ]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def contamination_test(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    train_embeddings=None,
    test_embeddings=None,
    level: float = 0.01,
    reference_size: int | None = None,
    seed: int = 0,
    n: int = 13,
) -> dict:
    """Flag test items more similar to train than train items are to each other.

    A random reference subset of ``reference_size`` train items (default: a
    fifth of train, at least 2/level, at most 1,000 and at most half of
    train) is scored against the other train items, and every test item
    against all train items. Each item gets
    the n-gram ``match_score`` of :func:`ngram_containment`. When embeddings
    are given (one row per text, from any sentence encoder), it also gets the
    cosine similarity to its nearest train item, and the item score is the
    sum of the two values' normal scores, ranked among the reference items.
    Without embeddings the score is the match score alone.

    ``p_value`` of a test item is the conformal p-value of its score against
    the reference scores. Items with ``p_value <= level`` are flagged. The
    set-level ``p_value`` in the summary is the binomial upper tail of the
    number flagged with rate ``level``. It tests whether the test set holds
    more items this similar to train than a split from the same pool would.

    On GSM8K with all-MiniLM-L6-v2 embeddings and ``level=0.01``, the
    combined score flagged 0.1% of unmodified test items and found 26.0% of
    planted train copies with 30% of words replaced, where the match score
    alone found 13.2% and the cosine alone 12.8%. With 20% replaced it found
    92.8%, and the match score alone 96.0%. On MATH, held-out train items
    reach the 0.6 copy level about as often as test items (14.3% and 15.3%),
    so most of what a fixed level calls copies there is the benchmark's own
    reuse of problems, and no score separates copies with 10% or more words
    replaced from that reuse at ``level=0.01``
    (validation/results/study/contamination_benchmarks.json).

    The set-level test needs several flagged items. One copy in a set of 100
    cannot reach p <= 0.05 at ``level=0.01``. For that case use the copy level
    of :func:`ngram_containment`, which also counts the benchmark's own
    reuse.
    """
    train_texts = text_list(train_texts, "train_texts")
    test_texts = text_list(test_texts, "test_texts")
    level = check_fraction(level, "level")
    check_int(n, "n", 1)
    if (train_embeddings is None) != (test_embeddings is None):
        raise InputError("pass both train_embeddings and test_embeddings, or neither")
    n_train = len(train_texts)
    if reference_size is None:
        reference_size = min(1000, max(n_train // 5, math.ceil(2.0 / level)), n_train // 2)
    check_int(reference_size, "reference_size", 1)
    if reference_size < math.ceil(1.0 / level) or reference_size >= n_train:
        raise InputError(
            f"reference_size must be at least 1/level ({math.ceil(1.0 / level)}) and below "
            f"the {n_train} train items, got {reference_size}. Use more train items or a "
            "larger level."
        )
    if not test_texts:
        raise InputError("need at least one test text")

    rng = np.random.default_rng(seed)
    ref_idx = np.sort(rng.choice(n_train, size=reference_size, replace=False))
    keep = np.ones(n_train, dtype=bool)
    keep[ref_idx] = False
    rest = [t for t, k in zip(train_texts, keep, strict=True) if k]

    def match(index: list[str], items: list[str]) -> np.ndarray:
        r = ngram_containment(index, items, n=n)
        return np.array([x["match_score"] for x in r["per_test"]], dtype=float)

    ref_match = match(rest, [train_texts[i] for i in ref_idx])
    test_match = match(train_texts, test_texts)
    out_items: list[dict] = [{"match_score": float(v)} for v in test_match]
    if train_embeddings is not None:
        tr = _unit_rows(train_embeddings, "train_embeddings", n_train)
        te = _unit_rows(test_embeddings, "test_embeddings", len(test_texts))
        if tr.shape[1] != te.shape[1]:
            raise InputError(
                f"train and test embeddings differ in width ({tr.shape[1]} and {te.shape[1]})"
            )
        ref_cos = _max_cosine(tr[keep], tr[ref_idx])
        test_cos = _max_cosine(tr, te)
        ref_score = _normal_scores(ref_match, ref_match) + _normal_scores(ref_cos, ref_cos)
        test_score = _normal_scores(ref_match, test_match) + _normal_scores(ref_cos, test_cos)
        for d, c in zip(out_items, test_cos, strict=True):
            d["cosine"] = float(c)
        score_name = "match score and cosine"
    else:
        ref_score, test_score = ref_match, test_match
        score_name = "match score"

    srt = np.sort(ref_score)
    n_ge = reference_size - np.searchsorted(srt, test_score - 1e-12, side="left")
    p = (1.0 + n_ge) / (reference_size + 1.0)
    flagged = p <= level
    for d, s, pv, f in zip(out_items, test_score, p, flagged, strict=True):
        d.update(score=float(s), p_value=float(pv), flagged=bool(f))
    k = int(flagged.sum())
    ref_rate = float(
        np.mean(
            [(1.0 + np.sum(ref_score >= s)) / (reference_size + 1.0) <= level for s in ref_score]
        )
    )
    summary = {
        "n_test": len(test_texts),
        "n_reference": reference_size,
        "level": level,
        "score": score_name,
        "n_flagged": k,
        "share_flagged": k / len(test_texts),
        "reference_share_flagged": ref_rate,
        "p_value": _binom_upper(k, len(test_texts), level),
    }
    return {"per_test": out_items, "summary": summary}
