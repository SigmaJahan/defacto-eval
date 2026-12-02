"""Text-level contamination and near-duplicate detection for LLM benchmarks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from .._validate import InputError, check_fraction, check_int, check_tokenizer, text_list

_Tokenizer = str | Callable[[str], Iterable[str]]


def _tokenize(text: str, n: int, tokenizer: _Tokenizer) -> set:
    if callable(tokenizer):
        toks = list(tokenizer(text))
    elif tokenizer == "word":
        toks = text.split()
    else:
        toks = list(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def ngram_containment(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    n: int = 13,
    tokenizer: _Tokenizer = "word",
) -> dict:
    """Measure how much of each test item already appears in the train set.

    For each test document it reports the maximum n-gram **containment** and
    **Jaccard** overlap against any single train document, plus the best-matching
    train index. Containment is ``|test_shingles ∩ train_shingles| /
    |test_shingles|``; a value near 1 means a test example is almost a verbatim
    copy of (part of) a training example.

    Uses an inverted index, so it scales to tens of thousands of documents
    without a pairwise blow-up.
    """
    train_texts = text_list(train_texts, "train_texts")
    test_texts = text_list(test_texts, "test_texts")
    if not train_texts or not test_texts:
        raise InputError(
            f"need at least one train and one test text, got {len(train_texts)} train "
            f"and {len(test_texts)} test"
        )
    check_int(n, "n", 1)
    check_tokenizer(tokenizer)
    train_sets = [_tokenize(t, n, tokenizer) for t in train_texts]
    test_sets = [_tokenize(t, n, tokenizer) for t in test_texts]
    train_sizes = [len(s) for s in train_sets]

    index: dict = defaultdict(list)
    for j, s in enumerate(train_sets):
        for sh in s:
            index[sh].append(j)

    per_test = []
    for i, ts in enumerate(test_sets):
        if not ts:
            per_test.append(
                {
                    "test_index": i,
                    "max_containment": 0.0,
                    "max_jaccard": 0.0,
                    "best_train_index": None,
                    "overlap_shingles": 0,
                    "test_shingles": 0,
                }
            )
            continue
        inter: dict = defaultdict(int)
        for sh in ts:
            for j in index.get(sh, ()):
                inter[j] += 1
        if not inter:
            per_test.append(
                {
                    "test_index": i,
                    "max_containment": 0.0,
                    "max_jaccard": 0.0,
                    "best_train_index": None,
                    "overlap_shingles": 0,
                    "test_shingles": len(ts),
                }
            )
            continue
        j, ic = max(inter.items(), key=lambda kv: kv[1])
        cont = ic / len(ts)
        union = train_sizes[j] + len(ts) - ic
        jac = ic / union if union else 0.0
        per_test.append(
            {
                "test_index": i,
                "max_containment": cont,
                "max_jaccard": jac,
                "best_train_index": j,
                "overlap_shingles": ic,
                "test_shingles": len(ts),
            }
        )

    conts = np.array([r["max_containment"] for r in per_test], dtype=float)
    summary = {
        "n_train": len(train_texts),
        "n_test": len(test_texts),
        "n": n,
        "tokenizer": tokenizer,
        "mean_max_containment": float(conts.mean()) if conts.size else 0.0,
        "max_containment": float(conts.max()) if conts.size else 0.0,
        "n_containment_ge_0_5": int(np.sum(conts >= 0.5)),
        "n_containment_ge_0_8": int(np.sum(conts >= 0.8)),
    }
    return {"summary": summary, "per_test": per_test}


def near_duplicates(
    texts: Sequence[str],
    n: int = 13,
    threshold: float = 0.8,
    tokenizer: _Tokenizer = "word",
) -> list:
    """Find near-duplicate pairs (Jaccard of n-gram sets >= threshold).

    Returns a list of ``{"i", "j", "jaccard"}`` dicts, sorted by similarity.
    Exact pairwise comparison; for very large corpora pre-filter with a
    shingle index (not yet implemented).
    """
    texts = text_list(texts, "texts")
    check_int(n, "n", 1)
    check_tokenizer(tokenizer)
    check_fraction(threshold, "threshold", closed=True)
    sets = [_tokenize(t, n, tokenizer) for t in texts]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            if not a or not b:
                continue
            inter = len(a & b)
            union = len(a | b)
            jac = inter / union if union else 0.0
            if jac >= threshold:
                pairs.append({"i": i, "j": j, "jaccard": round(jac, 6)})
    pairs.sort(key=lambda p: p["jaccard"], reverse=True)
    return pairs
