"""Text-level contamination and near-duplicate detection for LLM benchmarks."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from .._validate import InputError, check_fraction, check_int, check_tokenizer, text_list

_Tokenizer = str | Callable[[str], Iterable[str]]

# Characters that render as nothing but split or join words.
_INVISIBLE = dict.fromkeys(map(ord, "­​‌‍⁠﻿"), None)
_NOT_WORD = re.compile(r"[^\w\s]|_")


def normalize_text(text: str) -> str:
    """Normalize text before matching.

    Applies Unicode NFKC (full-width digits and ligatures become plain
    characters), removes zero-width characters, case-folds, deletes
    punctuation and symbols, and collapses whitespace. A copy that
    was only re-cased, re-punctuated or re-spaced then matches its source.
    """
    t = unicodedata.normalize("NFKC", text).translate(_INVISIBLE).casefold()
    return " ".join(_NOT_WORD.sub("", t).split())


def _tokens(text: str, tokenizer: _Tokenizer, normalize: bool) -> list:
    if normalize:
        text = normalize_text(text)
    if callable(tokenizer):
        return list(tokenizer(text))
    if tokenizer == "word":
        return text.split()
    return list(text)


def _shingles(toks: list, n: int) -> list:
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def _tokenize(text: str, n: int, tokenizer: _Tokenizer, normalize: bool = False) -> set:
    return set(_shingles(_tokens(text, tokenizer, normalize), n))


def _exact_index(token_lists: list) -> dict:
    """Map each distinct token sequence to the indices that hold it."""
    index: dict = defaultdict(list)
    for i, toks in enumerate(token_lists):
        if toks:
            index[tuple(toks)].append(i)
    return index


def ngram_containment(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    n: int = 13,
    tokenizer: _Tokenizer = "word",
    normalize: bool = True,
    max_train_freq: int | None = None,
) -> dict:
    """Measure how much of each test item already appears in the train set.

    For each test item it reports three overlaps with the single train item
    that shares the most n-grams:

    - ``max_containment``, the share of the test item's n-grams found in that
      train item.
    - ``coverage``, the share of the test item's tokens that sit inside at
      least one shared n-gram. One changed word breaks up to ``n`` n-grams but
      only one token, so coverage stays near 1 for a copy with a few edits.
    - ``max_jaccard``, the n-gram Jaccard similarity.

    Text is normalized first (see :func:`normalize_text`) unless
    ``normalize=False``. A test item with fewer than ``n`` tokens has no
    n-grams. It is matched as a whole against every train item instead, and
    scores 1.0 when an identical train item exists.

    An n-gram found in more than ``max_train_freq`` train items is treated as
    boilerplate, such as a prompt template wrapped around every question, and
    is ignored on both sides. Without this rule an uncontaminated split that shares a
    template matches every train item on the template alone. Overlaps and
    coverage then count only the tokens of the test item that sit in at least
    one n-gram that is not boilerplate. The default, ``None``, uses the larger
    of 10 and 1% of the train items. Pass ``len(train_texts)`` to keep every
    n-gram.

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
    if max_train_freq is None:
        max_train_freq = max(10, math.ceil(0.01 * len(train_texts)))
    check_int(max_train_freq, "max_train_freq", 1)
    train_toks = [_tokens(t, tokenizer, normalize) for t in train_texts]
    test_toks = [_tokens(t, tokenizer, normalize) for t in test_texts]
    train_sets = [set(_shingles(t, n)) for t in train_toks]

    index: dict = defaultdict(list)
    for j, s in enumerate(train_sets):
        for sh in s:
            index[sh].append(j)
    boilerplate = {sh for sh, docs in index.items() if len(docs) > max_train_freq}
    for sh in boilerplate:
        del index[sh]
    if boilerplate:
        train_sets = [s - boilerplate for s in train_sets]
    train_sizes = [len(s) for s in train_sets]
    exact = _exact_index(train_toks)

    per_test = []
    n_short = 0
    for i, toks in enumerate(test_toks):
        row = {
            "test_index": i,
            "max_containment": 0.0,
            "coverage": 0.0,
            "max_jaccard": 0.0,
            "best_train_index": None,
            "overlap_shingles": 0,
            "test_shingles": 0,
            "match": "none",
        }
        if len(toks) < n:
            n_short += 1
            hits = exact.get(tuple(toks)) if toks else None
            if hits:
                j = hits[0]
                row.update(
                    {
                        "max_containment": 1.0,
                        "coverage": 1.0,
                        "max_jaccard": 1.0,
                        "best_train_index": j,
                        "match": "exact",
                    }
                )
            per_test.append(row)
            continue
        shingles = _shingles(toks, n)
        ts = set(shingles) - boilerplate
        row["test_shingles"] = len(ts)
        inter: dict = defaultdict(int)
        for sh in ts:
            for j in index.get(sh, ()):
                inter[j] += 1
        if not inter:
            per_test.append(row)
            continue
        j, ic = max(inter.items(), key=lambda kv: kv[1])
        # Tokens inside a non-boilerplate n-gram, and those shared with the best item.
        counted = np.zeros(len(toks), dtype=bool)
        covered = np.zeros(len(toks), dtype=bool)
        best = train_sets[j]
        for k, sh in enumerate(shingles):
            if sh in ts:
                counted[k : k + n] = True
                if sh in best:
                    covered[k : k + n] = True
        union = train_sizes[j] + len(ts) - ic
        row.update(
            {
                "max_containment": ic / len(ts),
                "coverage": (
                    int(covered.sum()) / int(counted.sum()) if counted.any() else float("nan")
                ),
                "max_jaccard": ic / union if union else 0.0,
                "best_train_index": j,
                "overlap_shingles": ic,
                "match": "ngram",
            }
        )
        per_test.append(row)

    conts = np.array([r["max_containment"] for r in per_test], dtype=float)
    cov = np.array([r["coverage"] for r in per_test], dtype=float)
    summary = {
        "n_train": len(train_texts),
        "n_test": len(test_texts),
        "n": n,
        "tokenizer": tokenizer if isinstance(tokenizer, str) else "custom",
        "normalize": normalize,
        "max_train_freq": max_train_freq,
        "n_boilerplate_ngrams": len(boilerplate),
        "n_short_test": n_short,
        "mean_max_containment": float(conts.mean()),
        "max_containment": float(conts.max()),
        "n_containment_ge_0_5": int(np.sum(conts >= 0.5)),
        "n_containment_ge_0_8": int(np.sum(conts >= 0.8)),
        "mean_coverage": float(cov.mean()),
        "n_coverage_ge_0_5": int(np.sum(cov >= 0.5)),
        "n_coverage_ge_0_8": int(np.sum(cov >= 0.8)),
    }
    return {"summary": summary, "per_test": per_test}


def _short_exact_pairs(token_lists: list, n: int) -> list:
    """Identical pairs among texts too short to have any n-grams."""
    groups = _exact_index([t if len(t) < n else [] for t in token_lists])
    pairs = []
    for ids in groups.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pairs.append({"i": ids[a], "j": ids[b], "jaccard": 1.0})
    return pairs


def near_duplicates(
    texts: Sequence[str],
    n: int = 13,
    threshold: float = 0.8,
    tokenizer: _Tokenizer = "word",
    normalize: bool = True,
) -> list:
    """Find near-duplicate pairs (Jaccard of n-gram sets >= threshold).

    Returns a list of ``{"i", "j", "jaccard"}`` dicts, sorted by similarity.
    Texts shorter than ``n`` tokens are paired only with identical texts.
    Exact pairwise comparison; for very large corpora use
    :func:`near_duplicates_minhash`.
    """
    texts = text_list(texts, "texts")
    check_int(n, "n", 1)
    check_tokenizer(tokenizer)
    check_fraction(threshold, "threshold", closed=True)
    toks = [_tokens(t, tokenizer, normalize) for t in texts]
    sets = [set(_shingles(t, n)) for t in toks]
    pairs = _short_exact_pairs(toks, n)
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
    pairs.sort(key=lambda p: (-p["jaccard"], p["i"], p["j"]))
    return pairs
