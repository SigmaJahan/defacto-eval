"""Text-level contamination and near-duplicate detection for LLM benchmarks."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from difflib import SequenceMatcher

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


def _strip_boilerplate(toks: list, rules: list[tuple[set, int]]) -> list:
    """Drop the tokens that sit inside any listed n-gram, for each (set, n) rule."""
    drop = np.zeros(len(toks), dtype=bool)
    for grams, n in rules:
        if not grams or len(toks) < n:
            continue
        for k, sh in enumerate(_shingles(toks, n)):
            if sh in grams:
                drop[k : k + n] = True
    return [t for t, d in zip(toks, drop, strict=True) if not d]


_TILE_MAX_TOKENS = 400
# A test item whose match score reaches this level is counted as a copy of one
# train item. On GSM8K, every unmodified test item at or above 0.6 is a train
# problem reused with new names and numbers (3 of 1,319 raw questions, 4 with
# a prompt template), and 0.6 finds 95% of copies with 20% of words replaced,
# against 2% at 0.8.
COPY_LEVEL = 0.6


def _tiled_tokens(a: list, b: list, min_block: int) -> int:
    """Tokens of ``a`` covered by greedy string tiling against ``b`` (Wise 1993).

    Each round marks the longest runs that occur in both sequences on tokens
    not yet marked, in any order, until the longest run is shorter than
    ``min_block``. Reordered sentences and replaced words leave the other runs
    intact. Above ``_TILE_MAX_TOKENS`` tokens the quadratic rounds get slow,
    and difflib's order-preserving match is used instead.
    """
    if len(a) > _TILE_MAX_TOKENS or len(b) > _TILE_MAX_TOKENS:
        sm = SequenceMatcher(None, a, b, autojunk=False)
        return sum(blk.size for blk in sm.get_matching_blocks() if blk.size >= min_block)
    ma = [False] * len(a)
    mb = [False] * len(b)
    total = 0
    while True:
        best = 0
        tiles: list[tuple[int, int]] = []
        for i in range(len(a)):
            if ma[i]:
                continue
            for j in range(len(b)):
                k = 0
                while (
                    i + k < len(a)
                    and j + k < len(b)
                    and not ma[i + k]
                    and not mb[j + k]
                    and a[i + k] == b[j + k]
                ):
                    k += 1
                if k > best:
                    best, tiles = k, [(i, j)]
                elif k == best and k:
                    tiles.append((i, j))
        if best < min_block:
            return total
        for i, j in tiles:
            if not any(ma[i : i + best]) and not any(mb[j : j + best]):
                ma[i : i + best] = [True] * best
                mb[j : j + best] = [True] * best
                total += best


def _aligned_coverage(
    toks: list, index: dict, train_core: list, k: int, min_block: int, candidates: int
) -> tuple[float, int | None]:
    """Share of a test item's tokens tiled onto one train item.

    Candidates are the train items that share the most k-grams with the test
    item. Only runs of at least ``min_block`` tokens count, so scattered
    common words do not add up.
    """
    if len(toks) < k:
        return 0.0, None
    shared: Counter = Counter()
    for sh in set(_shingles(toks, k)):
        for j in index.get(sh, ()):
            shared[j] += 1
    best, best_j = 0.0, None
    # Ties go to the lower train index. Counter order follows set iteration,
    # which changes with Python's per-process string hashing.
    ranked = sorted(shared.items(), key=lambda kv: (-kv[1], kv[0]))[:candidates]
    for j, _ in ranked:
        hit = _tiled_tokens(toks, train_core[j], min_block) / len(toks)
        if hit > best:
            best, best_j = hit, j
    return best, best_j


def ngram_containment(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    n: int = 13,
    tokenizer: _Tokenizer = "word",
    normalize: bool = True,
    max_train_freq: int | None = None,
    align: bool = True,
    align_n: int = 5,
    align_min_block: int = 3,
    align_candidates: int = 5,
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

    Coverage drops fast when several words change. A 45-word item with 4
    replaced words keeps few intact 13-grams and has a median coverage near
    0.47, though 90% of its words are copied. With ``align=True`` (the
    default) each item also gets ``aligned_coverage``, the share of its tokens
    covered by runs of at least ``align_min_block`` tokens shared with one
    train item, matched in any order by greedy string tiling (Wise 1993, as
    in plagiarism detection). The train items tried are the
    ``align_candidates`` that share the most ``align_n``-grams with the test
    item. Tokens inside a boilerplate n-gram, or inside an ``align_n``-gram
    found in more than ``max_train_freq`` train items, are removed from both
    sides first. ``match_score`` is the larger of coverage and
    aligned coverage. ``summary["n_match_ge_copy_level"]`` counts items at or
    above ``COPY_LEVEL`` (0.6). On GSM8K that level finds 95% to 100% of
    copies with 20% of words replaced, numbers changed or sentences
    reordered. The 3 of 1,319 unmodified test items that reach it (4 with a
    prompt template) are train problems reused with new names and numbers
    (validation/results/study/gsm8k_contamination.json).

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
    check_int(align_n, "align_n", 1)
    check_int(align_min_block, "align_min_block", 1)
    check_int(align_candidates, "align_candidates", 1)
    if align:
        # Boilerplate for alignment also covers align_n-grams that occur in
        # more than max_train_freq train items. A template segment shorter than
        # n tokens, such as a 5-word answer cue, has no n-gram of its own and
        # would otherwise stay in every item and add to the aligned share.
        df: Counter = Counter()
        for t in train_toks:
            df.update(set(_shingles(t, align_n)))
        common = {sh for sh, c in df.items() if c > max_train_freq}
        rules = [(boilerplate, n), (common, align_n)]
        train_core = [_strip_boilerplate(t, rules) for t in train_toks]
        aidx: dict = defaultdict(list)
        for j, t in enumerate(train_core):
            for sh in set(_shingles(t, align_n)):
                aidx[sh].append(j)
        aidx = {sh: docs for sh, docs in aidx.items() if len(docs) <= max_train_freq}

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
            "aligned_coverage": 0.0,
            "aligned_train_index": None,
        }
        short = len(toks) < n
        n_short += short
        # Whole-item exact match runs for every item and ignores the
        # boilerplate filter. A test item copied into more than
        # max_train_freq train items has all its n-grams marked boilerplate,
        # so without this lookup the strongest contamination would score 0.
        hits = exact.get(tuple(toks)) if toks else None
        if short or hits:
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
        if align:
            core = _strip_boilerplate(toks, rules)
            a, aj = _aligned_coverage(
                core, aidx, train_core, align_n, align_min_block, align_candidates
            )
            row["aligned_coverage"], row["aligned_train_index"] = a, aj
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
        # Ties go to the lower train index, as in _aligned_coverage.
        j, ic = min(inter.items(), key=lambda kv: (-kv[1], kv[0]))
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

    for r in per_test:
        c = float(r["coverage"] or 0.0)
        r["match_score"] = max(0.0 if math.isnan(c) else c, float(r["aligned_coverage"] or 0.0))
    conts = np.array([r["max_containment"] for r in per_test], dtype=float)
    cov = np.array([r["coverage"] for r in per_test], dtype=float)
    score = np.array([r["match_score"] for r in per_test], dtype=float)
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
        "align": align,
        "n_aligned_ge_0_8": int(sum(float(r["aligned_coverage"] or 0.0) >= 0.8 for r in per_test)),
        "n_match_ge_0_8": int(np.sum(score >= 0.8)),
        "copy_level": COPY_LEVEL,
        "n_match_ge_copy_level": int(np.sum(score >= COPY_LEVEL)),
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
