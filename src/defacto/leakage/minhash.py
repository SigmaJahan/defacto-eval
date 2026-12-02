"""MinHash and LSH for near-duplicate detection at scale.

The exact pair scan in ``near_duplicates`` is quadratic in the number of
documents. MinHash signatures plus locality-sensitive hashing find the same
near-duplicate pairs in roughly linear time, with a small, tunable false-
negative rate. Candidate pairs are confirmed with exact Jaccard, so the only
approximation is in the candidate set, not the reported similarity.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

from .._validate import InputError, check_fraction, check_int, check_tokenizer, text_list
from .text import _shingles, _short_exact_pairs, _tokens


def _hash_shingle(shingle: object) -> np.uint64:
    h = hashlib.md5(str(shingle).encode("utf-8")).digest()
    return np.uint64(int.from_bytes(h[:8], "little"))


class MinHash:
    """Approximate Jaccard similarity via MinHash signatures."""

    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self._a = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64) * 2 + 1
        self._b = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64)

    def signature(self, shingles: Iterable) -> np.ndarray:
        hashes = np.array([_hash_shingle(s) for s in shingles], dtype=np.uint64)
        mins = np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        if hashes.size == 0:
            return mins
        for chunk in np.array_split(hashes, max(1, hashes.size // 2048)):
            vals = self._a[:, None] * chunk[None, :] + self._b[:, None]
            mins = np.minimum(mins, vals.min(axis=1))
        return mins

    def jaccard(self, sig1: np.ndarray, sig2: np.ndarray) -> float:
        return float(np.mean(sig1 == sig2))


def _lsh_candidates(signatures: np.ndarray, num_bands: int) -> set:
    n, num_perm = signatures.shape
    rows = max(1, num_perm // num_bands)
    buckets: dict = defaultdict(set)
    for i in range(n):
        for b in range(num_bands):
            band = signatures[i, b * rows : (b + 1) * rows]
            buckets[(b, band.tobytes())].add(i)
    pairs = set()
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        ids = sorted(ids)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pairs.add((ids[a], ids[b]))
    return pairs


def near_duplicates_minhash(
    texts: Sequence[str],
    n: int = 13,
    threshold: float = 0.8,
    tokenizer: str = "word",
    num_perm: int = 128,
    num_bands: int = 16,
    seed: int = 0,
    normalize: bool = True,
) -> list:
    """Near-duplicate pairs via MinHash and LSH, with exact Jaccard on candidates.

    Returns the same list of dicts as ``near_duplicates``, sorted by similarity.
    Texts shorter than ``n`` tokens are paired only with identical texts.
    Raise ``num_perm`` and ``num_bands`` to cut false negatives on large corpora.
    """
    texts = text_list(texts, "texts")
    check_int(n, "n", 1)
    check_tokenizer(tokenizer)
    check_fraction(threshold, "threshold", closed=True)
    check_int(num_perm, "num_perm", 1)
    check_int(num_bands, "num_bands", 1)
    if num_bands > num_perm:
        raise InputError(f"num_bands ({num_bands}) cannot exceed num_perm ({num_perm})")
    toks = [_tokens(t, tokenizer, normalize) for t in texts]
    shingle_sets = [set(_shingles(t, n)) for t in toks]
    mh = MinHash(num_perm=num_perm, seed=seed)
    # Texts with no n-grams share one empty signature and would all fall in
    # one bucket. They are matched exactly by _short_exact_pairs instead.
    keep = [i for i, sh in enumerate(shingle_sets) if sh]
    pairs: set = set()
    if len(keep) > 1:
        signatures = np.stack([mh.signature(shingle_sets[i]) for i in keep])
        pairs = {(keep[a], keep[b]) for a, b in _lsh_candidates(signatures, num_bands)}
    out = _short_exact_pairs(toks, n)
    for i, j in pairs:
        a, b = shingle_sets[i], shingle_sets[j]
        if not a or not b:
            continue
        inter = len(a & b)
        union = len(a | b)
        jac = inter / union if union else 0.0
        if jac >= threshold:
            out.append({"i": i, "j": j, "jaccard": round(jac, 6)})
    out.sort(key=lambda p: (-p["jaccard"], p["i"], p["j"]))
    return out
