# ruff: noqa: E402
"""Contamination recall and clean false calls for n-gram sizes 8, 10, 13 and 16.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/ngram_n.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
import zlib

import gsm8k_contamination as g
import numpy as np

from defacto.leakage import ngram_containment

train, test = g.load("train"), g.load("test")
rng = np.random.default_rng(g.BASE_SEED)
src = rng.choice(len(train), size=g.POOL, replace=False)
reused = [632, 602, 824]
for n in (8, 10, 13, 16):
    cl = np.array([x["match_score"] for x in ngram_containment(train, test, n=n)["per_test"]])
    cx = np.delete(cl, reused)
    row = [f"n={n}: clean>=0.6 {np.sum(cx >= 0.6)}, >=0.8 {np.sum(cx >= 0.8)}"]
    for e in ("synonym_20pct", "synonym_30pct", "number_change", "sentence_reorder"):
        items = [
            g.edit(e, train[j], np.random.default_rng(zlib.crc32(f"{e}{j}".encode()))) for j in src
        ]
        m = np.array([x["match_score"] for x in ngram_containment(train, items, n=n)["per_test"]])
        row.append(f"{e} {100 * np.mean(m >= 0.6):.1f}/{100 * np.mean(m >= 0.8):.1f}")
    print("; ".join(row), flush=True)
