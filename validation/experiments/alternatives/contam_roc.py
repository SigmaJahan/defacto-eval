# ruff: noqa: E402
"""Match-score distribution of clean GSM8K test items and of edited copies, and recall at levels 0.4 to 0.8.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/contam_roc.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
import zlib

import gsm8k_contamination as g
import numpy as np

train, test = g.load("train"), g.load("test")
rng = np.random.default_rng(g.BASE_SEED)
src = rng.choice(len(train), size=g.POOL, replace=False)
for fmt in ("raw", "template"):
    tr = train if fmt == "raw" else [f"{g.PREFIX} {q} {g.SUFFIX}" for q in train]
    wrap = (lambda q: q) if fmt == "raw" else (lambda q: f"{g.PREFIX} {q} {g.SUFFIX}")
    cl = g.score(tr, [wrap(q) for q in test], "defacto")["match"]
    cl_ex = np.delete(cl, g.REUSED)
    print(
        fmt,
        "clean match quantiles 50/99/99.9/max(excl 632):",
        np.round(np.quantile(cl_ex, [0.5, 0.99, 0.999]), 3),
        round(cl_ex.max(), 3),
        "reused items",
        np.round(cl[list(g.REUSED)], 3),
    )
    for e in ("synonym_10pct", "synonym_20pct", "synonym_30pct", "number_change"):
        items = [
            wrap(g.edit(e, train[j], np.random.default_rng(zlib.crc32(f"{e}{j}".encode()))))
            for j in src
        ]
        m = g.score(tr, items, "defacto")["match"]
        print(
            f"  {e}: quantiles 10/50/90 {np.round(np.quantile(m, [0.1, 0.5, 0.9]), 3)}; recall at 0.8 {np.mean(m >= 0.8):.3f}, 0.6 {np.mean(m >= 0.6):.3f}, 0.5 {np.mean(m >= 0.5):.3f}, 0.4 {np.mean(m >= 0.4):.3f}"
        )
    for t in (0.8, 0.6, 0.5, 0.4):
        print(f"  clean called copy at {t}: {np.sum(cl_ex >= t)} of {cl_ex.size}")
