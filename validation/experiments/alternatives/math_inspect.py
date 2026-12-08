# ruff: noqa: E402
"""60 random clean MATH test items at DeFacto's copy level, each beside its matched train item, for reading by hand.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/math_inspect.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import numpy as np
from contamination_benchmarks import load_math

from defacto.leakage import ngram_containment
from defacto.leakage.text import COPY_LEVEL

tr, te = load_math("train"), load_math("test")
pt = ngram_containment(tr, te, n=13)["per_test"]
ms = np.array([x["match_score"] for x in pt])
hit = np.flatnonzero(ms >= COPY_LEVEL)
print(f"{hit.size} of {len(te)} clean test items at {COPY_LEVEL}")
for i in np.random.default_rng(20261208).choice(hit, 60, replace=False):
    x = pt[i]
    j = (
        x["aligned_train_index"]
        if (x["aligned_coverage"] or 0) >= (x["coverage"] or 0)
        else x["best_train_index"]
    )
    print(f"=== test {i} match {ms[i]:.2f} train {j}")
    print("TEST :", " ".join(te[i].split())[:400])
    print("TRAIN:", " ".join(tr[j].split())[:400])
