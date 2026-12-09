# ruff: noqa: E402
"""40 random clean MATH test items that only the embedding calls copies, beside their nearest train item.

The items are those at or above the matched cosine level of
contamination_benchmarks.py (0.824, the level that calls as many clean items
copies as DeFacto) and below DeFacto's copy level, read by hand.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/math_embed_inspect.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import numpy as np
from contamination_benchmarks import embed, load_math, max_cosine

from defacto.leakage import ngram_containment
from defacto.leakage.text import COPY_LEVEL

RESULTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "study")
with open(os.path.join(RESULTS, "contamination_benchmarks.json")) as fh:
    level = json.load(fh)["math"]["embed_matched_level"]
tr, te = load_math("train"), load_math("test")
ms = np.array([x["match_score"] for x in ngram_containment(tr, te, n=13)["per_test"]])
tr_e, te_e = embed(tr), embed(te)
cos = max_cosine(tr_e, te_e)
only = [i for i in range(len(te)) if cos[i] >= level and ms[i] < COPY_LEVEL]
print(f"{len(only)} of {len(te)} clean test items at cosine {level:.3f} and below {COPY_LEVEL}")
for i in sorted(np.random.default_rng(7).choice(only, 40, replace=False)):
    j = int(np.argmax(tr_e @ te_e[i]))
    print(f"=== test {i} cosine {cos[i]:.3f} match {ms[i]:.2f} train {j}")
    print("TEST :", " ".join(te[i].split())[:400])
    print("TRAIN:", " ".join(tr[j].split())[:400])
