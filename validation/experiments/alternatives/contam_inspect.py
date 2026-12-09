# ruff: noqa: E402
"""Every clean GSM8K test item with a match score of 0.5 or more, with the train item it matches.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/contam_inspect.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys

import gsm8k_contamination as g
import numpy as np

from defacto.leakage import ngram_containment

train, test = g.load("train"), g.load("test")
r = ngram_containment(train, test, n=13)
ms = np.array([x["match_score"] for x in r["per_test"]])
for i in np.flatnonzero(ms >= 0.5)[np.argsort(-ms[ms >= 0.5])]:
    pt = r["per_test"][i]
    print(f"--- test {i} match {ms[i]:.3f} keys {[k for k in pt if 'train' in k or 'index' in k]}")
    print("TEST :", test[i][:260])
    j = (
        pt.get("aligned_train_index")
        if pt.get("aligned_train_index") is not None
        else pt.get("best_train_index")
    )
    if j is not None:
        print("TRAIN:", train[j][:260])
