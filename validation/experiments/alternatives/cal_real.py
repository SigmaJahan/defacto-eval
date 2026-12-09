# ruff: noqa: E402
"""The same three calibration tests on real raw verifier confidences (MNLI, HANS, ANLI R1).

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/cal_real.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
from multiprocessing import Pool

import numpy as np
import real_controls as rc
from cal_joint import joint


def cell(a):
    src, n, reps = a
    out = {"ece": [], "mean": [], "joint": []}
    for r in range(reps):
        rng = np.random.default_rng([9, n, r, len(src)])
        d = rc.data(int(rng.integers(12)))[src]
        idx = rng.choice(d["conf"].size, n, replace=False)
        pe, pg, pj = joint(d["conf"][idx], d["correct"][idx], int(rng.integers(2**31)))
        out["ece"].append(pe <= 0.05)
        out["mean"].append(pg <= 0.05)
        out["joint"].append(pj <= 0.05)
    return src, n, {k: round(100 * np.mean(v), 1) for k, v in out.items()}


if __name__ == "__main__":
    with Pool(9) as p:
        for r in p.imap(
            cell, [(s, n, 1000) for s in ("mnli", "hans", "anli") for n in (30, 100, 300)]
        ):
            print(*r, flush=True)
