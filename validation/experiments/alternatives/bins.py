# ruff: noqa: E402
"""ECE test with 5, 10, 15 and 20 bins, on simulation and on real raw verifier confidences.

PYTHONPATH=src python validation/experiments/alternatives/bins.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
from multiprocessing import Pool

import numpy as np
import real_controls as rc
from common import cell_seed

from defacto.judge.calibration import ece


def cell(a):
    kind, n, eff, reps = a
    out = {}
    for r in range(reps):
        rng = np.random.default_rng(cell_seed(5151, len(kind), n, int(eff * 1000), r))
        if kind == "sim":
            conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
            y = rng.random(n) < np.clip(conf - eff, 0, 1)
        else:
            d = rc.data(int(rng.integers(12)))["mnli"]
            idx = rng.choice(d["conf"].size, n, replace=False)
            conf = d["conf"][idx]
            y = d["correct"][idx]
        s = int(rng.integers(2**31))
        for b in (5, 10, 15, 20):
            out.setdefault(b, []).append(
                ece(conf, y, n_bins=b, seed=s, test="ece")["p_value"] <= 0.05
            )
    return kind, n, eff, {b: round(100 * np.mean(v), 1) for b, v in out.items()}


if __name__ == "__main__":
    jobs = [("sim", n, e, 2000) for n in (30, 100, 300) for e in (0, 0.05, 0.1)] + [
        ("real", n, 0, 2000) for n in (30, 100, 300)
    ]
    with Pool(9) as p:
        for r in p.imap(cell, jobs):
            print(*r, flush=True)
