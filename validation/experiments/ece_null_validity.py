"""Validity of the ECE test's p-value on real confidences, and what inflates it.

    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/ece_null_validity.py [--reps 20000]

Uses the MNLI matched confidences of the 12 verifier runs in real_controls.py.
For each design, `reps` draws of n items, a uniform test of the p-values
(Kolmogorov-Smirnov), and the rejection rate at 0.01, 0.05 and 0.10. Writes
validation/results/study/ece_null_validity.json.

Designs:
    resampled        Fresh outcomes for every draw, each item correct with
                     probability equal to its confidence. The test's exact null.
    fixed_pool_4900  One calibrated pool of 4,900 items with outcomes drawn
                     once, and draws of n items from it. Draws share one set
                     of outcomes, so the pool's own sampling noise looks like
                     miscalibration when n is a large share of the pool.
    fixed_pool_9800  The same with 9,800 items.
    isotonic_refit   Real outcomes, confidence recalibrated by isotonic
                     regression fitted on all items outside the draw.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, meta, write_json  # noqa: E402
from real_controls import UNITS, data, isotonic  # noqa: E402

from defacto.judge.calibration import ece  # noqa: E402

warnings.simplefilter("ignore")
DESIGNS = ("resampled", "fixed_pool_4900", "fixed_pool_9800", "isotonic_refit")
NS = (100, 1000)
BLOCKS = 40
BASE_SEED = 20261209
_POOLS: dict = {}


def fixed_pool(unit: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    if (unit, size) not in _POOLS:
        conf = data(unit)["mnli"]["conf"]
        rng = np.random.default_rng([BASE_SEED, unit, size])
        c = conf[rng.choice(conf.size, size=size, replace=False)]
        _POOLS[(unit, size)] = (c, rng.random(size) < c)
    return _POOLS[(unit, size)]


def run_block(args: tuple) -> tuple:
    design, n, block, reps = args
    di = DESIGNS.index(design)
    ps = []
    for r in range(reps):
        rng = np.random.default_rng([BASE_SEED, di, n, block, r])
        unit = int(rng.integers(len(UNITS)))
        seed = int(rng.integers(2**31))
        mnli = data(unit)["mnli"]
        if design == "resampled":
            conf = mnli["conf"][rng.choice(mnli["conf"].size, size=n, replace=False)]
            y = rng.random(n) < conf
        elif design.startswith("fixed_pool"):
            c, yy = fixed_pool(unit, int(design.rsplit("_", 1)[1]))
            idx = rng.choice(c.size, size=n, replace=False)
            conf, y = c[idx], yy[idx]
        else:
            perm = rng.permutation(mnli["conf"].size)
            e, f = perm[:n], perm[n:]
            conf = isotonic(mnli["conf"][f], mnli["correct"][f], mnli["conf"][e])
            y = mnli["correct"][e]
        res = ece(conf, y, seed=seed)
        ps.append((res["p_value"], res["p_value_ece"]))
    return design, n, ps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    args = ap.parse_args()
    t0 = time.time()
    per = -(-args.reps // BLOCKS)
    jobs = [(d, n, b, per) for d in DESIGNS for n in NS for b in range(BLOCKS)]
    with Pool(N_PROC) as pool:
        rows = pool.map(run_block, jobs, chunksize=1)
    agg: dict = {}
    for d, n, ps in rows:
        agg.setdefault(d, {}).setdefault(str(n), []).extend(ps)
    cells: dict = {}

    def summary(p: np.ndarray) -> dict:
        return {
            "draws": int(p.size),
            **{f"reject_{a}": float(np.mean(p <= a)) for a in (0.01, 0.05, 0.10)},
            "se_reject_0.05": float(
                np.sqrt(np.mean(p <= 0.05) * (1 - np.mean(p <= 0.05)) / p.size)
            ),
            "ks_uniform_p": float(stats.kstest(p, "uniform").pvalue),
        }

    for d, by_n in agg.items():
        for n, ps in by_n.items():
            p = np.array(ps)
            # The library's calibration test (ECE with Spiegelhalter's Z), and ECE alone.
            cells.setdefault(d, {})[n] = {**summary(p[:, 0]), "ece_only": summary(p[:, 1])}
    out = {
        "meta": meta({"reps": args.reps, "base_seed": BASE_SEED, "seconds": time.time() - t0}),
        "design": {"designs": DESIGNS, "ns": NS, "units": len(UNITS)},
        "cells": cells,
    }
    print(write_json("ece_null_validity.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
