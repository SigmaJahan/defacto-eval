"""Minimum detectable effect (80% power at alpha 0.05) of each DeFacto test, by n.

    PYTHONPATH=src python validation/experiments/detectable_effect.py [--seeds 400]

Uses the data generators of error_rates.py. For each test and n, the
effect is found by bisection: power is estimated with `seeds` replicates at
each step, and the search stops after 8 halvings. Writes
validation/results/study/detectable_effect.json.

Effects: drift in SD of a mean shift (continuous, and latent for 5-point
scores), calibration as accuracy below confidence, subgroup as the accuracy
drop of one of four groups from 0.8.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, cell_seed, meta, write_json  # noqa: E402
from error_rates import NS, _calibration, _drift, _subgroup  # noqa: E402

TESTS = {
    "drift_continuous/defacto_ks": (lambda r, n, e: _drift(r, n, e, False)["defacto_ks"], 2.0),
    "drift_likert/defacto_ks": (lambda r, n, e: _drift(r, n, e, True)["defacto_ks"], 2.0),
    "drift_continuous/defacto_psi": (lambda r, n, e: _drift(r, n, e, False)["defacto_psi"], 2.0),
    "drift_continuous/psi_test": (lambda r, n, e: _drift(r, n, e, False)["psi_test"], 2.0),
    "calibration/defacto_ece": (lambda r, n, e: _calibration(r, n, e)["defacto_ece"], 0.5),
    "calibration_discrete/defacto_ece": (
        lambda r, n, e: _calibration(r, n, e, True)["defacto_ece"],
        0.5,
    ),
    "subgroup/defacto_gap": (lambda r, n, e: _subgroup(r, n, e)["defacto_gap"], 0.8),
    # The ECE test alone, for comparison with the combined calibration test.
    # Added last so the seeds of the cells above stay the same.
    "calibration/defacto_ece_only": (
        lambda r, n, e: _calibration(r, n, e)["defacto_ece_only"],
        0.5,
    ),
}
BASE_SEED = 20261207
TARGET = 0.8


def power(name: str, n: int, effect: float, seeds: int, step: int) -> float:
    fn = TESTS[name][0]
    hits = 0
    for r in range(seeds):
        rng = np.random.default_rng(cell_seed(BASE_SEED, list(TESTS).index(name), n, step, r))
        hits += bool(fn(rng, n, effect))
    return hits / seeds


def mde(args: tuple) -> tuple:
    name, n, seeds = args
    lo, hi = 0.0, TESTS[name][1]
    p_hi = power(name, n, hi, seeds, 99)
    if p_hi < TARGET:
        return name, n, {"mde": None, "above": hi, "power_at_max": p_hi}
    trace = []
    for step in range(8):
        mid = (lo + hi) / 2
        p = power(name, n, mid, seeds, step)
        trace.append((mid, p))
        if p >= TARGET:
            hi = mid
        else:
            lo = mid
    return name, n, {"mde": hi, "bracket": [lo, hi], "trace": trace}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    jobs = [(name, n, args.seeds) for name in TESTS for n in NS]
    with Pool(N_PROC) as pool:
        rows = pool.map(mde, jobs, chunksize=1)
    out: dict = {"cells": {}}
    for name, n, res in rows:
        out["cells"].setdefault(name, {})[str(n)] = res
        val = f"{res['mde']:.3f}" if res["mde"] is not None else f"> {res['above']}"
        print(f"{name:36s} n={n:5d} MDE {val}")
    out["meta"] = meta({"seeds": args.seeds, "target_power": TARGET, "seconds": time.time() - t0})
    print(write_json("detectable_effect.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
