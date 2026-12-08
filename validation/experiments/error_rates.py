"""False alarm rate and power of each audit test against the rule practitioners use.

    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/error_rates.py [--seeds 1000] [--quick]

For every test we simulate data with no problem (effect 0, the false alarm
rate) and with a planted problem of growing size (power), at n of 30, 100, 300 and 1,000. Each cell compares the DeFacto rule
with the common rules on the same draws. Writes
validation/results/study/error_rates.json.

Tests and rules:

drift_continuous, drift_likert
    Reference and monitoring samples of n each. Planted problem: a mean shift
    of `effect` SD (on the latent normal for 5-point scores).
    psi_0.1 / psi_0.25   PSI with 10 reference-quantile bins at or above the band.
    ks_scipy             scipy.stats.ks_2samp with its default method, p < 0.05.
    ks_asymptotic        scipy.stats.ks_2samp(method="asymp"), p < 0.05.
    ad_scipy             scipy.stats.anderson_ksamp, p < 0.05 (scipy caps its p-value to [0.001, 0.25]).
    psi_test             PSI above its same-size null (p <= 0.05), with no band.
    defacto_psi          PSI band reached (0.1 or more) and psi_test passed. The
                         band is an effect floor, so power falls at large n
                         for shifts whose PSI stays below 0.1.
    defacto_ks           KS with a permutation p for ties or n < 1,000, p < 0.05.
calibration
    A 3-class judge with confidence in [1/3, 1]. Planted problem: accuracy is
    `effect` below confidence (overconfidence).
    ece_0.05 / ece_0.10  15-bin ECE at or above the threshold.
    defacto_ece          the library's calibration test, p <= 0.05: the exact min-p
                         combination of ECE and Spiegelhalter's Z, both against
                         simulated calibrated judges with the same confidences.
    defacto_ece_only     ECE alone against the same simulated judges.
    defacto_ece_equal_mass  the same test with 15 equal-mass bins (a measured variant, not the default).
calibration_discrete
    As calibration, with verbalized-style confidences from {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}.
subgroup
    Four groups of n / 4 items, judge accuracy 0.8. Planted problem: one group
    is `effect` less accurate.
    gap_0.05 / gap_0.10  raw max accuracy gap at or above the threshold.
    pairwise_z           any of the 6 uncorrected two-proportion z-tests p < 0.05.
    defacto_gap          permutation test of the max gap, p <= 0.05.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, cell_seed, meta, rate_cell, write_json  # noqa: E402
from scipy import stats  # noqa: E402

from defacto.judge import _subgroup_bias  # noqa: E402
from defacto.judge.calibration import ece  # noqa: E402
from defacto.monitoring import ks_two_sample, psi  # noqa: E402

warnings.simplefilter("ignore")
NS = (30, 100, 300, 1000)
EFFECTS = {
    "drift_continuous": (0.0, 0.1, 0.2, 0.3, 0.5, 1.0),
    "drift_likert": (0.0, 0.1, 0.2, 0.3, 0.5, 1.0),
    "calibration": (0.0, 0.025, 0.05, 0.1, 0.15, 0.2),
    "calibration_discrete": (0.0, 0.025, 0.05, 0.1, 0.15, 0.2),
    "subgroup": (0.0, 0.05, 0.1, 0.15, 0.2, 0.3),
}
LIKERT_CUTS = np.array([-1.5, -0.5, 0.5, 1.5])
N_GROUPS = 4
BASE_SEED = 20261206


def _drift(rng, n: int, effect: float, likert: bool) -> dict:
    ref = rng.normal(size=n)
    mon = rng.normal(loc=effect, size=n)
    if likert:
        ref = np.searchsorted(LIKERT_CUTS, ref).astype(float) + 1
        mon = np.searchsorted(LIKERT_CUTS, mon).astype(float) + 1
    s = int(rng.integers(2**31))
    p = psi(ref, mon, seed=s)
    k = ks_two_sample(ref, mon, seed=s)
    return {
        "psi_0.1": p["psi"] >= 0.1,
        "psi_0.25": p["psi"] >= 0.25,
        "ks_scipy": stats.ks_2samp(ref, mon).pvalue < 0.05,
        "ks_asymptotic": stats.ks_2samp(ref, mon, method="asymp").pvalue < 0.05,
        "ad_scipy": stats.anderson_ksamp([ref, mon]).pvalue < 0.05,
        "psi_test": p["p_value"] <= 0.05,
        "defacto_psi": p["verdict"] in ("moderate_shift", "significant_shift"),
        "defacto_ks": bool(k["significant"]),
    }


VERBAL = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
VERBAL_P = np.array([0.05, 0.1, 0.15, 0.25, 0.3, 0.15])


def _calibration(rng, n: int, effect: float, discrete: bool = False) -> dict:
    if discrete:
        conf = rng.choice(VERBAL, size=n, p=VERBAL_P)
    else:
        conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    correct = rng.random(n) < np.clip(conf - effect, 0.0, 1.0)
    s = int(rng.integers(2**31))
    e = ece(conf, correct, seed=s)
    m = ece(conf, correct, scheme="equal_mass", seed=s)
    return {
        "ece_0.05": e["ece"] >= 0.05,
        "ece_0.10": e["ece"] >= 0.10,
        "defacto_ece": e["p_value"] <= 0.05,
        "defacto_ece_only": e["p_value_ece"] <= 0.05,
        "defacto_ece_equal_mass": m["p_value"] <= 0.05,
    }


def _two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(k1 / n1 - k2 / n2) / se
    return math.erfc(z / math.sqrt(2))


def _subgroup(rng, n: int, effect: float) -> dict:
    groups = np.arange(n) % N_GROUPS
    acc = np.where(groups == 0, 0.8 - effect, 0.8)
    hit = rng.random(n) < acc
    gold = [1] * n
    judge = [1 if h else 0 for h in hit]
    res = _subgroup_bias(gold, judge, list(groups), seed=int(rng.integers(2**31)))
    ks = [int(hit[groups == g].sum()) for g in range(N_GROUPS)]
    ns = [int((groups == g).sum()) for g in range(N_GROUPS)]
    pair = min(
        _two_prop_p(ks[i], ns[i], ks[j], ns[j])
        for i, j in itertools.combinations(range(N_GROUPS), 2)
    )
    gap = res["max_accuracy_gap"]
    return {
        "gap_0.05": gap >= 0.05,
        "gap_0.10": gap >= 0.10,
        "pairwise_z": pair < 0.05,
        "defacto_gap": res["p_value"] <= 0.05,
    }


def run_cell(args: tuple) -> tuple:
    test, ti, n, ei, effect, n_seeds = args
    out: dict[str, list] = {}
    for r in range(n_seeds):
        rng = np.random.default_rng(cell_seed(BASE_SEED, ti, n, ei, r))
        if test == "drift_continuous":
            flags = _drift(rng, n, effect, likert=False)
        elif test == "drift_likert":
            flags = _drift(rng, n, effect, likert=True)
        elif test == "calibration":
            flags = _calibration(rng, n, effect)
        elif test == "calibration_discrete":
            flags = _calibration(rng, n, effect, discrete=True)
        else:
            flags = _subgroup(rng, n, effect)
        for k, v in flags.items():
            out.setdefault(k, []).append(v)
    return test, n, effect, {k: rate_cell(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="50 seeds, for a smoke run")
    args = ap.parse_args()
    n_seeds = 50 if args.quick else args.seeds
    jobs = [
        (test, ti, n, ei, eff, n_seeds)
        for ti, (test, effs) in enumerate(EFFECTS.items())
        for n in NS
        for ei, eff in enumerate(effs)
    ]
    t0 = time.time()
    with Pool(N_PROC) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    cells: dict = {}
    for test, n, effect, rates in rows:
        cells.setdefault(test, {}).setdefault(str(n), {})[str(effect)] = rates
    out = {
        "meta": meta({"n_seeds": n_seeds, "base_seed": BASE_SEED, "seconds": time.time() - t0}),
        "design": {"ns": NS, "effects": EFFECTS, "n_groups": N_GROUPS, "alpha": 0.05},
        "cells": cells,
    }
    name = "error_rates_quick.json" if args.quick else "error_rates.json"
    print(write_json(name, out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
