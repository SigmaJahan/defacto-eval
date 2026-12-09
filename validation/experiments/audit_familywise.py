"""Family-wise false alarm rate of a full audit, with and without Holm.

    PYTHONPATH=src python validation/experiments/audit_familywise.py [--seeds 1000] [--quick]

One simulated audit runs 14 tests on independent data of n items each:

- calibration of a 3-class judge (as in error_rates.py),
- the max subgroup gap across 4 groups,
- PSI and KS drift on 6 monitored score columns, 3 continuous and 3 on a
  5-point scale. PSI and KS on one column share their data.

Scenarios: clean (no problem anywhere), drift (one continuous column shifted
by 0.5 SD), and calibration (accuracy 0.1 below confidence). An audit raises
a false alarm when any test on a clean part fires, and it detects the planted
problem when the test on that part fires.

Rules, compared on the same draws:

    thresholds   ECE >= 0.05, raw gap >= 0.05, PSI >= 0.1, scipy KS p < 0.05.
    defacto      every test at alpha 0.05, uncorrected (the rules of error_rates.py).
    defacto_holm Holm's step-down procedure at a family-wise alpha of 0.05
                 over 8 hypotheses: calibration, subgroup, and one drift
                 hypothesis per column tested by KS. PSI tests the same
                 hypothesis on the same data, so it fires only when the KS
                 test of its column is rejected and its 0.1 band is reached.
                 Counting PSI and KS as 14 separate tests detected the planted
                 drift in 52.5% of audits at n = 100, against 56.1% with 8
                 (alternatives/family.txt).
    report       the findings of judge_findings and drift_findings in one
                 build_report, where a finding fires when it is rated low or
                 above. KS also needs D >= 0.1 there.
    report_holm  the same report with build_report(family_alpha=0.05).

Writes validation/results/study/audit_familywise.json.
"""

from __future__ import annotations

import argparse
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
from defacto.report import build_report, drift_findings, judge_findings  # noqa: E402
from defacto.report.build import TESTED_FINDINGS  # noqa: E402

warnings.simplefilter("ignore")
NS = (30, 100, 300, 1000)
SCENARIOS = {"clean": None, "drift": ("drift_c0", 0.5), "calibration": ("calibration", 0.1)}
COLUMNS = ("c0", "c1", "c2", "l0", "l1", "l2")
LIKERT_CUTS = np.array([-1.5, -0.5, 0.5, 1.5])
N_GROUPS = 4
ALPHA = 0.05
BASE_SEED = 20261207


def holm(p: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Rejections of Holm's step-down procedure, in the input order."""
    order = np.argsort(p)
    m = p.size
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


def _paired_holm(pv: np.ndarray, names: list) -> np.ndarray:
    """Holm over one hypothesis per column, tested by KS. PSI takes its column's KS result."""
    primary = np.array([not nm.startswith("psi_") for nm in names])
    rej_primary = holm(pv[primary])
    rej = np.zeros(len(names), dtype=bool)
    rej[np.flatnonzero(primary)] = rej_primary
    for i, nm in enumerate(names):
        if nm.startswith("psi_"):
            rej[i] = rej[names.index("ks_" + nm[4:])]
    return rej


def _report_fires(findings: list, family_alpha: float | None) -> np.ndarray:
    rep = build_report(
        "audit",
        [dict(f, metrics=dict(f.get("metrics") or {})) for f in findings],
        family_alpha=family_alpha,
    )
    # judge_findings also returns an agreement finding with no gold labels here,
    # which is outside the tested family.
    return np.array(
        [f["severity"] != "info" for f in rep["findings"] if f["type"] in TESTED_FINDINGS]
    )


def one_audit(rng, n: int, planted: tuple | None) -> dict:
    part, effect = planted if planted else ("", 0.0)
    names, p, extra, thr, fs = [], [], [], [], []

    conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    shift = effect if part == "calibration" else 0.0
    correct = rng.random(n) < np.clip(conf - shift, 0.0, 1.0)
    e = ece(conf, correct, seed=int(rng.integers(2**31)))
    names.append("calibration")
    p.append(e["p_value"])
    extra.append(True)
    thr.append(e["ece"] >= 0.05)

    groups = np.arange(n) % N_GROUPS
    hit = rng.random(n) < 0.8
    g = _subgroup_bias(
        [1] * n, hit.astype(int).tolist(), groups.tolist(), seed=int(rng.integers(2**31))
    )
    fs += judge_findings({"calibration": e, "subgroup_bias": g})
    names.append("subgroup")
    p.append(g["p_value"])
    extra.append(True)
    thr.append(g["max_accuracy_gap"] >= 0.05)

    for col in COLUMNS:
        loc = effect if part == f"drift_{col}" else 0.0
        ref = rng.normal(size=n)
        mon = rng.normal(loc=loc, size=n)
        if col.startswith("l"):
            ref = np.searchsorted(LIKERT_CUTS, ref).astype(float) + 1
            mon = np.searchsorted(LIKERT_CUTS, mon).astype(float) + 1
        s = int(rng.integers(2**31))
        ps = psi(ref, mon, seed=s)
        ks = ks_two_sample(ref, mon, seed=s)
        fs += drift_findings({"psi": ps, "ks": ks})
        names += [f"psi_{col}", f"ks_{col}"]
        p += [ps["p_value"], ks["p_value"]]
        extra += [ps["band"] != "stable", True]
        thr += [ps["psi"] >= 0.1, stats.ks_2samp(ref, mon).pvalue < ALPHA]

    pv = np.asarray(p, dtype=float)
    ok = np.asarray(extra)
    fire = {
        "thresholds": np.asarray(thr),
        "defacto": (pv <= ALPHA) & ok,
        "defacto_holm": _paired_holm(pv, names) & ok,
        "report": _report_fires(fs, None),
        "report_holm": _report_fires(fs, ALPHA),
    }
    target = {"drift": ("psi_c0", "ks_c0"), "calibration": ("calibration",)}.get(
        part.split("_")[0], ()
    )
    is_target = np.array([nm in target for nm in names])
    out = {}
    for rule, f in fire.items():
        out[f"{rule}/false_alarm"] = bool((f & ~is_target).any())
        out[f"{rule}/n_false"] = int((f & ~is_target).sum())
        if planted:
            out[f"{rule}/detected"] = bool((f & is_target).any())
    return out


def run_cell(args: tuple) -> tuple:
    scen, si, n, n_seeds = args
    flags: dict[str, list] = {}
    for r in range(n_seeds):
        rng = np.random.default_rng(cell_seed(BASE_SEED, si, n, r))
        for k, v in one_audit(rng, n, SCENARIOS[scen]).items():
            flags.setdefault(k, []).append(v)
    cell = {}
    for k, v in flags.items():
        if k.endswith("/n_false"):
            cell[k.replace("n_false", "mean_false")] = float(np.mean(v))
        else:
            cell[k] = rate_cell(v)
    return scen, n, cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="40 seeds, for a smoke run")
    args = ap.parse_args()
    n_seeds = 40 if args.quick else args.seeds
    jobs = [(s, si, n, n_seeds) for si, s in enumerate(SCENARIOS) for n in NS]
    t0 = time.time()
    with Pool(N_PROC) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    cells: dict = {}
    for scen, n, cell in rows:
        cells.setdefault(scen, {})[str(n)] = cell
    out = {
        "meta": meta({"n_seeds": n_seeds, "base_seed": BASE_SEED, "seconds": time.time() - t0}),
        "design": {
            "ns": NS,
            "n_tests": 2 + 2 * len(COLUMNS),
            "columns": COLUMNS,
            "scenarios": {k: list(v) if v else None for k, v in SCENARIOS.items()},
            "alpha": ALPHA,
        },
        "cells": cells,
    }
    name = "audit_familywise_quick.json" if args.quick else "audit_familywise.json"
    print(write_json(name, out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
