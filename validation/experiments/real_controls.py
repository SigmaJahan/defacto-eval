"""False alarm rate and detection rate on real verifier predictions, with known controls.

    PYTHONPATH=src python validation/experiments/real_controls.py [--reps 1000]

Reads the saved per-item predictions of the NLI claim verifier (4 models,
3 training seeds) from the verifier study's saved predictions (directory set
by DEFACTO_VERIFIER_DIR), under runs/preds/. Needs no GPU. Writes
validation/results/study/real_controls.json.

Each replicate picks one of the 12 model and seed runs at random, draws n
items, and applies every rule to the same draw, at n of 30, 100, 300 and
1,000. The rules are those of error_rates.py.

Controls with no problem, by construction:
    drift_halves        Confidence on two disjoint random sets of n MNLI
                        matched items.
    subgroup_shuffled   n MNLI matched items with their genre labels
                        shuffled, 5 groups.
    calibration_resampled  Real MNLI matched confidences, with each item
                        counted correct with probability equal to its
                        confidence. Calibrated by construction.

Control close to no problem:
    calibration_recalibrated  Real outcomes, with the confidence recalibrated
                        by isotonic regression fitted on all MNLI matched
                        items outside the draw, refitted for every draw. No
                        real model is exactly calibrated, and isotonic
                        recalibration leaves a small residual that the ECE
                        test detects at large n. The report rule (severity
                        medium or high) measures whether that residual is
                        overstated. Temperature scaling left 9 of the 12
                        runs with held-out ECE 0.025 to 0.078 (p = 0.001),
                        so it is not used. Drawing from one fixed held-out
                        half also inflates the rate, since the draws share
                        one set of outcomes and its sampling noise
                        (ece_null_validity.json).

Controls with a problem documented in the full data:
    drift_anli          Reference n items of MNLI matched, monitoring n
                        items of ANLI round 1.
    drift_mismatched    MNLI matched against mismatched, a genre shift that
                        moves confidence by a KS D of 0.01 to 0.04. Below the
                        0.1 effect floor, so a flag here is a flag on a
                        negligible shift.
    subgroup_hans       n HANS items, 3 heuristic groups, scored as 2 classes.
    subgroup_genres     n MNLI matched items, 5 genres, true gaps 0.015 to 0.067.
    calibration_raw     Raw MNLI matched confidences, true ECE 0.03 to 0.28.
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
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, cell_seed, meta, rate_cell, write_json  # noqa: E402
from verifier_audit import MODELS, judge_inputs, load  # noqa: E402

from defacto.judge import _subgroup_bias  # noqa: E402
from defacto.judge.calibration import ece  # noqa: E402
from defacto.monitoring import ks_two_sample, psi  # noqa: E402
from defacto.report import judge_findings  # noqa: E402

warnings.simplefilter("ignore")
NS = (30, 100, 300, 1000)
SEEDS = (0, 1, 2)
UNITS = [(m, s) for m in MODELS for s in SEEDS]
SCENARIOS = (
    "drift_halves",
    "subgroup_shuffled",
    "calibration_recalibrated",
    "calibration_resampled",
    "drift_anli",
    "drift_mismatched",
    "subgroup_hans",
    "subgroup_genres",
    "calibration_raw",
)
LABELS3 = ["entailment", "neutral", "contradiction"]
BASE_SEED = 20261208
_DATA: dict = {}


def _arrays(rows: list[dict]) -> dict:
    a = judge_inputs(rows)
    correct = np.array([g == j for g, j in zip(a["gold"], a["judge"], strict=True)])
    return {
        "conf": np.array(a["confidence"], dtype=float),
        "correct": correct,
        "groups": np.array(a["groups"]) if a["groups"] is not None else None,
    }


def isotonic(conf_fit: np.ndarray, correct_fit: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Isotonic recalibration fitted on (conf_fit, correct_fit), applied to conf."""
    order = np.argsort(conf_fit, kind="stable")
    x = conf_fit[order]
    y = optimize.isotonic_regression(correct_fit[order].astype(float)).x
    pos = np.clip(np.searchsorted(x, conf, side="right") - 1, 0, x.size - 1)
    return np.clip(y[pos], 1e-6, 1.0)


def data(unit: int) -> dict:
    if unit not in _DATA:
        m, s = UNITS[unit]
        mnli = load(s, m, "mnli_matched")
        _DATA[unit] = {
            "mnli": _arrays(mnli),
            "mismatched": _arrays(load(s, m, "mnli_mismatched")),
            "anli": _arrays(load(s, m, "anli_r1")),
            "hans": _arrays(load(s, m, "hans")),
        }
    return _DATA[unit]


def _drift_rules(ref: np.ndarray, mon: np.ndarray, seed: int) -> dict:
    p = psi(ref, mon, seed=seed)
    k = ks_two_sample(ref, mon, seed=seed)
    return {
        "psi_0.1": p["psi"] >= 0.1,
        "psi_0.25": p["psi"] >= 0.25,
        "ks_scipy": stats.ks_2samp(ref, mon).pvalue < 0.05,
        "psi_test": p["p_value"] <= 0.05,
        "defacto_psi": p["verdict"] in ("moderate_shift", "significant_shift"),
        "defacto_ks": bool(k["significant"]),
        "defacto_ks_flagged": bool(k["flagged"]),
    }


def _calibration_rules(conf: np.ndarray, correct: np.ndarray, seed: int) -> dict:
    e = ece(conf, correct, seed=seed)
    return {
        "ece_0.05": e["ece"] >= 0.05,
        "ece_0.10": e["ece"] >= 0.10,
        "defacto_ece": e["p_value"] <= 0.05,
        "defacto_ece_only": e["p_value_ece"] <= 0.05,
        "report_ece": any(
            f["type"] == "judge_calibration" and f["severity"] in ("medium", "high")
            for f in judge_findings({"calibration": e})
        ),
    }


def _two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if n1 and n2 else 0.0
    if se == 0:
        return 1.0
    return math.erfc(abs(k1 / n1 - k2 / n2) / se / math.sqrt(2))


def _subgroup_rules(correct: np.ndarray, groups: np.ndarray, seed: int) -> dict:
    hit = [int(c) for c in correct]
    res = _subgroup_bias([1] * len(hit), hit, list(groups), seed=seed)
    labs = sorted(set(groups.tolist()))
    ks = [int(correct[groups == g].sum()) for g in labs]
    ns = [int((groups == g).sum()) for g in labs]
    pair = min(
        (
            _two_prop_p(ks[i], ns[i], ks[j], ns[j])
            for i, j in itertools.combinations(range(len(labs)), 2)
        ),
        default=1.0,
    )
    gap = res["max_accuracy_gap"]
    return {
        "gap_0.05": bool(gap >= 0.05),
        "gap_0.10": bool(gap >= 0.10),
        "pairwise_z": pair < 0.05,
        "defacto_gap": res.get("p_value", 1.0) <= 0.05,
    }


def one(scenario: str, n: int, rng: np.random.Generator) -> dict:
    d = data(int(rng.integers(len(UNITS))))
    s = int(rng.integers(2**31))
    mnli = d["mnli"]
    if scenario == "drift_halves":
        idx = rng.choice(mnli["conf"].size, size=2 * n, replace=False)
        return _drift_rules(mnli["conf"][idx[:n]], mnli["conf"][idx[n:]], s)
    if scenario in ("drift_anli", "drift_mismatched"):
        other = d["anli" if scenario == "drift_anli" else "mismatched"]["conf"]
        ref = mnli["conf"][rng.choice(mnli["conf"].size, size=n, replace=False)]
        mon = other[rng.choice(other.size, size=n, replace=False)]
        return _drift_rules(ref, mon, s)
    if scenario in ("subgroup_shuffled", "subgroup_genres", "subgroup_hans"):
        src = d["hans"] if scenario == "subgroup_hans" else mnli
        idx = rng.choice(src["conf"].size, size=n, replace=False)
        groups = src["groups"][idx]
        if scenario == "subgroup_shuffled":
            groups = rng.permutation(groups)
        return _subgroup_rules(src["correct"][idx], groups, s)
    if scenario == "calibration_recalibrated":
        perm = rng.permutation(mnli["conf"].size)
        e, f = perm[:n], perm[n:]
        conf = isotonic(mnli["conf"][f], mnli["correct"][f], mnli["conf"][e])
        return _calibration_rules(conf, mnli["correct"][e], s)
    idx = rng.choice(mnli["conf"].size, size=n, replace=False)
    conf = mnli["conf"][idx]
    if scenario == "calibration_resampled":
        return _calibration_rules(conf, rng.random(n) < conf, s)
    return _calibration_rules(conf, mnli["correct"][idx], s)


def run_cell(args: tuple) -> tuple:
    si, n, reps = args
    scenario = SCENARIOS[si]
    out: dict[str, list] = {}
    for r in range(reps):
        rng = np.random.default_rng(cell_seed(BASE_SEED, si, n, r))
        for k, v in one(scenario, n, rng).items():
            out.setdefault(k, []).append(v)
    return scenario, n, {k: rate_cell(v) for k, v in out.items()}


def full_data() -> dict:
    """Full-data value of the quantity each control is built on, per run."""
    out: dict = {}
    for u, (m, s) in enumerate(UNITS):
        d = data(u)
        row: dict = {}
        # Recalibrated ECE on every item, each half recalibrated by a fit on the other.
        c, y = d["mnli"]["conf"], d["mnli"]["correct"]
        half = np.random.default_rng(BASE_SEED + u).permutation(c.size) < c.size // 2
        rec = np.empty_like(c)
        rec[half] = isotonic(c[~half], y[~half], c[half])
        rec[~half] = isotonic(c[half], y[half], c[~half])
        for name, cc in (("ece_raw", c), ("ece_recalibrated", rec)):
            e = ece(cc, y, seed=0)
            row[name] = e["ece"]
            row[f"{name}_p"] = e["p_value"]
        for name, key in (("ks_anli", "anli"), ("ks_mismatched", "mismatched")):
            k = ks_two_sample(d["mnli"]["conf"], d[key]["conf"], seed=0)
            row[name] = k["d"]
        for name, key in (("gap_hans", "hans"), ("gap_genres", "mnli")):
            g, c = d[key]["groups"], d[key]["correct"]
            accs = [c[g == x].mean() for x in sorted(set(g.tolist()))]
            row[name] = float(max(accs) - min(accs))
        out[f"{m}/seed{s}"] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    jobs = [(si, n, args.reps) for si in range(len(SCENARIOS)) for n in NS]
    with Pool(N_PROC) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    cells: dict = {}
    for scenario, n, rates in rows:
        cells.setdefault(scenario, {})[str(n)] = rates
    out = {
        "meta": meta({"reps": args.reps, "base_seed": BASE_SEED, "seconds": time.time() - t0}),
        "design": {"ns": NS, "units": [f"{m}/seed{s}" for m, s in UNITS], "alpha": 0.05},
        "full_data": full_data(),
        "cells": cells,
    }
    print(write_json("real_controls.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
