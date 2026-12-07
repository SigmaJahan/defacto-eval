"""False alarm rate and detection rate on real verifier predictions, with known controls.

    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/real_controls.py [--reps 1000]

Reads the saved per-item predictions of the NLI claim verifier (4 models,
3 training seeds) in ../defacto-verifier/runs/preds/. Needs no GPU. Writes
validation/results/study/real_controls.json.

Each replicate picks one of the 12 model and seed runs at random, draws n
items, and applies every rule to the same draw, at n of 30, 100, 300 and
1,000. The rules are those of error_rates.py.

Controls with no problem, by construction:
    drift_halves        Confidence on two disjoint random sets of n MNLI
                        matched items.
    subgroup_shuffled   n MNLI matched items with their genre labels
                        shuffled, 5 groups.
    calibration_recalibrated  Isotonic recalibration of the confidence, fitted
                        on one random half of MNLI matched, with n items
                        drawn from the other half. The full-data ECE of that
                        half is recorded. A recalibrated model is close to
                        calibrated, but not exactly. Temperature scaling
                        left 9 of the 12 runs miscalibrated (held-out ECE
                        0.025 to 0.078, p = 0.001), so it is not used.
    calibration_resampled  Real MNLI matched confidences, with each item
                        counted correct with probability equal to its
                        confidence. Calibrated by construction.

Controls with a problem documented in the full data:
    drift_anli          Reference n items of MNLI matched, monitoring n
                        items of ANLI round 1.
    drift_mismatched    MNLI matched against mismatched, a genre shift that
                        moves confidence by a KS D of 0.01 to 0.04. Below the
                        0.1 effect floor, so a flag here is a flag on a
                        negligible shift.
    subgroup_hans       n HANS items, 3 heuristic groups, scored as 2 classes.
    subgroup_genres     n MNLI matched items, 5 genres, true gaps 0.03 to 0.07.
    calibration_raw     Raw MNLI matched confidences, true ECE 0.03 to 0.22.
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


def _recalibrate(rows: list[dict], seed: int) -> dict:
    """Fit isotonic recalibration on one random half and return the other half, recalibrated."""
    a = _arrays(rows)
    idx = np.random.default_rng(seed).permutation(len(rows))
    fit, held = idx[: len(idx) // 2], idx[len(idx) // 2 :]
    order = fit[np.argsort(a["conf"][fit], kind="stable")]
    x = a["conf"][order]
    y = optimize.isotonic_regression(a["correct"][order].astype(float)).x
    pos = np.clip(np.searchsorted(x, a["conf"][held], side="right") - 1, 0, x.size - 1)
    return {"conf": np.clip(y[pos], 1e-6, 1.0), "correct": a["correct"][held]}


def data(unit: int) -> dict:
    if unit not in _DATA:
        m, s = UNITS[unit]
        mnli = load(s, m, "mnli_matched")
        _DATA[unit] = {
            "mnli": _arrays(mnli),
            "mismatched": _arrays(load(s, m, "mnli_mismatched")),
            "anli": _arrays(load(s, m, "anli_r1")),
            "hans": _arrays(load(s, m, "hans")),
            "recalibrated": _recalibrate(mnli, BASE_SEED + unit),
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
        t = d["recalibrated"]
        idx = rng.choice(t["conf"].size, size=n, replace=False)
        return _calibration_rules(t["conf"][idx], t["correct"][idx], s)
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
        for name, arr in (("ece_raw", d["mnli"]), ("ece_recalibrated", d["recalibrated"])):
            e = ece(arr["conf"], arr["correct"], seed=0)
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
