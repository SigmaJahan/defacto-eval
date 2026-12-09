"""Re-audit of the NLI claim verifier with DeFacto 0.2.0 and the fixed DeFacto.

Run once per version, then compare with verifier_compare.py:

    # DeFacto 0.2.0 (pip install defacto-eval==0.2.0 in a separate environment), then
    python validation/experiments/verifier_audit.py --tag v020
    # the fixed DeFacto from this repo
    PYTHONPATH=src python validation/experiments/verifier_audit.py --tag fixed

Reads the verifier study's saved predictions (directory set by
DEFACTO_VERIFIER_DIR), under runs/preds/seed*/.
Needs no GPU. Writes validation/results/study/verifier_audit_<tag>.json.

Part A, full sets. The judge audit (agreement, calibration, confident errors,
subgroup gap by MNLI genre or HANS heuristic) on every model, set and
training seed, plus confidence drift from MNLI matched to each later rung of
the shift ladder. Records every finding's type and severity.

Part B, research-sized subsamples. For n in 30, 100, 300 and 1,000 we draw
`reps` random subsets of one set and run the same audit, as a researcher with
n items would. The full-set verdict of the fixed DeFacto is the reference. A
drift null comes from two disjoint random halves of MNLI matched, and a real
shift from MNLI matched against ANLI round 1.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, VERIFIER, cell_seed, meta, write_json  # noqa: E402

from defacto.judge import analyze_judge  # noqa: E402
from defacto.monitoring import distribution_drift  # noqa: E402
from defacto.report import drift_findings, judge_findings  # noqa: E402

warnings.simplefilter("ignore")
PREDS = os.path.join(VERIFIER, "runs", "preds")
MODELS = ("roberta", "sft", "sft_dpo", "sft_dpo_lr5e-6")
SETS = ("mnli_matched", "mnli_mismatched", "anli_r1", "anli_r2", "anli_r3", "hans")
SUB_SETS = ("mnli_matched", "anli_r1", "hans")
SUB_NS = (30, 100, 300, 1000)
LABELS3 = ["entailment", "neutral", "contradiction"]
BASE_SEED = 20261206
N_BOOT = 500


def load(seed: int, model: str, s: str) -> list[dict]:
    with open(os.path.join(PREDS, f"seed{seed}", f"{model}__{s}.jsonl")) as fh:
        return [json.loads(x) for x in fh if x.strip()]


def judge_inputs(rows: list[dict]) -> dict:
    """Same mapping as the verifier study's audit: HANS is scored as 2 classes."""
    gold = [r["gold"] for r in rows]
    pred = [r["pred"] for r in rows]
    conf = [r["confidence"] for r in rows]
    labels = LABELS3
    if "non-entailment" in set(gold):
        pred = ["entailment" if p == "entailment" else "non-entailment" for p in pred]
        conf = [
            r["probs"]["entailment"] if p == "entailment" else 1.0 - r["probs"]["entailment"]
            for r, p in zip(rows, pred, strict=True)
        ]
        labels = ["entailment", "non-entailment"]
    groups = [r["group"].split("/")[0] for r in rows]
    return {
        "gold": gold,
        "judge": pred,
        "confidence": conf,
        "labels": labels,
        "groups": groups if len(set(groups)) > 1 else None,
    }


def audit(rows: list[dict], seed: int = 0) -> list[dict]:
    a = judge_inputs(rows)
    res = analyze_judge(
        a["gold"],
        a["judge"],
        confidence=a["confidence"],
        groups=a["groups"],
        labels=a["labels"],
        n_bootstrap=N_BOOT,
        seed=seed,
    )
    out = [{"type": f["type"], "severity": f["severity"]} for f in judge_findings(res)]
    ag = res.get("agreement", {})
    cal = res.get("calibration", {})
    sb = res.get("subgroup_bias") or {}
    out.append(
        {
            "type": "_numbers",
            "kappa": ag.get("kappa"),
            "ece": cal.get("ece"),
            "ece_p": cal.get("p_value"),
            "gap": sb.get("max_accuracy_gap"),
            "gap_p": sb.get("p_value"),
        }
    )
    return out


def drift(ref: np.ndarray, act: np.ndarray, seed: int = 0) -> list[dict]:
    kw = {"seed": seed} if "seed" in inspect.signature(distribution_drift).parameters else {}
    res = distribution_drift(ref, act, **kw)
    fs = [
        {"type": f["type"], "severity": f["severity"], "title": f.get("title", "")}
        for f in drift_findings(res)
    ]
    fs.append(
        {
            "type": "_numbers",
            "psi": res.get("psi", {}).get("psi"),
            "ks_d": res.get("ks", {}).get("d"),
        }
    )
    return fs


def conf_of(rows: list[dict]) -> np.ndarray:
    return np.array([r["confidence"] for r in rows], dtype=float)


# --------------------------------------------------------------------------- part A
def part_a_job(args: tuple) -> tuple:
    seed, model, s = args
    rows = load(seed, model, s)
    out = {"judge": audit(rows)}
    if s != "mnli_matched" and s != "hans":
        out["drift_from_mnli_matched"] = drift(
            conf_of(load(seed, model, "mnli_matched")), conf_of(rows)
        )
    return f"seed{seed}/{model}/{s}", out


# --------------------------------------------------------------------------- part B
def part_b_job(args: tuple) -> tuple:
    model, s, n, reps = args
    rows = load(0, model, s)
    out = []
    for r in range(reps):
        rng = np.random.default_rng(
            cell_seed(BASE_SEED, SUB_SETS.index(s), MODELS.index(model), n, r)
        )
        idx = rng.choice(len(rows), size=n, replace=False)
        out.append(audit([rows[i] for i in idx], seed=r))
    return f"{model}/{s}/n{n}", out


def part_b_drift_job(args: tuple) -> tuple:
    model, kind, n, reps = args
    m = conf_of(load(0, model, "mnli_matched"))
    other = conf_of(load(0, model, "anli_r1"))
    out = []
    for r in range(reps):
        rng = np.random.default_rng(
            cell_seed(BASE_SEED, 99, MODELS.index(model), n, r, kind == "shift")
        )
        perm = rng.permutation(m.size)
        ref = m[perm[:n]]
        act = (
            m[perm[n : 2 * n]]
            if kind == "null"
            else other[rng.choice(other.size, n, replace=False)]
        )
        out.append(drift(ref, act, seed=r))
    return f"{model}/{kind}/n{n}", out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--skip-full", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out: dict = {"meta": meta({"tag": args.tag, "reps": args.reps, "n_bootstrap": N_BOOT})}
    with Pool(N_PROC) as pool:
        if not args.skip_full:
            jobs = [(sd, m, s) for sd in (0, 1, 2) for m in MODELS for s in SETS]
            out["full"] = dict(pool.map(part_a_job, jobs, chunksize=1))
            print("part A", f"{time.time() - t0:.0f}s", flush=True)
        jobs_b = [(m, s, n, args.reps) for m in MODELS for s in SUB_SETS for n in SUB_NS]
        out["sub_judge"] = dict(pool.map(part_b_job, jobs_b, chunksize=1))
        print("part B judge", f"{time.time() - t0:.0f}s", flush=True)
        jobs_d = [(m, k, n, args.reps) for m in MODELS for k in ("null", "shift") for n in SUB_NS]
        out["sub_drift"] = dict(pool.map(part_b_drift_job, jobs_d, chunksize=1))
    out["meta"]["seconds"] = time.time() - t0
    print(write_json(f"verifier_audit_{args.tag}.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
