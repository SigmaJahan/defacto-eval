"""Adversarial stress test of defacto.judge and analyze_judge.

Run from the repo root:
    PYTHONPATH=src python validation/stress_judge.py

Writes validation/results/judge.json. Every reference value is computed here
from textbook formulas with NumPy, independently of the library code.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool
from statistics import NormalDist

import numpy as np

from defacto.judge import (
    agreement,
    analyze_judge,
    classification_report,
    cohen_kappa,
    ece,
    fleiss_kappa,
    reliability_curve,
    risk_coverage,
)
from defacto.report.build import judge_findings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Saved predictions and data from the verifier study. Set DEFACTO_VERIFIER_DIR
# when the verifier repository is not next to this one.
VERIFIER = os.environ.get(
    "DEFACTO_VERIFIER_DIR", os.path.join(os.path.dirname(ROOT), "defacto-verifier")
)
PREDS = os.path.join(VERIFIER, "runs", "preds", "seed0")
CHAOS = os.path.join(VERIFIER, "data", "chaosnli", "chaosNLI_mnli_m.jsonl")
OUT = os.path.join(ROOT, "validation", "results", "judge.json")
N_PROC = max(1, (os.cpu_count() or 2) - 1)

# ---------------------------------------------------------------- references


def ref_kappa_table(P):
    P = np.asarray(P, float)
    P = P / P.sum()
    po = np.trace(P)
    pe = P.sum(1) @ P.sum(0)
    return float((po - pe) / (1 - pe))


def ref_kappa(g, j, labels):
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k))
    for a, b in zip(g, j):
        cm[idx[a], idx[b]] += 1
    return ref_kappa_table(cm)


def ref_weighted_kappa(g, j, labels, kind):
    """1 - sum(v*O)/sum(v*E) with disagreement weights v (Cohen 1968)."""
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k))
    for a, b in zip(g, j):
        cm[idx[a], idx[b]] += 1
    O = cm / cm.sum()
    E = np.outer(O.sum(1), O.sum(0))
    d = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]) / (k - 1)
    v = d if kind == "linear" else d**2
    return float(1 - (v * O).sum() / (v * E).sum())


def ref_fleiss(counts):
    counts = np.asarray(counts, float)
    m = counts.sum(1)[0]
    P_i = ((counts**2).sum(1) - m) / (m * (m - 1))
    p_j = counts.sum(0) / counts.sum()
    Pe = (p_j**2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe))


def ref_ece(conf, corr, n_bins=15):
    conf = np.asarray(conf, float)
    corr = np.asarray(corr, float)
    tot = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        sel = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if sel.sum():
            tot += sel.sum() / conf.size * abs(corr[sel].mean() - conf[sel].mean())
    return float(tot)


def ref_f1(g, j, labels):
    out = {}
    for l in labels:
        tp = sum(1 for a, b in zip(g, j) if a == l and b == l)
        fp = sum(1 for a, b in zip(g, j) if a != l and b == l)
        fn = sum(1 for a, b in zip(g, j) if a == l and b != l)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[l] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def ref_aurc(conf, corr):
    """Exact AURC (Geifman et al. 2018): mean selective risk over k=1..n."""
    order = np.argsort(-np.asarray(conf), kind="mergesort")
    err = 1 - np.asarray(corr, float)[order]
    k = np.arange(1, err.size + 1)
    return float(np.mean(np.cumsum(err) / k))


def ref_auroc(conf, corr):
    conf = np.asarray(conf, float)
    corr = np.asarray(corr, bool)
    pos, neg = conf[corr], conf[~corr]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:
        jj = i
        while jj + 1 < sv.size and sv[jj + 1] == sv[i]:
            jj += 1
        ranks[order[i : jj + 1]] = (i + jj) / 2 + 1
        i = jj + 1
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def two_prop_p(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return 2 * (1 - NormalDist().cdf(abs(z)))


def severities(res):
    try:
        return {f["type"]: f["severity"] for f in judge_findings(res)}
    except Exception as e:  # noqa: BLE001
        return {"judge_findings_crashed": f"{type(e).__name__}: {e}"}


def safe(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return x


def load_preds(name):
    with open(os.path.join(PREDS, name + ".jsonl")) as f:
        return [json.loads(l) for l in f]


# ---------------------------------------------------------------- 1. correctness


def sec_correctness():
    rng = np.random.default_rng(1)
    out = {}
    # Random tables, unweighted and weighted.
    diffs = {"unweighted": [], "linear": [], "quadratic": []}
    for _ in range(200):
        k = int(rng.integers(2, 7))
        n = int(rng.integers(20, 400))
        labels = list(range(k))
        g = list(rng.integers(0, k, n))
        j = [x if rng.random() < 0.6 else int(rng.integers(0, k)) for x in g]
        g = [int(x) for x in g]
        if len(set(g) | set(j)) < k:
            continue
        diffs["unweighted"].append(abs(cohen_kappa(g, j) - ref_kappa(g, j, labels)))
        for w in ("linear", "quadratic"):
            diffs[w].append(abs(cohen_kappa(g, j, weights=w) - ref_weighted_kappa(g, j, labels, w)))
    out["random_tables_max_abs_diff"] = {k: max(v) for k, v in diffs.items()}
    out["random_tables_n"] = len(diffs["unweighted"])

    # Fleiss on random count matrices.
    fd = []
    for _ in range(100):
        k, m, n = int(rng.integers(2, 5)), int(rng.integers(2, 8)), int(rng.integers(5, 50))
        ratings = rng.integers(0, k, (n, m))
        counts = np.stack([(ratings == c).sum(1) for c in range(k)], 1)
        fd.append(abs(fleiss_kappa(ratings.tolist(), labels=list(range(k))) - ref_fleiss(counts)))
    out["fleiss_random_max_abs_diff"] = max(fd)

    # ECE and F1 vs reference.
    ed, f1d = [], []
    for _ in range(100):
        n = int(rng.integers(10, 2000))
        conf = rng.uniform(0, 1, n)
        corr = rng.random(n) < conf
        ed.append(abs(ece(conf, corr)["ece"] - ref_ece(conf, corr)))
        g = [int(x) for x in rng.integers(0, 4, n)]
        j = [int(x) for x in rng.integers(0, 4, n)]
        rep = classification_report(g, j)
        rf = ref_f1(g, j, sorted(set(g) | set(j)))
        f1d.append(max(abs(rep["labels"][str(l)]["f1"] - v) for l, v in rf.items()))
    out["ece_max_abs_diff"] = max(ed)
    out["f1_max_abs_diff"] = max(f1d)
    # Confidence exactly on a bin edge (k/15).
    conf_edge = np.array([1 / 15] * 10 + [0.0] * 0)
    corr_edge = np.array([1] * 10)
    out["ece_bin_edge_note"] = {
        "library": ece(conf_edge, corr_edge)["bins"][0:2],
        "comment": "library uses floor(conf*n_bins), i.e. left-closed bins; reference uses right-closed. "
        "Both give the same ECE here because a bin holds one confidence value.",
    }

    # Degenerate inputs.
    deg = {}
    deg["constant_judge_mixed_gold"] = {
        "kappa": cohen_kappa(["a", "b", "a", "b"], ["a"] * 4),
        "expected": 0.0,
    }
    deg["constant_gold_mixed_judge"] = {
        "kappa": cohen_kappa(["a"] * 4, ["a", "b", "a", "b"]),
        "expected": 0.0,
    }
    deg["single_class_both_equal_inferred_labels"] = {
        "kappa": cohen_kappa(["a"] * 10, ["a"] * 10),
        "expected": "undefined (0/0); sklearn returns nan",
    }
    deg["single_class_both_equal_labels_given"] = {
        "kappa": cohen_kappa(["a"] * 10, ["a"] * 10, labels=["a", "b"]),
        "expected": "same as inferred-label case",
    }
    deg["single_class_both_equal_analyze_judge"] = analyze_judge(["a"] * 10, ["a"] * 10, n_bootstrap=50)[
        "agreement"
    ]["kappa"]
    deg["constant_judge_wrong_class"] = {
        "kappa": cohen_kappa(["a"] * 10, ["b"] * 10),
        "expected": "0/0 undefined (po=pe=0 -> kappa 0)",
    }
    # Label present in one array only.
    g = ["a"] * 5 + ["b"] * 5
    j = ["a"] * 4 + ["c"] + ["b"] * 4 + ["c"]
    deg["label_only_in_judge"] = {
        "kappa": cohen_kappa(g, j),
        "ref": ref_kappa(g, j, ["a", "b", "c"]),
        "classification_labels": list(classification_report(g, j)["labels"].keys()),
        "macro_f1": classification_report(g, j)["macro_f1"],
        "macro_f1_over_gold_labels_only": float(np.mean([ref_f1(g, j, ["a", "b", "c"])[l] for l in "ab"])),
    }
    deg["labels_arg_missing_present_label"] = safe(lambda: cohen_kappa(g, j, labels=["a", "b"]))
    # None in gold vs judge.
    gold = ["a", None, "b", "a"]
    judge = ["a", "b", "b", "a"]
    r = analyze_judge(gold, judge, n_bootstrap=50)
    deg["none_in_gold"] = {
        "agreement_n_pairs": r["agreement"]["n_pairs"],
        "agreement_n_abstained": r["agreement"]["n_abstained"],
        "abstention_n_abstained": r["abstention"]["n_abstained"],
        "abstention_accuracy_answered": r["abstention"]["accuracy_answered"],
        "classification_accuracy": r["classification"]["accuracy"],
        "comment": "a None gold is counted as a judge abstention by agreement() and as a wrong answer by abstention_summary()",
    }
    # Mixed types.
    mix = {}
    mix["int_gold_vs_str_judge"] = safe(lambda: cohen_kappa([1, 0, 1, 0], ["1", "0", "1", "0"]))
    mix["int_gold_vs_str_judge_analyze"] = safe(
        lambda: analyze_judge([1, 0, 1, 0], ["1", "0", "1", "0"], n_bootstrap=20)["agreement"]["kappa"]
    )
    mix["bool_gold_vs_int_judge"] = safe(lambda: cohen_kappa([True, False, True, False], [1, 0, 1, 0]))
    mix["float_vs_int"] = safe(lambda: cohen_kappa([1.0, 0.0, 1.0, 0.0], [1, 0, 1, 0]))
    mix["case_Yes_vs_yes"] = safe(lambda: cohen_kappa(["Yes", "No"] * 5, ["yes", "no"] * 5))
    mix["whitespace_yes_vs_yes_"] = safe(lambda: cohen_kappa(["yes", "no"] * 5, ["yes ", "no"] * 5))
    mix["numpy_str_vs_str"] = safe(lambda: cohen_kappa(list(np.array(["a", "b"] * 5)), ["a", "b"] * 5))
    deg["mixed_types"] = mix
    out["degenerate"] = deg

    # Weighted kappa on ordinal string labels: sorted() reorders the scale.
    rng2 = np.random.default_rng(5)
    scale = ["low", "medium", "high"]
    gi = rng2.integers(0, 3, 500)
    ji = np.clip(gi + rng2.choice([-1, 0, 0, 0, 1], 500), 0, 2)
    gs = [scale[i] for i in gi]
    js = [scale[i] for i in ji]
    out["weighted_ordinal_string_labels"] = {
        "library_default_quadratic": cohen_kappa(gs, js, weights="quadratic"),
        "library_default_label_order": sorted(set(gs)),
        "correct_order_quadratic": ref_weighted_kappa(gs, js, scale, "quadratic"),
        "library_with_labels_given": cohen_kappa(gs, js, labels=scale, weights="quadratic"),
        "analyze_judge_exposes_weights": "weights" in analyze_judge.__code__.co_varnames,
    }
    # Missing middle category on a 1-5 scale.
    gi = rng2.integers(1, 6, 500)
    gi = np.where(gi == 3, 2, gi)
    ji = np.clip(gi + rng2.choice([-1, 0, 0, 0, 1], 500), 1, 5)
    ji = np.where(ji == 3, 4, ji)
    g5 = [int(x) for x in gi]
    j5 = [int(x) for x in ji]
    out["weighted_missing_middle_category"] = {
        "inferred_labels": sorted(set(g5) | set(j5)),
        "library_inferred_quadratic": cohen_kappa(g5, j5, weights="quadratic"),
        "reference_1to5_quadratic": ref_weighted_kappa(g5, j5, [1, 2, 3, 4, 5], "quadratic"),
    }

    # Fleiss edge cases.
    fl = {}
    fl["all_raters_same_label"] = safe(lambda: fleiss_kappa([["a", "a"], ["a", "a"]]))
    fl["missing_rating_none"] = safe(lambda: fleiss_kappa([["a", None], ["a", "b"]]))
    fl["ragged_first_row_one_rater"] = safe(lambda: fleiss_kappa([["a"], ["a", "b"]]))
    fl["single_subject"] = safe(lambda: fleiss_kappa([["a", "b", "a"]]))
    out["fleiss_edges"] = fl
    return out


# ---------------------------------------------------------------- 2. CI coverage


def _cov_worker(args):
    P, n, seed, methods, n_boot = args
    rng = np.random.default_rng(seed)
    k = P.shape[0]
    flat = P.ravel() / P.sum()
    cells = rng.choice(k * k, size=n, p=flat)
    g = [int(c // k) for c in cells]
    j = [int(c % k) for c in cells]
    res = {"kappa": None}
    for m in methods:
        a = agreement(g, j, n_bootstrap=n_boot, seed=seed, method=m)
        res["kappa"] = a["kappa"]
        # Kappa is undefined when both raters use one label. That draw has no interval.
        res[m] = (a.get("ci_lower", np.nan), a.get("ci_upper", np.nan))
    return res


def _cluster_worker(args):
    K, m, sd, seed, use_clusters, method, n_boot = args
    rng = np.random.default_rng(seed)
    a_c = 1 / (1 + np.exp(-(math.log(0.8 / 0.2) + sd * rng.standard_normal(K))))
    g, j, cl = [], [], []
    for c in range(K):
        gold = rng.integers(0, 2, m)
        corr = rng.random(m) < a_c[c]
        pred = np.where(corr, gold, 1 - gold)
        g += [int(x) for x in gold]
        j += [int(x) for x in pred]
        cl += [c] * m
    a = agreement(g, j, clusters=cl if use_clusters else None, n_bootstrap=n_boot, seed=seed, method=method)
    return a["kappa"], a["ci_lower"], a["ci_upper"]


def sec_coverage(pool):
    out = {}
    # Planted joint distributions with a known population kappa.
    P_bal = np.full((3, 3), 0.25 / 6) + np.diag([0.75 / 3 - 0.25 / 6] * 3)
    P_bal = P_bal / P_bal.sum()
    prev, sens, spec = 0.1, 0.7, 0.95
    P_imb = np.array([[(1 - prev) * spec, (1 - prev) * (1 - spec)], [prev * (1 - sens), prev * sens]])
    P_hi = np.array([[0.475, 0.025], [0.025, 0.475]])
    P_imb5 = np.array([[0.95 * spec, 0.95 * (1 - spec)], [0.05 * (1 - sens), 0.05 * sens]])
    scen = {
        "balanced_3class": P_bal,
        "imbalanced_binary_prev0.1": P_imb,
        "imbalanced_binary_prev0.05": P_imb5,
        "high_kappa_binary": P_hi,
    }
    for name, P in scen.items():
        true_k = ref_kappa_table(P)
        out[name] = {"true_kappa": true_k}
        for n, reps in ((30, 2000), (100, 2000), (1000, 1000)):
            # "auto" is the library default: the Dirichlet interval without clusters.
            jobs = [(P, n, 10_000 * n + s, ("auto", "bca", "percentile"), 2000) for s in range(reps)]
            rs = pool.map(_cov_worker, jobs, chunksize=4)
            ks = np.array([r["kappa"] for r in rs], dtype=float)
            row = {
                "reps": reps,
                "mean_kappa_hat": float(np.nanmean(ks)),
                "bias": float(np.nanmean(ks) - true_k),
                "undefined": float(np.mean(~np.isfinite(ks))),
            }
            for m in ("auto", "bca", "percentile"):
                lo = np.array([r[m][0] for r in rs], dtype=float)
                hi = np.array([r[m][1] for r in rs], dtype=float)
                cov = float(np.mean((lo <= true_k) & (true_k <= hi)))
                row[m] = {
                    "coverage": cov,
                    "mc_se": math.sqrt(cov * (1 - cov) / reps),
                    "miss_below": float(np.mean(hi < true_k)),
                    "miss_above": float(np.mean(lo > true_k)),
                    "mean_width": float(np.mean(hi - lo)),
                    "n_degenerate_zero_width": int(np.sum(hi - lo == 0)),
                }
            out[name][f"n={n}"] = row
            print(f"  coverage {name} n={n}: auto {row['auto']['coverage']:.3f} bca {row['bca']['coverage']:.3f} pct {row['percentile']['coverage']:.3f}", flush=True)

    # Cluster bootstrap with correlated clusters.
    sd = 1.5
    z = np.random.default_rng(99).standard_normal(4_000_000)
    Ea = float(np.mean(1 / (1 + np.exp(-(math.log(4) + sd * z)))))
    true_k = 2 * Ea - 1  # balanced binary gold, symmetric errors -> pe = 0.5
    cl = {"true_kappa": true_k, "cluster_size": 10, "logit_sd": sd}
    for K in (5, 10, 30, 100):
        reps = 1000
        for use, label in ((False, "iid_bootstrap"), (True, "cluster_bootstrap")):
            for method in ("auto", "bca", "percentile"):
                jobs = [(K, 10, sd, 7_000 * K + s, use, method, 2000) for s in range(reps)]
                rs = np.array(pool.map(_cluster_worker, jobs, chunksize=4))
                cov = float(np.mean((rs[:, 1] <= true_k) & (true_k <= rs[:, 2])))
                cl.setdefault(f"K={K}", {})[f"{label}_{method}"] = {
                    "coverage": cov,
                    "mc_se": math.sqrt(cov * (1 - cov) / reps),
                    "mean_width": float(np.mean(rs[:, 2] - rs[:, 1])),
                    "reps": reps,
                }
                print(f"  cluster K={K} {label} {method}: {cov:.3f}", flush=True)
    out["clustered"] = cl
    return out


# ---------------------------------------------------------------- 3. ECE


def sec_ece():
    out = {}
    rng = np.random.default_rng(3)
    # Calibrated by construction: P(correct | conf) = conf.
    cal = {}
    for n in (30, 100, 300, 1000, 10000):
        reps = 300 if n < 10000 else 100
        vals = []
        for _ in range(reps):
            conf = rng.uniform(1 / 3, 1, n)
            corr = rng.random(n) < conf
            vals.append(ece(conf, corr)["ece"])
        v = np.array(vals)
        cal[f"n={n}"] = {
            "true_ece": 0.0,
            "mean_ece": float(v.mean()),
            "p95_ece": float(np.quantile(v, 0.95)),
            "share_flagged_low_or_worse(>0.05)": float(np.mean(v > 0.05)),
            "share_flagged_medium_or_worse(>0.1)": float(np.mean(v > 0.1)),
            "share_flagged_high(>0.2)": float(np.mean(v > 0.2)),
        }
    out["calibrated_by_construction"] = cal

    # Bin-count sensitivity at n=1000 and n=200, calibrated and miscalibrated (true ECE 0.10).
    bins = {}
    for n in (200, 1000):
        for label, shift in (("calibrated_true0", 0.0), ("overconfident_true0.10", 0.10)):
            row = {}
            for nb in (5, 10, 15, 30, 50, 100):
                vals_w, vals_m = [], []
                for _ in range(200):
                    conf = rng.uniform(0.5, 1, n)
                    corr = rng.random(n) < (conf - shift)
                    vals_w.append(ece(conf, corr, n_bins=nb)["ece"])
                    vals_m.append(ece(conf, corr, n_bins=nb, scheme="equal_mass")["ece"])
                row[f"bins={nb}"] = {"equal_width": float(np.mean(vals_w)), "equal_mass": float(np.mean(vals_m))}
            bins[f"n={n}_{label}"] = row
    out["bin_sensitivity_mean_ece"] = bins

    # Constant-confidence predictors.
    const = {}
    for acc in (0.9, 0.6):
        vals = []
        for _ in range(300):
            corr = rng.random(100) < acc
            vals.append(ece([0.9] * 100, corr)["ece"])
        const[f"conf=0.9_trueacc={acc}"] = {"true_ece": abs(0.9 - acc), "mean_ece": float(np.mean(vals))}
    out["constant_confidence_n100"] = const

    # Warnings: does anything in the output flag an unreliable ECE?
    conf = rng.uniform(1 / 3, 1, 30)
    corr = rng.random(30) < conf
    r = analyze_judge(list(corr.astype(int)), [1] * 30, confidence=conf, n_bootstrap=50)
    out["n30_output_keys"] = sorted(r["calibration"].keys())
    out["n30_nonempty_bins"] = sum(1 for b in r["calibration"]["bins"] if b)
    out["n30_has_warning_or_ci"] = any(
        "warn" in k or "ci" in k for k in r["calibration"].keys()
    )

    # Within-bin inverted confidence: ECE near 0, ranking inverted.
    n = 2000
    conf = np.where(np.arange(n) % 2 == 0, 0.80, 0.86)
    p = np.where(conf == 0.80, 0.95, 0.71)
    vals = []
    for s in range(50):
        rr = np.random.default_rng(s)
        corr = rr.random(n) < p
        res = analyze_judge(list(corr.astype(int)), [1] * n, confidence=conf, ci=False)
        vals.append(
            (
                res["calibration"]["ece"],
                ref_auroc(conf, corr),
                ref_aurc(conf, corr),
                1 - corr.mean(),
                severities(res).get("judge_calibration"),
            )
        )
    v = np.array([x[:4] for x in vals], float)
    out["within_bin_inverted_confidence"] = {
        "mean_ece": float(v[:, 0].mean()),
        "max_ece": float(v[:, 0].max()),
        "mean_auroc_conf_vs_correct(ref)": float(v[:, 1].mean()),
        "mean_aurc(ref)": float(v[:, 2].mean()),
        "mean_error_rate": float(v[:, 3].mean()),
        "calibration_severities": sorted({x[4] for x in vals}),
    }
    # Fully inverted confidence.
    conf = rng.uniform(0.5, 1, 2000)
    corr = rng.random(2000) < (1.5 - conf)
    res = analyze_judge(list(corr.astype(int)), [1] * 2000, confidence=conf, ci=False)
    out["fully_inverted_confidence"] = {
        "ece": res["calibration"]["ece"],
        "auroc(ref)": ref_auroc(conf, corr),
        "severities": severities(res),
    }
    return out


# ---------------------------------------------------------------- 4. risk-coverage


def sec_risk_coverage():
    out = {}
    out["library_has_aurc"] = any("aurc" in k.lower() for k in risk_coverage([0.5], [1]).keys())
    for model in ("sft", "roberta", "sft_dpo"):
        rows = load_preds(f"{model}__mnli_matched")
        conf = np.array([r["confidence"] for r in rows])
        corr = np.array([r["gold"] == r["pred"] for r in rows])
        rc = risk_coverage(conf, corr)
        cov = np.array(rc["coverage"])
        risk = np.array(rc["risk"])
        # AURC from the library's 50-point curve (trapezoid over coverage, ignoring the empty point).
        keep = cov > 0
        trap = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(risk[keep], cov[keep]) / (cov[keep].max() - cov[keep].min()))
        out[model] = {
            "n": int(conf.size),
            "share_conf_ge_0.98": float(np.mean(conf >= 0.98)),
            "distinct_coverage_points": int(np.unique(cov).size),
            "coverage_at_top_threshold_below_1": float(cov[1]),
            "risk_reported_at_zero_coverage": float(risk[0]),
            "n_covered_at_threshold_1.0": int(rc["n_covered"][0]),
            "aurc_ref_exact": ref_aurc(conf, corr),
            "aurc_from_library_curve_trapz": trap,
            "finding_min_risk": [f for f in judge_findings(analyze_judge([r["gold"] for r in rows], [r["pred"] for r in rows], confidence=conf, ci=False)) if f["type"] == "judge_risk_coverage"][0]["metrics"]["min_risk"],
        }
    # Confident-error indices with abstentions.
    gold = ["a", "a", "a", "a"]
    judge = [None, None, "b", "a"]
    res = analyze_judge(gold, judge, confidence=[0.1, 0.1, 0.95, 0.9], ci=False)
    out["confident_error_indices_with_abstentions"] = {
        "reported": res["confident_errors"]["confident_error_indices"],
        "true_row_index": [2],
    }
    return out


# ---------------------------------------------------------------- 5. judge failure modes


def sec_failures():
    out = {}
    rng = np.random.default_rng(11)
    # Prevalence paradox.
    n = 2000
    gold = (rng.random(n) < 0.05).astype(int)
    pred = np.where(gold == 1, (rng.random(n) < 0.2).astype(int), (rng.random(n) < 0.03).astype(int))
    res = analyze_judge(list(gold), list(pred), ci=False)
    out["prevalence_paradox"] = {
        "accuracy": res["classification"]["accuracy"],
        "kappa": res["agreement"]["kappa"],
        "macro_f1": res["classification"]["macro_f1"],
        "minority_recall": res["classification"]["labels"]["1"]["recall"],
        "severities": severities(res),
    }
    # Majority-only judge.
    res = analyze_judge(list(gold), [0] * n, ci=False)
    out["majority_only_judge"] = {
        "accuracy": res["classification"]["accuracy"],
        "kappa": res["agreement"]["kappa"],
        "macro_f1": res["classification"]["macro_f1"],
        "severities": severities(res),
    }
    # Abstention hides all errors.
    gold = rng.integers(0, 3, n)
    corr = rng.random(n) < 0.7
    pred = np.where(corr, gold, (gold + 1) % 3)
    judge = [int(p) if c else None for p, c in zip(pred, corr)]
    res = analyze_judge(list(map(int, gold)), judge, confidence=np.where(corr, 0.9, 0.2), ci=True, n_bootstrap=200)
    out["abstain_on_every_error"] = {
        "abstention_rate": res["abstention"]["abstention_rate"],
        "kappa_reported": res["agreement"]["kappa"],
        "ci": [res["agreement"]["ci_lower"], res["agreement"]["ci_upper"]],
        "accuracy_answered": res["abstention"]["accuracy_answered"],
        "accuracy_counting_abstain_as_wrong(ref)": float(corr.mean()),
        "kappa_if_abstain_scored_as_wrong(ref)": ref_kappa(
            list(map(int, gold)), [int(p) if c else -1 for p, c in zip(pred, corr)], [-1, 0, 1, 2]
        ),
        "severities": severities(res),
    }
    # Abstain on every minority-class item.
    gold = (rng.random(n) < 0.2).astype(int)
    judge = [0 if g_ == 0 else None for g_ in gold]
    res = analyze_judge(list(map(int, gold)), judge, ci=True, n_bootstrap=200)
    out["abstain_on_minority_class"] = {
        "abstention_rate": res["abstention"]["abstention_rate"],
        "kappa_reported": res["agreement"]["kappa"],
        "labels_seen_by_kappa": res["agreement"]["labels"],
        "classification_labels": list(res["classification"]["labels"].keys()),
        "macro_f1": res["classification"]["macro_f1"],
        "severities": severities(res),
    }

    # Planted position bias: group "first" acc 0.85, "second" acc 0.70.
    pb = {}
    for n_per in (50, 100, 1000):
        flags, ps, gaps = [], [], []
        for s in range(200):
            r2 = np.random.default_rng(s)
            gold = r2.integers(0, 2, 2 * n_per)
            acc = np.r_[np.full(n_per, 0.85), np.full(n_per, 0.70)]
            c = r2.random(2 * n_per) < acc
            pred = np.where(c, gold, 1 - gold)
            grp = ["first"] * n_per + ["second"] * n_per
            res = analyze_judge(list(map(int, gold)), list(map(int, pred)), groups=grp, ci=False)
            sb = res["subgroup_bias"]
            gaps.append(sb["max_accuracy_gap"])
            flags.append(severities(res)["judge_bias"])
            ps.append(two_prop_p(int(c[:n_per].sum()), n_per, int(c[n_per:].sum()), n_per))
        pb[f"n_per_group={n_per}"] = {
            "true_gap": 0.15,
            "mean_reported_gap": float(np.mean(gaps)),
            "severity_counts": {k: flags.count(k) for k in sorted(set(flags))},
            "share_ref_two_prop_p<0.05": float(np.mean(np.array(ps) < 0.05)),
        }
    out["planted_position_bias"] = pb
    out["subgroup_output_has_test_or_ci"] = False

    # Null: no group effect, many small groups.
    null = {}
    for G, n_per in ((2, 30), (8, 25), (20, 20), (4, 2000)):
        flags, gaps, minp = [], [], []
        for s in range(300):
            r2 = np.random.default_rng(1000 + s)
            N = G * n_per
            gold = r2.integers(0, 2, N)
            c = r2.random(N) < 0.8
            pred = np.where(c, gold, 1 - gold)
            grp = [f"g{i // n_per}" for i in range(N)]
            res = analyze_judge(list(map(int, gold)), list(map(int, pred)), groups=grp, ci=False)
            gaps.append(res["subgroup_bias"]["max_accuracy_gap"])
            flags.append(severities(res)["judge_bias"])
        null[f"groups={G}_n_per={n_per}"] = {
            "true_gap": 0.0,
            "mean_reported_gap": float(np.mean(gaps)),
            "share_flagged_medium_or_high": float(np.mean([f in ("medium", "high") for f in flags])),
            "share_flagged_high": float(np.mean([f == "high" for f in flags])),
        }
    out["null_no_group_effect"] = null

    # Small but real effect at large n: acc 0.80 vs 0.76, n=5000 per group.
    r2 = np.random.default_rng(4)
    n_per = 5000
    gold = r2.integers(0, 2, 2 * n_per)
    acc = np.r_[np.full(n_per, 0.80), np.full(n_per, 0.76)]
    c = r2.random(2 * n_per) < acc
    pred = np.where(c, gold, 1 - gold)
    res = analyze_judge(list(map(int, gold)), list(map(int, pred)), groups=["a"] * n_per + ["b"] * n_per, ci=False)
    out["small_real_gap_large_n"] = {
        "reported_gap": res["subgroup_bias"]["max_accuracy_gap"],
        "ref_two_prop_p": two_prop_p(int(c[:n_per].sum()), n_per, int(c[n_per:].sum()), n_per),
        "severity": severities(res)["judge_bias"],
    }
    # Singleton group drives the gap.
    gold = [0, 1] * 500 + [0]
    pred = [0, 1] * 450 + [1, 0] * 50 + [1]
    grp = ["main"] * 1000 + ["tiny"]
    res = analyze_judge(gold, pred, groups=grp, ci=False)
    out["singleton_group"] = {
        "per_group": res["subgroup_bias"]["per_group"],
        "max_gap": res["subgroup_bias"]["max_accuracy_gap"],
        "severity": severities(res)["judge_bias"],
    }

    # Real data: HANS, 2-class gold vs 3-class predictions, groups are heuristics.
    hans = {}
    for model in ("sft", "roberta", "sft_dpo"):
        rows = load_preds(f"{model}__hans")
        gold = [r["gold"] for r in rows]
        pred = [r["pred"] for r in rows]
        res = analyze_judge(gold, pred, confidence=[r["confidence"] for r in rows], groups=[r["group"] for r in rows], ci=False)
        mapped = ["entailment" if p == "entailment" else "non-entailment" for p in pred]
        res2 = analyze_judge(gold, mapped, groups=[r["group"] for r in rows], ci=False)
        hans[model] = {
            "labels_used": res["agreement"]["labels"],
            "share_preds_with_label_absent_from_gold": float(np.mean([p not in set(gold) for p in pred])),
            "kappa_raw": res["agreement"]["kappa"],
            "accuracy_raw": res["classification"]["accuracy"],
            "kappa_after_mapping_to_2class": res2["agreement"]["kappa"],
            "accuracy_after_mapping": res2["classification"]["accuracy"],
            "subgroup_gap_after_mapping": res2["subgroup_bias"]["max_accuracy_gap"],
            "per_group_acc_after_mapping": {k: v["accuracy"] for k, v in res2["subgroup_bias"]["per_group"].items()},
            "severities_raw": severities(res),
        }
    out["real_hans_label_mismatch"] = hans

    # Real data: base model (constant 'neutral') on MNLI matched.
    rows = load_preds("base__mnli_matched")
    preds = [r["pred"] for r in rows]
    res = analyze_judge([r["gold"] for r in rows], preds, confidence=[r["confidence"] for r in rows], ci=False)
    out["real_base_constant_mnli"] = {
        "distinct_preds": sorted(set(preds)),
        "kappa": res["agreement"]["kappa"],
        "accuracy": res["classification"]["accuracy"],
        "ece": res["calibration"]["ece"],
        "severities": severities(res),
    }
    return out


# ---------------------------------------------------------------- 6. gold label noise


def sec_gold_noise():
    out = {}
    rng = np.random.default_rng(21)
    n = 3000
    true = rng.integers(0, 3, n)
    noisy = np.where(rng.random(n) < 0.2, (true + rng.integers(1, 3, n)) % 3, true)
    res = analyze_judge(list(map(int, noisy)), list(map(int, true)), ci=False)
    out["perfect_judge_vs_20pct_noisy_gold"] = {
        "kappa": res["agreement"]["kappa"],
        "accuracy": res["classification"]["accuracy"],
        "severities": severities(res),
        "comment": "the judge equals the true labels; every disagreement is a gold error",
        "analyze_judge_accepts_multiple_gold_annotations": False,
    }
    # ChaosNLI vs MNLI gold vs model.
    code = {"e": "entailment", "n": "neutral", "c": "contradiction"}
    chaos = {}
    with open(CHAOS) as f:
        for l in f:
            r = json.loads(l)
            chaos[r["uid"]] = r
    res_out = {}
    old_maj = [chaos[u]["old_label"] for u in chaos]
    new_maj = [chaos[u]["majority_label"] for u in chaos]
    res_out["n_items"] = len(chaos)
    res_out["share_old_gold_ne_chaos100_majority"] = float(np.mean([a != b for a, b in zip(old_maj, new_maj)]))
    # Fleiss over 100 raters: library vs reference.
    ratings = []
    counts = []
    for u, r in chaos.items():
        lc = r["label_counter"]
        row = []
        for c in "enc":
            row += [c] * lc.get(c, 0)
        ratings.append(row)
        counts.append([lc.get(c, 0) for c in "enc"])
    m_sizes = sorted({len(x) for x in ratings})
    res_out["rater_counts_per_item"] = m_sizes[:5]
    full = [i for i, x in enumerate(ratings) if len(x) == 100]
    res_out["fleiss_100raters_library"] = safe(lambda: fleiss_kappa([ratings[i] for i in full]))
    res_out["fleiss_100raters_ref"] = ref_fleiss([counts[i] for i in full])
    res_out["fleiss_all_items_library_ragged"] = safe(lambda: fleiss_kappa(ratings))
    old5 = [chaos[u]["old_labels"] for u in chaos]
    res_out["fleiss_original_5_annotators"] = safe(lambda: fleiss_kappa(old5))
    for model in ("sft", "roberta"):
        rows = {r["id"]: r for r in load_preds(f"{model}__mnli_matched")}
        ids = [u for u in chaos if u in rows]
        pred = [rows[u]["pred"] for u in ids]
        g_old = [code[chaos[u]["old_label"]] for u in ids]
        g_new = [code[chaos[u]["majority_label"]] for u in ids]
        g_file = [rows[u]["gold"] for u in ids]
        ent = np.array([chaos[u]["entropy"] for u in ids])
        corr = np.array([p == g for p, g in zip(pred, g_old)])
        hi = ent >= np.median(ent)
        res_out[model] = {
            "n": len(ids),
            "gold_file_equals_chaos_old_label": float(np.mean([a == b for a, b in zip(g_file, g_old)])),
            "kappa_vs_mnli_gold": cohen_kappa(g_old, pred),
            "kappa_vs_chaos100_majority": cohen_kappa(g_new, pred),
            "acc_vs_mnli_gold": float(corr.mean()),
            "acc_vs_chaos100_majority": float(np.mean([p == g for p, g in zip(pred, g_new)])),
            "acc_high_entropy_half": float(corr[hi].mean()),
            "acc_low_entropy_half": float(corr[~hi].mean()),
        }
    out["chaosnli_mnli_m"] = res_out
    return out


# ---------------------------------------------------------------- 7. edge inputs


def sec_edges():
    out = {}
    out["length_mismatch_gold_judge"] = safe(lambda: analyze_judge([1, 2], [1]))
    out["length_mismatch_confidence"] = safe(lambda: analyze_judge([1, 2], [1, 2], confidence=[0.5]))
    out["length_mismatch_groups"] = safe(lambda: analyze_judge([1, 2], [1, 2], groups=["a"]))
    # NaN confidence.
    rng = np.random.default_rng(2)
    n = 1000
    conf = rng.uniform(0.5, 1, n)
    corr = rng.random(n) < conf - 0.2
    conf_nan = conf.copy()
    conf_nan[: n // 2] = np.nan
    r = safe(lambda: analyze_judge(list(corr.astype(int)), [1] * n, confidence=conf_nan, ci=False))
    if r["ok"]:
        v = r["value"]
        out["nan_confidence_half"] = {
            "raised": False,
            "ece_reported": v["calibration"]["ece"],
            "n_reported": v["calibration"]["n"],
            "ece_ref_on_non_nan": ref_ece(conf[n // 2 :], corr[n // 2 :]),
            "risk_coverage_max_coverage": max(v["risk_coverage"]["coverage"]),
            "confident_errors_n_answered": v["confident_errors"]["n_answered"],
        }
    else:
        out["nan_confidence_half"] = r
    out["confidence_gt_1_analyze"] = safe(lambda: analyze_judge([1, 1], [1, 0], confidence=[1.5, 0.5], ci=False))
    out["confidence_percent_scale_analyze"] = safe(lambda: analyze_judge([1, 1], [1, 0], confidence=[95, 50], ci=False))
    out["ece_standalone_conf_gt_1"] = safe(lambda: ece([1.5, 1.5], [0, 0])["ece"])
    out["ece_standalone_negative_conf"] = safe(lambda: ece([-0.5, -0.5, 0.5], [1, 1, 1]))
    out["risk_coverage_conf_gt_1"] = safe(lambda: risk_coverage([1.5, 0.5], [0, 1], n_thresholds=3))
    out["confidence_none_for_answered"] = safe(
        lambda: analyze_judge([1, 1, 1], [1, 1, 0], confidence=[0.9, None, 0.9], ci=False)["calibration"]["n"]
    )
    # Empty and all-abstained.
    r = safe(lambda: analyze_judge([], []))
    out["empty"] = (
        {"kappa": r["value"]["agreement"]["kappa"], "severities": severities(r["value"])} if r["ok"] else r
    )
    r = safe(lambda: analyze_judge(["a", "b"], [None, None], confidence=[0.5, 0.5]))
    out["all_abstained"] = (
        {"kappa": r["value"]["agreement"]["kappa"], "severities": severities(r["value"])} if r["ok"] else r
    )
    out["cohen_kappa_empty"] = cohen_kappa([], [])
    # Huge label sets.
    big = {}
    for k in (500, 2000, 5000):
        n = 5000
        g = [int(x) for x in rng.integers(0, k, n)]
        j = [x if rng.random() < 0.5 else int(rng.integers(0, k)) for x in g]
        t = time.time()
        cohen_kappa(g, j)
        t1 = time.time() - t
        t = time.time()
        classification_report(g, j)
        t2 = time.time() - t
        big[f"k={k}"] = {
            "cohen_kappa_s": t1,
            "classification_report_s": t2,
            "confusion_matrix_MB": k * k * 8 / 1e6,
            "projected_default_bca_ci_s(2000 boots + 5000 jackknife)": t1 * 7000,
        }
    out["huge_label_sets_n5000"] = big
    return out


# ---------------------------------------------------------------- 8. scale


def sec_scale():
    out = {}
    rng = np.random.default_rng(8)
    full = {}
    for n in (1000, 2000, 4000, 8000):
        g = [int(x) for x in rng.integers(0, 3, n)]
        j = [x if rng.random() < 0.7 else int(rng.integers(0, 3)) for x in g]
        conf = rng.uniform(0.3, 1, n)
        t = time.time()
        analyze_judge(g, j, confidence=conf)
        full[f"n={n}"] = time.time() - t
        print(f"  scale full default n={n}: {full[f'n={n}']:.1f}s", flush=True)
    ns = np.array([1000, 2000, 4000, 8000], float)
    ts = np.array(list(full.values()))
    slope = float(np.polyfit(np.log(ns), np.log(ts), 1)[0])
    out["default_analyze_judge_seconds"] = full
    out["log_log_slope"] = slope
    # Component timings at 100k and 1M.
    from defacto.judge.agreement import _pair_statistic

    for n in (100_000, 1_000_000):
        g = [int(x) for x in rng.integers(0, 3, n)]
        j = [x if rng.random() < 0.7 else int(rng.integers(0, 3)) for x in g]
        conf = rng.uniform(0.3, 1, n)
        t = time.time()
        analyze_judge(g, j, confidence=conf, ci=False)
        t_noci = time.time() - t
        groups = [[(a, b)] for a, b in zip(g, j)]
        stat = _pair_statistic([0, 1, 2], None)
        t = time.time()
        for _ in range(3):
            stat([groups[i] for i in rng.integers(0, n, n)])
        t_boot = (time.time() - t) / 3
        t = time.time()
        for i in range(3):
            stat(groups[:i] + groups[i + 1 :])
        t_jack = (time.time() - t) / 3
        out[f"n={n}"] = {
            "analyze_judge_ci_false_s": t_noci,
            "per_bootstrap_rep_s": t_boot,
            "per_jackknife_rep_s": t_jack,
            "projected_default_bca_s": 2000 * t_boot + n * t_jack,
            "projected_default_bca_hours": (2000 * t_boot + n * t_jack) / 3600,
            "projected_percentile_only_s": 2000 * t_boot,
        }
        print(f"  scale n={n}: {out[f'n={n}']}", flush=True)
    return out


# ---------------------------------------------------------------- main


def main():
    results = {"meta": {"python": sys.version.split()[0], "numpy": np.__version__}}
    t0 = time.time()
    sections = [
        ("correctness", sec_correctness),
        ("ece", sec_ece),
        ("risk_coverage", sec_risk_coverage),
        ("failure_modes", sec_failures),
        ("gold_noise", sec_gold_noise),
        ("edge_inputs", sec_edges),
    ]
    only = set(sys.argv[1:])
    for name, fn in sections:
        if only and name not in only:
            continue
        print(f"[{name}]", flush=True)
        t = time.time()
        try:
            results[name] = fn()
        except Exception:  # noqa: BLE001
            results[name] = {"crashed": traceback.format_exc()}
        results[name + "_seconds"] = time.time() - t
    if not only or "coverage" in only:
        print("[coverage]", flush=True)
        t = time.time()
        with Pool(N_PROC) as pool:
            results["coverage"] = sec_coverage(pool)
        results["coverage_seconds"] = time.time() - t
    if not only or "scale" in only:
        print("[scale]", flush=True)
        results["scale"] = sec_scale()
    results["meta"]["total_seconds"] = time.time() - t0
    prev = {}
    if only and os.path.exists(OUT):
        with open(OUT) as f:
            prev = json.load(f)
    prev.update(jsonable(results))
    with open(OUT, "w") as f:
        json.dump(prev, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
