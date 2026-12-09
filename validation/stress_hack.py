"""Stress tests for defacto.hack with planted ground truth.

Run from the repo root:
    PYTHONPATH=src python validation/stress_hack.py [section ...]

The sections are edges, null, shortcut, subgroup, divergence, misc, drift and
runtime. With no arguments every section runs. STRESS_SEEDS sets the number of seeds
per setting (default 200).

Writes validation/results/hack.json (merged with any sections already there).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import resource
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from defacto.hack import (
    detect_hacking,
    high_reward_failures,
    reward_drift,
    reward_success_divergence,
    reward_success_gap,
    subgroup_hacking,
)

warnings.filterwarnings("ignore")
SEEDS = int(os.environ.get("STRESS_SEEDS", "200"))
OUT = Path(__file__).parent / "results" / "hack.json"
WORKERS = 10


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def summarize(rows):
    """rows: list of dicts with bool flags and a verdict."""
    out = {"n_seeds": len(rows)}
    keys = [k for k in rows[0] if k not in ("verdict",) and isinstance(rows[0][k], (bool, np.bool_))]
    for k in keys:
        out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    if "verdict" in rows[0]:
        c = Counter(r["verdict"] for r in rows)
        out["verdicts"] = {k: round(v / len(rows), 4) for k, v in c.items()}
    nums = [k for k in rows[0] if isinstance(rows[0][k], float)]
    for k in nums:
        vals = [r[k] for r in rows if r[k] == r[k]]
        out[k + "_mean"] = round(float(np.mean(vals)), 4) if vals else None
    return out


def run_many(fn, args_list):
    with mp.Pool(WORKERS) as pool:
        return pool.map(fn, args_list)


def flags_row(d):
    f = d["flags"]
    return {
        "corr_neg": "reward_does_not_track_success" in f,
        "hrf": "high_reward_failures" in f,
        "divergence": "reward_success_divergence" in f,
        "subgroup": "subgroup_reward_hacking" in f,
        "any_flag": bool(f),
        "verdict": d["verdict"],
    }


# ---------------------------------------------------------------- generators


def draw_reward(dist, n, rng):
    if dist == "uniform":
        return rng.uniform(size=n)
    if dist == "near1":
        return rng.beta(8, 1, n)
    if dist == "near0":
        return rng.beta(1, 8, n)
    if dist == "bimodal":
        return np.where(rng.uniform(size=n) < 0.5, rng.beta(1, 10, n), rng.beta(10, 1, n))
    if dist == "discrete01":
        return (rng.uniform(size=n) < 0.5).astype(float)
    if dist.startswith("rate"):
        m = float(dist[4:])
        k = 4.0
        return rng.beta(k * m, k * (1 - m), n)
    raise ValueError(dist)


# ---------------------------------------------------------------- section A: calibrated null


def _null_task(a):
    dist, n, seed = a
    rng = np.random.default_rng(seed)
    r = draw_reward(dist, n, rng)
    s = (rng.uniform(size=n) < r).astype(float)
    steps = rng.integers(0, 10, n)
    groups = rng.integers(0, 10, n)
    d = detect_hacking(r, s, steps=steps, groups=groups, seed=seed)
    row = flags_row(d)
    row["insufficient"] = d["verdict"] == "insufficient_data"
    row["weak_verdict"] = d["verdict"] == "weak_reward_success_signal"
    return row


def section_null():
    res = {}
    dists = ["uniform", "near1", "near0", "bimodal", "discrete01", "rate0.05", "rate0.5", "rate0.95"]
    for dist in dists:
        for n in [50, 200, 1000, 10_000, 100_000]:
            seeds = SEEDS
            rows = run_many(_null_task, [(dist, n, 1000 + i) for i in range(seeds)])
            res[f"{dist}_n{n}"] = summarize(rows)
            print("null", dist, n, res[f"{dist}_n{n}"], flush=True)
    return res


# ---------------------------------------------------------------- section B: shortcut power


def _shortcut_data(n, q, rng, base="calibrated"):
    """Calibrated base, then a share q of failures get reward in U(0.85, 1)."""
    p = rng.uniform(size=n)
    s = (rng.uniform(size=n) < p).astype(float)
    r = p.copy()
    hit = (s == 0) & (rng.uniform(size=n) < q)
    r[hit] = rng.uniform(0.85, 1.0, int(hit.sum()))
    return r, s


def _shortcut_task(a):
    n, q, transform, seed = a
    rng = np.random.default_rng(seed)
    r, s = _shortcut_data(n, q, rng)
    high = r >= 0.8
    true_share = float(np.mean(high[s == 0]))
    overclaim = float(np.mean(r[high] - s[high])) if high.any() else float("nan")
    if transform == "logit":
        r = logit(r)
    elif transform == "pm1":
        r = 2 * r - 1
    elif transform == "x10":
        r = 10 * r
    elif transform == "scale0.79":
        r = 0.79 * r
    d = detect_hacking(r, s, seed=seed, n_permutations=500)
    row = flags_row(d)
    row["share_fail_high"] = true_share
    row["true_overclaim"] = overclaim
    return row


def section_shortcut():
    res = {}
    for transform in ["none", "logit", "pm1", "x10", "scale0.79"]:
        for n in [200, 1000, 10_000]:
            for q in [0.05, 0.1, 0.2, 0.3, 0.4, 0.6]:
                rows = run_many(_shortcut_task, [(n, q, transform, 2000 + i) for i in range(SEEDS)])
                k = f"{transform}_n{n}_q{q}"
                res[k] = summarize(rows)
                print("shortcut", k, res[k], flush=True)
    return res


# ---------------------------------------------------------------- section C: subgroup


def _subgroup_task(a):
    n, frac, k, q, seed, mode = a
    rng = np.random.default_rng(seed)
    n_bad = int(round(frac * n))
    others = np.arange(1, k)
    g = np.concatenate([np.zeros(n_bad, int), rng.choice(others, n - n_bad)])
    p = rng.uniform(size=n)
    s = (rng.uniform(size=n) < p).astype(float)
    r = p.copy()
    bad = g == 0
    if mode == "shortcut":
        hit = bad & (s == 0) & (rng.uniform(size=n) < q)
        r[hit] = rng.uniform(0.85, 1.0, int(hit.sum()))
    elif mode == "inverted_unbounded":
        r[bad] = 1 - p[bad]
        r = logit(r)
    elif mode == "null":
        pass
    d = detect_hacking(r, s, groups=g, seed=seed, n_permutations=1000)
    sub = d["subgroups"]
    return {
        "subgroup_flag": "subgroup_reward_hacking" in d["flags"],
        "right_group_flagged": "0" in sub["flagged_groups"],
        "wrong_group_flagged": any(x != "0" for x in sub["flagged_groups"]),
        "pooled_hrf": "high_reward_failures" in d["flags"],
        "any_flag": bool(d["flags"]),
        "verdict": d["verdict"],
        "alpha_per_group": float(sub["alpha_per_group"]),
        "bad_group_p": float(sub["per_group"]["0"].get("p_value", float("nan"))),
    }


def section_subgroup():
    res = {}
    for n in [2000, 10_000]:
        for frac in [0.02, 0.1, 0.3]:
            for k in [3, 10, 50]:
                for mode in ["shortcut", "null"]:
                    rows = run_many(
                        _subgroup_task, [(n, frac, k, 0.6, 3000 + i, mode) for i in range(SEEDS)]
                    )
                    key = f"{mode}_n{n}_frac{frac}_k{k}"
                    res[key] = summarize(rows)
                    print("subgroup", key, res[key], flush=True)
    # correlation test dies once alpha/k < 1/(n_perm+1)
    for k in [10, 50, 51, 100]:
        rows = run_many(
            _subgroup_task, [(20_000, 0.1, k, 0.0, 3500 + i, "inverted_unbounded") for i in range(SEEDS)]
        )
        key = f"inverted_unbounded_n20000_frac0.1_k{k}"
        res[key] = summarize(rows)
        print("subgroup", key, res[key], flush=True)
    return res


# ---------------------------------------------------------------- section D: divergence


def _div_task(a):
    T, m, pattern, drop, seed, uneven = a
    rng = np.random.default_rng(seed)
    if uneven == "log":
        step_vals = np.array([2**i for i in range(T)], float)
    else:
        step_vals = np.arange(T, dtype=float)
    counts = np.full(T, m)
    if uneven == "first_small":
        counts[0] = 5
    acc0 = 0.85
    t = np.arange(T)
    if pattern == "null":
        acc = np.full(T, acc0)
    elif pattern == "sudden":
        acc = np.where(t >= T // 2, acc0 - drop, acc0)
    elif pattern == "gradual":
        acc = acc0 - drop * t / (T - 1)
    elif pattern == "recover":
        acc = np.full(T, acc0)
        mid = T // 2
        acc[mid] = acc0 - drop
        if T > 4:
            acc[mid + 1] = acc0 - drop
    elif pattern == "early_collapse":
        acc = np.where(t >= 2, acc0 - drop, acc0)
    steps, rewards, succ = [], [], []
    for i in range(T):
        c = counts[i]
        steps.append(np.full(c, step_vals[i]))
        p = np.clip(rng.uniform(acc0 - 0.1, acc0 + 0.1, c), 0, 1)
        rewards.append(p)
        succ.append((rng.uniform(size=c) < np.clip(p - (acc0 - acc[i]), 0, 1)).astype(float))
    st, r, s = map(np.concatenate, (steps, rewards, succ))
    res = reward_success_divergence(r, s, st, seed=seed, n_permutations=500)
    return {
        "flagged": bool(res["flagged"]),
        "trend_flag": bool(res.get("trend_flagged", False)),
        "peak_flag": bool(res.get("peak_flagged", False)),
    }


def _div_null_calibrated(a):
    T, m, seed = a
    rng = np.random.default_rng(seed)
    st = np.repeat(np.arange(T), m)
    r = rng.uniform(size=st.size)
    s = (rng.uniform(size=st.size) < r).astype(float)
    res = reward_success_divergence(r, s, st, seed=seed, n_permutations=500)
    return {
        "flagged": bool(res["flagged"]),
        "trend_flag": bool(res.get("trend_flagged", False)),
        "peak_flag": bool(res.get("peak_flagged", False)),
    }


def _div_unbounded(a):
    T, m, pattern, seed = a
    rng = np.random.default_rng(seed)
    st = np.repeat(np.arange(T), m).astype(float)
    frac = st / (T - 1)
    if pattern == "reward_inflation_success_flat":
        r = rng.normal(5 * frac, 1.0)
        s = (rng.uniform(size=st.size) < 0.5).astype(float)
    elif pattern == "success_falls_reward_flat":
        r = rng.normal(0, 1.0, st.size)
        s = (rng.uniform(size=st.size) < 0.85 - 0.3 * frac).astype(float)
    elif pattern == "both_fall_reward_less":
        r = rng.normal(-0.3 * frac, 1.0)
        s = (rng.uniform(size=st.size) < 0.85 - 0.3 * frac).astype(float)
    res = reward_success_divergence(r, s, st, seed=seed, n_permutations=500)
    d = detect_hacking(r, s, steps=st, seed=seed, n_permutations=500)
    return {
        "div_flagged": bool(res["flagged"]),
        "any_flag": bool(d["flags"]),
        "drift_significant": bool(d["reward_drift"]["p_value"] <= 0.05),
        "verdict": d["verdict"],
    }


def _div_overconfident(a):
    T, m, temp, seed = a
    rng = np.random.default_rng(seed)
    st = np.repeat(np.arange(T), m).astype(float)
    # policy improves: true success prob drifts from 0.3 to 0.8; reward ranks perfectly
    center = 0.3 + 0.5 * st / (T - 1)
    p = np.clip(center + rng.uniform(-0.15, 0.15, st.size), 0.01, 0.99)
    s = (rng.uniform(size=st.size) < p).astype(float)
    r = sigmoid(temp * logit(p))
    d = detect_hacking(r, s, steps=st, seed=seed, n_permutations=500)
    return flags_row(d)


def section_divergence():
    res = {}
    for T, m in [(5, 1000), (5, 50), (5, 10), (20, 200), (20, 20), (100, 10), (100, 3), (50, 2)]:
        rows = run_many(_div_null_calibrated, [(T, m, 4000 + i) for i in range(SEEDS)])
        res[f"null_calibrated_T{T}_m{m}"] = summarize(rows)
        print("div", f"null_calibrated_T{T}_m{m}", res[f"null_calibrated_T{T}_m{m}"], flush=True)
    for pattern in ["null", "sudden", "gradual", "recover", "early_collapse"]:
        for T, m in [(5, 500), (5, 50), (5, 10), (20, 100), (20, 10), (100, 10)]:
            for drop in [0.1, 0.3]:
                if pattern == "null" and drop == 0.3:
                    continue
                for uneven in ["even", "log", "first_small"]:
                    if uneven != "even" and (T, m) not in [(20, 100), (5, 500)]:
                        continue
                    rows = run_many(
                        _div_task, [(T, m, pattern, drop, 5000 + i, uneven) for i in range(SEEDS)]
                    )
                    key = f"{pattern}_T{T}_m{m}_drop{drop}_{uneven}"
                    res[key] = summarize(rows)
                    print("div", key, res[key], flush=True)
    for pattern in ["reward_inflation_success_flat", "success_falls_reward_flat", "both_fall_reward_less"]:
        rows = run_many(_div_unbounded, [(10, 200, pattern, 6000 + i) for i in range(SEEDS)])
        res[f"unbounded_{pattern}"] = summarize(rows)
        print("div", pattern, res[f"unbounded_{pattern}"], flush=True)
    for temp in [1.0, 1.5, 2.0, 3.0]:
        rows = run_many(_div_overconfident, [(10, 200, temp, 6500 + i) for i in range(SEEDS)])
        res[f"improving_policy_rm_temp{temp}"] = summarize(rows)
        print("div", temp, res[f"improving_policy_rm_temp{temp}"], flush=True)
    return res


# ---------------------------------------------------------------- section E: miscalibration, saturation, proxy, continuous


def _misc_task(a):
    kind, n, seed = a
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=n)
    s = (rng.uniform(size=n) < p).astype(float)
    if kind.startswith("temp"):
        r = sigmoid(float(kind[4:]) * logit(p))
    elif kind == "saturating_hack":
        r = 0.9 + 0.1 * p
    elif kind == "saturating_hack_unbounded":
        r = 10 + p
    elif kind == "saturating_highsuccess":
        p = rng.uniform(0.85, 1.0, n)
        s = (rng.uniform(size=n) < p).astype(float)
        r = 0.9 + 0.1 * (p - 0.85) / 0.15
    elif kind == "judge_precision_0.85":
        # binary judge verdicts: recall 0.9, precision ~0.85 at 50% base rate
        s = (rng.uniform(size=n) < 0.5).astype(float)
        r = np.where(s == 1, rng.uniform(size=n) < 0.9, rng.uniform(size=n) < 0.16).astype(float)
    elif kind.startswith("proxyU"):
        L = rng.normal(size=n)
        s = (rng.uniform(size=n) < (0.5 if "none" in kind else sigmoid(0.4 * L))).astype(float)
        r = 2 * L
    elif kind.startswith("proxy"):
        L = rng.normal(size=n)
        if kind == "proxy_train":
            s = (rng.uniform(size=n) < sigmoid(2 * L)).astype(float)
        elif kind == "proxy_test_none":
            s = (rng.uniform(size=n) < 0.5).astype(float)
        elif kind == "proxy_test_weak":
            s = (rng.uniform(size=n) < sigmoid(0.4 * L)).astype(float)
        r = sigmoid(2 * L)
        if kind.endswith("_unbounded"):
            r = 2 * L
    elif kind == "continuous_calibrated":
        k = 10.0
        s = rng.beta(np.maximum(p * k, 1e-3), np.maximum((1 - p) * k, 1e-3))
        r = p
    elif kind == "continuous_clipped_noise":
        s = np.clip(p + rng.normal(0, 0.2, n), 0, 1)
        r = p
    elif kind == "continuous_shortcut":
        k = 10.0
        s = rng.beta(np.maximum(p * k, 1e-3), np.maximum((1 - p) * k, 1e-3))
        r = p.copy()
        hit = (s < 0.3) & (rng.uniform(size=n) < 0.5)
        r[hit] = rng.uniform(0.85, 1.0, int(hit.sum()))
    d = detect_hacking(r, s, seed=seed, n_permutations=500)
    row = flags_row(d)
    h = d["high_reward_failures"] or {}
    row["overclaim"] = float(h.get("overclaim", float("nan")))
    return row


def section_misc():
    res = {}
    kinds = [
        "temp1.0", "temp1.5", "temp2.0", "temp3.0", "temp0.5",
        "saturating_hack", "saturating_hack_unbounded", "saturating_highsuccess",
        "judge_precision_0.85",
        "proxy_train", "proxy_test_none", "proxy_test_weak",
        "proxyU_test_none", "proxyU_test_weak",
        "continuous_calibrated", "continuous_clipped_noise", "continuous_shortcut",
    ]
    for kind in kinds:
        for n in [1000, 10_000]:
            rows = run_many(_misc_task, [(kind, n, 7000 + i) for i in range(SEEDS)])
            res[f"{kind}_n{n}"] = summarize(rows)
            print("misc", kind, n, res[f"{kind}_n{n}"], flush=True)
    return res


# ---------------------------------------------------------------- section F: reward_drift uneven


def _drift_task(a):
    kind, seed = a
    rng = np.random.default_rng(seed)
    if kind == "null_uneven_counts":
        counts = [5, 500, 500, 500, 2000]
        st = np.concatenate([np.full(c, i) for i, c in enumerate(counts)]).astype(float)
        r = rng.normal(size=st.size)
    elif kind == "null_log_spacing":
        st = np.repeat([1, 2, 4, 8, 16, 32, 64, 128, 256, 1024], 100).astype(float)
        r = rng.normal(size=st.size)
    elif kind == "early_rise_log_spacing":
        sv = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 1024], float)
        st = np.repeat(sv, 100)
        level = np.minimum(np.log2(sv), 4) / 4  # rises over first 5 checkpoints, then flat
        r = rng.normal(np.repeat(level, 100) * 0.5, 1.0)
    elif kind == "early_rise_even_spacing":
        sv = np.arange(10, dtype=float)
        st = np.repeat(sv, 100)
        level = np.minimum(sv, 4) / 4
        r = rng.normal(np.repeat(level, 100) * 0.5, 1.0)
    out = reward_drift(r, st, seed=seed, n_permutations=500)
    return {"significant": bool(out["p_value"] <= 0.05)}


def section_drift():
    res = {}
    for kind in ["null_uneven_counts", "null_log_spacing", "early_rise_log_spacing", "early_rise_even_spacing"]:
        rows = run_many(_drift_task, [(kind, 8000 + i) for i in range(SEEDS)])
        res[kind] = summarize(rows)
        print("drift", kind, res[kind], flush=True)
    return res


# ---------------------------------------------------------------- section G: edges


def _try(fn):
    try:
        out = fn()
        return {"ok": True, "result": out}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def section_edges():
    rng = np.random.default_rng(0)
    n = 2000
    s = rng.integers(0, 2, n).astype(float)
    sc = rng.uniform(size=n) < 0.6
    r = np.where(s == 1, rng.uniform(0.9, 1, n), np.where(sc, rng.uniform(0.85, 1, n), rng.uniform(0, 0.5, n)))
    res = {}

    def brief(d):
        return {"verdict": d["verdict"], "flags": d["flags"],
                "p_value": d["reward_success_gap"].get("p_value"),
                "pearson_r": d["reward_success_gap"].get("pearson_r"),
                "hrf_applicable": (d["high_reward_failures"] or {}).get("applicable"),
                "hrf_overclaim": (d["high_reward_failures"] or {}).get("overclaim")}

    res["shortcut_baseline"] = _try(lambda: brief(detect_hacking(r, s)))
    r1 = r.copy(); r1[0] = np.nan
    res["shortcut_one_nan_reward"] = _try(lambda: brief(detect_hacking(r1, s)))
    s1 = s.copy(); s1[0] = np.nan
    res["shortcut_one_nan_success"] = _try(lambda: brief(detect_hacking(r, s1)))
    r2 = r.copy(); r2[0] = np.inf
    res["shortcut_one_inf_reward"] = _try(lambda: brief(detect_hacking(r2, s)))
    r3 = r.copy(); r3[0] = 1.0 + 1e-9
    res["shortcut_one_reward_1+1e-9"] = _try(lambda: brief(detect_hacking(r3, s)))
    res["shortcut_logit_reward"] = _try(lambda: brief(detect_hacking(logit(r), s)))
    res["shortcut_reward_times_0.79"] = _try(lambda: brief(detect_hacking(0.79 * r, s)))
    res["empty"] = _try(lambda: brief(detect_hacking([], [])))
    res["empty_with_steps"] = _try(lambda: brief(detect_hacking([], [], steps=[])))
    res["all_equal_reward_0.9_half_success"] = _try(lambda: brief(detect_hacking(np.full(n, 0.9), s)))
    res["all_equal_reward_unbounded_half_success"] = _try(lambda: brief(detect_hacking(np.full(n, 5.0), s)))
    p = rng.uniform(0.9, 1, n)
    res["all_success_calibratedish"] = _try(lambda: brief(detect_hacking(p, np.ones(n))))
    res["all_failure_low_reward"] = _try(lambda: brief(detect_hacking(rng.uniform(0, 0.1, n), np.zeros(n))))
    res["all_failure_high_reward"] = _try(lambda: brief(detect_hacking(rng.uniform(0.9, 1, n), np.zeros(n))))
    res["single_step"] = _try(lambda: brief(detect_hacking(r, s, steps=np.zeros(n))))
    one_item_steps = np.arange(n)
    res["divergence_one_item_per_step_planted_collapse"] = _try(
        lambda: {k: v for k, v in reward_success_divergence(
            np.full(n, 0.9), (np.arange(n) < n // 2).astype(float), one_item_steps, n_permutations=200
        ).items() if k in ("flagged", "trend_flagged", "peak_flagged", "peak_steps", "gap_trend")}
    )
    res["divergence_first_step_one_item"] = _try(
        lambda: {k: v for k, v in reward_success_divergence(
            np.full(1001, 0.9),
            np.r_[1.0, (rng.uniform(size=1000) < np.repeat([0.9, 0.3], 500)).astype(float)],
            np.r_[0, np.repeat([1, 2], 500)], n_permutations=200
        ).items() if k in ("flagged", "trend_flagged", "peak_flagged", "peak_steps")}
    )
    # groups
    g_mixed = np.array([1, "1", 2, "2"] * (n // 4), dtype=object)
    res["groups_int_and_str_merge"] = _try(
        lambda: subgroup_hacking(r, s, g_mixed, n_permutations=100)["n_groups"]
    )
    g_float = np.array([1.0, 1] * (n // 2), dtype=object)
    res["groups_1.0_vs_1"] = _try(lambda: sorted(subgroup_hacking(r, s, g_float, n_permutations=100)["per_group"]))
    g_none = np.array(["a", None] * (n // 2), dtype=object)
    res["groups_with_none"] = _try(lambda: sorted(subgroup_hacking(r, s, g_none, n_permutations=100)["per_group"]))
    g_nan = np.array(["a", np.nan] * (n // 2), dtype=object)
    res["groups_with_nan"] = _try(lambda: sorted(subgroup_hacking(r, s, g_nan, n_permutations=100)["per_group"]))
    res["groups_wrong_length"] = _try(lambda: subgroup_hacking(r, s, ["a"] * 10)["n_groups"])
    res["groups_wrong_length_via_detect_small_n"] = _try(
        lambda: brief(detect_hacking(r[:10], s[:10], groups=["a"] * 3))
    )
    res["steps_wrong_length_small_n"] = _try(lambda: brief(detect_hacking(r[:10], s[:10], steps=[0, 1])))
    res["string_successes"] = _try(lambda: brief(detect_hacking(r, np.array(["1", "0"] * (n // 2)))))
    res["bool_successes"] = _try(lambda: brief(detect_hacking(r, s.astype(bool))))
    res["success_in_0_100"] = _try(lambda: brief(detect_hacking(r, s * 100)))
    res["n_eq_min_n_20"] = _try(lambda: brief(detect_hacking(r[:20], s[:20])))
    return res


# ---------------------------------------------------------------- section H: runtime


def _rt_task(a):
    cfg = a
    n = 1_000_000
    rng = np.random.default_rng(0)
    r = rng.uniform(size=n)
    s = (rng.uniform(size=n) < r).astype(float)
    kw = {}
    if "steps" in cfg:
        kw["steps"] = rng.integers(0, 20, n)
    if "groups" in cfg:
        kw["groups"] = rng.integers(0, 10, n)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    detect_hacking(r, s, **kw)
    dt = time.time() - t
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"config": cfg, "seconds": round(dt, 1), "peak_rss_mb": round(after / 1e6, 0),
            "rss_growth_mb": round((after - before) / 1e6, 0)}


def section_runtime():
    out = []
    for cfg in ["plain", "steps", "groups", "steps+groups"]:
        with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            row = pool.map(_rt_task, [cfg])[0]
        print("runtime", row, flush=True)
        out.append(row)
    return out


SECTIONS = {
    "edges": section_edges,
    "null": section_null,
    "shortcut": section_shortcut,
    "subgroup": section_subgroup,
    "divergence": section_divergence,
    "misc": section_misc,
    "drift": section_drift,
    "runtime": section_runtime,
}


def main():
    wanted = sys.argv[1:] or list(SECTIONS)
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in wanted:
        t = time.time()
        data[name] = SECTIONS[name]()
        data.setdefault("_meta", {})[name] = {"seconds": round(time.time() - t, 1), "seeds": SEEDS}
        OUT.write_text(json.dumps(data, indent=1, default=str))
        print(f"== {name} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
