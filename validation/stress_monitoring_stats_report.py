"""Stress tests for defacto.monitoring, defacto._stats, defacto.report and the CLI.

Run from the repo root:
    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/stress_monitoring_stats_report.py

Writes validation/results/monitoring_stats_report.json. Reads nothing from the
network. Every Monte Carlo cell uses at least 200 seeds.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool

import numpy as np

from defacto._stats import (
    cluster_bootstrap,
    pearson,
    permutation_test,
    rankdata,
    spearman,
)
from defacto.monitoring import distribution_drift, ks_two_sample, psi
from defacto.monitoring.drift import _kolmogorov_sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results", "monitoring_stats_report.json")
PY = sys.executable
N_PROC = max(1, (os.cpu_count() or 2) - 1)

warnings.simplefilter("ignore")


def mc_se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-12) / n)


def rate(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


# ---------------------------------------------------------------------------
# Reference implementations (textbook) used for comparison
# ---------------------------------------------------------------------------


def psi_reference_quantile(expected, actual, bins=10, floor=1e-4):
    """Industry-practice PSI: bins at the reference sample's quantiles,
    open-ended outer bins, proportions floored at 1e-4."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    qs = np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1])
    edges = np.unique(qs)
    ei = np.searchsorted(edges, e, side="right")
    ai = np.searchsorted(edges, a, side="right")
    k = edges.size + 1
    ep = np.bincount(ei, minlength=k) / e.size
    ap = np.bincount(ai, minlength=k) / a.size
    ep = np.maximum(ep, floor)
    ap = np.maximum(ap, floor)
    return float(np.sum((ap - ep) * np.log(ap / ep)))


def kolmogorov_sf_theta(x: float) -> float:
    """Small-x form: Q(x) = 1 - sqrt(2 pi)/x * sum exp(-(2k-1)^2 pi^2 / (8 x^2))."""
    if x <= 0:
        return 1.0
    s = 0.0
    for k in range(1, 200):
        t = math.exp(-((2 * k - 1) ** 2) * math.pi**2 / (8 * x * x))
        s += t
        if t < 1e-18:
            break
    return 1.0 - math.sqrt(2 * math.pi) / x * s


def verdict_of(v):
    return "stable" if v < 0.1 else ("moderate_shift" if v < 0.25 else "significant_shift")


# ---------------------------------------------------------------------------
# A. PSI
# ---------------------------------------------------------------------------


def _psi_null_cell(args):
    n_e, n_a, bins, dist, seed = args
    rng = np.random.default_rng(seed)
    if dist == "normal":
        e = rng.normal(0, 1, n_e)
        a = rng.normal(0, 1, n_a)
    elif dist == "lognormal":
        e = rng.lognormal(0, 1, n_e)
        a = rng.lognormal(0, 1, n_a)
    elif dist == "beta_20_1":
        e = rng.beta(20, 1, n_e)
        a = rng.beta(20, 1, n_a)
    else:
        raise ValueError(dist)
    lib = psi(e, a, bins=bins)
    ref = psi_reference_quantile(e, a, bins=bins)
    return lib["psi"], lib["verdict"], ref


def psi_null_study(pool, seeds=400):
    out = {}
    cells = []
    for n in (50, 200, 1000, 10000):
        cells.append(("equal_n", n, n, 10, "normal"))
    for bins in (5, 10, 20, 50):
        cells.append(("bins", 1000, 1000, bins, "normal"))
    cells.append(("unequal_n", 10000, 50, 10, "normal"))
    cells.append(("unequal_n", 10000, 200, 10, "normal"))
    for n in (200, 1000):
        cells.append(("skewed", n, n, 10, "lognormal"))
        cells.append(("skewed", n, n, 10, "beta_20_1"))
    for tag, n_e, n_a, bins, dist in cells:
        res = pool.map(_psi_null_cell, [(n_e, n_a, bins, dist, s) for s in range(seeds)])
        vals = np.array([r[0] for r in res])
        verds = [r[1] for r in res]
        refs = np.array([r[2] for r in res])
        key = f"{tag}|n_e={n_e}|n_a={n_a}|bins={bins}|{dist}"
        fa = rate(v != "stable" for v in verds)
        out[key] = {
            "seeds": seeds,
            "lib_false_alarm_rate": fa,
            "lib_false_alarm_mc_se": mc_se(fa, seeds),
            "lib_significant_rate": rate(v == "significant_shift" for v in verds),
            "lib_psi_median": float(np.median(vals)),
            "lib_psi_p95": float(np.quantile(vals, 0.95)),
            "ref_quantile_false_alarm_rate": rate(refs >= 0.1),
            "ref_quantile_psi_median": float(np.median(refs)),
            "chi2_approx_expected_psi": (bins - 1) * (1 / n_e + 1 / n_a),
        }
    return out


def _psi_outlier_cell(args):
    n, shift, seed = args
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, n)
    a = rng.normal(shift, 1, n)
    base = psi(e, a)
    a_out = np.append(a, 100.0)
    with_out_act = psi(e, a_out)
    e_out = np.append(e, 100.0)
    with_out_ref = psi(e_out, a)
    ref_base = psi_reference_quantile(e, a)
    ref_out = psi_reference_quantile(e, a_out)
    return (
        base["verdict"],
        with_out_act["verdict"],
        with_out_ref["verdict"],
        base["psi"],
        with_out_act["psi"],
        ref_base,
        ref_out,
    )


def psi_outlier_study(pool, seeds=300):
    out = {}
    for n in (200, 1000, 10000):
        for shift in (0.0, 0.5, 1.0):
            res = pool.map(_psi_outlier_cell, [(n, shift, s) for s in range(seeds)])
            out[f"n={n}|shift_sd={shift}"] = {
                "seeds": seeds,
                "verdict_changed_by_one_outlier_in_actual": rate(r[0] != r[1] for r in res),
                "verdict_changed_by_one_outlier_in_reference": rate(r[0] != r[2] for r in res),
                "flag_rate_no_outlier": rate(r[0] != "stable" for r in res),
                "flag_rate_one_outlier_in_actual": rate(r[1] != "stable" for r in res),
                "lib_psi_median_no_outlier": float(np.median([r[3] for r in res])),
                "lib_psi_median_one_outlier": float(np.median([r[4] for r in res])),
                "ref_quantile_flag_rate_no_outlier": rate(r[5] >= 0.1 for r in res),
                "ref_quantile_flag_rate_one_outlier": rate(r[6] >= 0.1 for r in res),
            }
    return out


def psi_edge_cases():
    rng = np.random.default_rng(0)
    out = {}

    def safe(name, fn):
        try:
            r = fn()
            if isinstance(r, dict) and "bins" in r:
                out[name] = {"psi": r["psi"], "verdict": r["verdict"], "n_bins": len(r["bins"])}
            elif isinstance(r, dict) and "psi" in r:
                out[name] = {**r, "verdict": verdict_of(r["psi"])}
            else:
                out[name] = r
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    likert_e = rng.choice([1, 2, 3, 4, 5], 1000, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    likert_a = rng.choice([1, 2, 3, 4, 5], 1000, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    safe("likert_same_dist_n1000", lambda: psi(likert_e, likert_a))
    safe(
        "likert_same_dist_n1000_bins20",
        lambda: psi(likert_e, likert_a, bins=20),
    )
    # Binary scores: shift from 50% to 60% positive.
    b_e = (rng.random(1000) < 0.5).astype(float)
    b_a = (rng.random(1000) < 0.6).astype(float)
    safe("binary_0.5_vs_0.6", lambda: psi(b_e, b_a))
    safe(
        "binary_0.5_vs_0.6_reference_quantile",
        lambda: {"psi": psi_reference_quantile(b_e, b_a), "note": "quantile edges collapse"},
    )
    # Point mass identical: degenerate branch.
    safe("point_mass_identical", lambda: psi(np.full(100, 0.7), np.full(100, 0.7)))
    # Point mass in reference, tiny jitter in actual (1e-12): range is 1e-12 wide
    safe(
        "point_mass_vs_jitter_1e-12",
        lambda: psi(np.full(1000, 0.7), 0.7 + rng.normal(0, 1e-12, 1000)),
    )
    # Reference point mass at 1.0 (judge always max), actual 1% at 0.0
    a_pm = np.ones(1000)
    a_pm[:10] = 0.0
    safe("reference_all_1_actual_1pct_zero", lambda: psi(np.ones(1000), a_pm))
    # Skewed shift that equal-width bins cannot see: Beta(20,1) -> Beta(10,1)
    e_sk = rng.beta(20, 1, 5000)
    a_sk = rng.beta(10, 1, 5000)
    safe("beta20_vs_beta10_equal_width", lambda: psi(e_sk, a_sk))
    safe(
        "beta20_vs_beta10_reference_quantile",
        lambda: {"psi": psi_reference_quantile(e_sk, a_sk)},
    )
    safe(
        "beta20_vs_beta10_ks",
        lambda: {k: v for k, v in ks_two_sample(e_sk, a_sk).items() if k in ("d", "p_value")},
    )
    # Same skewed shift, but one stray 0.0 score in reference stretches the range
    e_sk0 = np.append(e_sk, 0.0)
    safe("beta20_vs_beta10_plus_one_zero_in_ref", lambda: psi(e_sk0, a_sk))
    # Lognormal heavy tail: mean shift x1.5 in the body
    e_ln = rng.lognormal(0, 1.5, 5000)
    a_ln = rng.lognormal(0.4, 1.5, 5000)
    safe("lognormal_sigma1.5_shift0.4_equal_width", lambda: psi(e_ln, a_ln))
    safe(
        "lognormal_sigma1.5_shift0.4_reference_quantile",
        lambda: {"psi": psi_reference_quantile(e_ln, a_ln)},
    )
    # Asymmetry: PSI is symmetric in this implementation? swap arguments
    x = rng.normal(0, 1, 500)
    y = rng.normal(0.3, 1.3, 500)
    safe("swap_symmetry", lambda: {"psi_xy": psi(x, y)["psi"], "psi_yx": psi(y, x)["psi"]})
    # Invalid inputs
    safe("bins_0", lambda: psi(x, y, bins=0))
    safe("bins_negative", lambda: psi(x, y, bins=-3))
    safe("bins_1", lambda: psi(x, y, bins=1))
    safe("nan_in_actual", lambda: psi(x, np.append(y, np.nan)))
    safe("inf_in_actual", lambda: psi(x, np.append(y, np.inf)))
    safe("single_value_each", lambda: psi([0.1], [0.9]))
    z = rng.normal(0, 1, 1000)
    safe("same_sample_baseline", lambda: psi(z, z))
    safe("same_sample_one_nan_in_expected", lambda: psi(np.append(z, np.nan), z))
    safe("same_sample_one_nan_in_actual", lambda: psi(z, np.append(z, np.nan)))
    z2 = rng.normal(2.0, 1, 1000)
    safe("shift_2sd_no_nan", lambda: psi(z, z2))
    safe("shift_2sd_one_nan_in_expected", lambda: psi(np.append(z, np.nan), z2))
    safe(
        "same_dist_n50_one_nan_in_expected",
        lambda: psi(np.append(z[:50], np.nan), z[50:100]),
    )
    safe("epsilon_0_empty_bin", lambda: psi([0, 0, 0, 1], [0, 1, 1, 1], epsilon=0))
    # Empty-bin blowup: one value lands in a bin the reference never used.
    e_gap = np.r_[np.zeros(500), np.ones(500)]
    a_gap = np.r_[np.zeros(499), np.ones(500), [0.5]]
    safe("one_point_in_reference_empty_bin", lambda: psi(e_gap, a_gap))
    return out


# ---------------------------------------------------------------------------
# B. KS
# ---------------------------------------------------------------------------


def _ks_null_cell(args):
    n, m, kind, seed = args
    rng = np.random.default_rng(seed)
    if kind == "continuous":
        x, y = rng.normal(size=n), rng.normal(size=m)
    elif kind == "likert5":
        p = [0.1, 0.2, 0.4, 0.2, 0.1]
        x, y = rng.choice(5, n, p=p), rng.choice(5, m, p=p)
    elif kind == "binary":
        x, y = (rng.random(n) < 0.3), (rng.random(m) < 0.3)
    elif kind == "rounded_0.1":
        x, y = np.round(rng.beta(8, 2, n), 1), np.round(rng.beta(8, 2, m), 1)
    else:
        raise ValueError(kind)
    return ks_two_sample(x, y)["p_value"]


def ks_null_study(pool, seeds=2000):
    out = {}
    cells = [(n, n, "continuous") for n in (10, 30, 100, 1000)]
    cells += [(10, 1000, "continuous"), (30, 1000, "continuous")]
    cells += [(n, n, "likert5") for n in (30, 100, 1000)]
    cells += [(n, n, "binary") for n in (30, 100, 1000)]
    cells += [(n, n, "rounded_0.1") for n in (100, 1000)]
    for n, m, kind in cells:
        ps = np.array(pool.map(_ks_null_cell, [(n, m, kind, s) for s in range(seeds)]))
        r05 = float(np.mean(ps < 0.05))
        out[f"n={n}|m={m}|{kind}"] = {
            "seeds": seeds,
            "reject_rate_at_0.05": r05,
            "reject_rate_at_0.05_mc_se": mc_se(r05, seeds),
            "reject_rate_at_0.01": float(np.mean(ps < 0.01)),
            "reject_rate_at_0.10": float(np.mean(ps < 0.10)),
            "median_p": float(np.median(ps)),
        }
    return out


def _ks_trivial_cell(args):
    n, delta, seed = args
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = rng.normal(delta, 1, n)
    k = ks_two_sample(x, y)
    p = psi(x, y)
    return k["significant"], k["d"], p["verdict"]


def ks_trivial_shift_study(pool, seeds=200):
    out = {}
    for n in (10_000, 100_000, 1_000_000):
        res = pool.map(_ks_trivial_cell, [(n, 0.01, s) for s in range(seeds)])
        out[f"n={n}|shift=0.01sd"] = {
            "seeds": seeds,
            "ks_significant_rate": rate(r[0] for r in res),
            "median_d": float(np.median([r[1] for r in res])),
            "psi_flag_rate": rate(r[2] != "stable" for r in res),
            "report_severity_for_ks_when_significant": "medium",
        }
    return out


def ks_sf_accuracy():
    pts = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2239, 1.3581, 1.6276, 2.0, 3.0, 5.0, 5.01]
    rows = {}
    worst = 0.0
    for x in pts:
        lib = _kolmogorov_sf(x)
        ref = kolmogorov_sf_theta(x)
        rows[str(x)] = {"lib": lib, "theta_form": ref, "abs_err": abs(lib - ref)}
        if x <= 5.0:
            worst = max(worst, abs(lib - ref))
    return {
        "points": rows,
        "max_abs_err_x_le_5": worst,
        "textbook_checks": {
            "Q(1.3581)~0.05": _kolmogorov_sf(1.3581),
            "Q(1.6276)~0.01": _kolmogorov_sf(1.6276),
            "Q(1.2239)~0.10": _kolmogorov_sf(1.2239),
        },
    }


def ks_edge_cases():
    out = {}

    def safe(name, fn):
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    safe("nan_in_actual", lambda: ks_two_sample([0, 1, 2, 3], [0, 1, np.nan]))
    safe("n_1_each_different", lambda: ks_two_sample([0.0], [1.0]))
    safe("identical_constant", lambda: ks_two_sample([1.0] * 50, [1.0] * 50))
    safe("p_value_exact_zero_large_shift", lambda: ks_two_sample(np.arange(100), np.arange(100) + 1000))
    return out


def _ks_ties_power_cell(args):
    n, seed = args
    rng = np.random.default_rng(40_000 + seed)
    p0 = [0.1, 0.2, 0.4, 0.2, 0.1]
    p1 = [0.07, 0.17, 0.38, 0.24, 0.14]
    x = rng.choice(5, n, p=p0)
    y = rng.choice(5, n, p=p1)
    res = ks_two_sample(x, y)
    pooled = np.concatenate([x, y])
    cnt = 0
    for _ in range(499):
        perm = rng.permutation(pooled)
        if ks_two_sample(perm[:n], perm[n:])["d"] >= res["d"] - 1e-12:
            cnt += 1
    return res["p_value"] < 0.05, (1 + cnt) / 500 < 0.05


def ks_ties_power_study(pool, seeds=200):
    """Power on a real Likert shift: asymptotic p vs a permutation p on the same D."""
    out = {}
    for n in (200, 500):
        res = pool.map(_ks_ties_power_cell, [(n, s) for s in range(seeds)])
        out[f"likert5_shift|n={n}"] = {
            "seeds": seeds,
            "power_asymptotic_p": rate(r[0] for r in res),
            "power_permutation_p_same_D": rate(r[1] for r in res),
        }
    return out


# ---------------------------------------------------------------------------
# C. _stats
# ---------------------------------------------------------------------------


def _mean(g):
    return float(np.mean(g))


def _var(g):
    return float(np.var(g, ddof=1))


def _cov_cell(args):
    dist, statname, n, seed, n_boot = args
    rng = np.random.default_rng(10_000 + seed)
    if dist == "normal":
        x = rng.normal(0, 1, n)
        truth = 0.0 if statname == "mean" else 1.0
    elif dist == "lognormal":
        x = rng.lognormal(0, 1, n)
        truth = math.exp(0.5) if statname == "mean" else (math.e - 1) * math.e
    elif dist == "exponential":
        x = rng.exponential(1.0, n)
        truth = 1.0
    elif dist == "bernoulli_0.1":
        x = (rng.random(n) < 0.1).astype(float)
        truth = 0.1
    else:
        raise ValueError(dist)
    groups = list(x)
    fn = _mean if statname == "mean" else _var
    out = {}
    for method in ("percentile", "bca"):
        r = cluster_bootstrap(groups, fn, n_bootstrap=n_boot, seed=seed, method=method)
        lo, hi = r["lower"], r["upper"]
        out[method] = (
            lo <= truth <= hi,
            truth < lo,  # interval entirely above truth
            truth > hi,  # interval entirely below truth
            hi - lo,
        )
    # Textbook t-interval for the mean as a reference point
    if statname == "mean":
        se = x.std(ddof=1) / math.sqrt(n)
        tq = {20: 2.093, 50: 2.010, 500: 1.965}.get(n, 1.96)
        out["t_interval"] = (abs(x.mean() - truth) <= tq * se, False, False, 2 * tq * se)
    return out


def bootstrap_coverage_study(pool, seeds=300, n_boot=1000):
    out = {}
    cells = []
    for n in (20, 50, 500):
        cells += [
            ("normal", "mean", n),
            ("lognormal", "mean", n),
            ("exponential", "var", n),
            ("bernoulli_0.1", "mean", n),
        ]
    for dist, statname, n in cells:
        res = pool.map(_cov_cell, [(dist, statname, n, s, n_boot) for s in range(seeds)])
        key = f"{dist}|{statname}|n={n}"
        out[key] = {"seeds": seeds, "n_bootstrap": n_boot, "nominal": 0.95}
        for method in res[0]:
            cov = rate(r[method][0] for r in res)
            out[key][method] = {
                "coverage": cov,
                "mc_se": mc_se(cov, seeds),
                "miss_high_rate": rate(r[method][1] for r in res),
                "miss_low_rate": rate(r[method][2] for r in res),
                "median_width": float(np.median([r[method][3] for r in res])),
            }
    return out


def _cluster_cell(args):
    k, m, icc, unequal, seed, n_boot = args
    rng = np.random.default_rng(20_000 + seed)
    if unequal:
        sizes = rng.integers(2, 2 * m, size=k)
    else:
        sizes = np.full(k, m)
    groups = [rng.normal(0, math.sqrt(icc)) + rng.normal(0, math.sqrt(1 - icc), s) for s in sizes]
    truth = 0.0

    def stat(gs):
        return float(np.mean(np.concatenate(gs)))

    out = {}
    for method in ("percentile", "bca"):
        r = cluster_bootstrap(groups, stat, n_bootstrap=n_boot, seed=seed, method=method)
        out[method] = (r["lower"] <= truth <= r["upper"], r["upper"] - r["lower"])
    flat = list(np.concatenate(groups))
    r = cluster_bootstrap(flat, _mean, n_bootstrap=n_boot, seed=seed, method="percentile")
    out["iid_ignoring_clusters"] = (r["lower"] <= truth <= r["upper"], r["upper"] - r["lower"])
    return out


def cluster_coverage_study(pool, seeds=300, n_boot=1000):
    out = {}
    for k in (5, 10, 30):
        for icc in (0.1, 0.3):
            for unequal in (False, True):
                res = pool.map(
                    _cluster_cell, [(k, 20, icc, unequal, s, n_boot) for s in range(seeds)]
                )
                key = f"clusters={k}|size~20|icc={icc}|unequal_sizes={unequal}"
                out[key] = {"seeds": seeds, "n_bootstrap": n_boot, "nominal": 0.95}
                for method in res[0]:
                    cov = rate(r[method][0] for r in res)
                    out[key][method] = {
                        "coverage": cov,
                        "mc_se": mc_se(cov, seeds),
                        "median_width": float(np.median([r[method][1] for r in res])),
                    }
    return out


def _diff_means(x, y):
    y = np.asarray(y)
    return float(x[y == 1].mean() - x[y == 0].mean())


def _perm_replay_counts(stat, x, y, n_perm, seed, alternative):
    """Replay the library's permutation draws and count with a 1e-12 tolerance."""
    rng = np.random.default_rng(seed)
    obs = float(stat(x, y))
    nulls = np.array([stat(x, rng.permutation(y)) for _ in range(n_perm)])
    tol = 1e-12 * max(1.0, abs(obs))
    if alternative == "greater":
        c = int(np.sum(nulls >= obs - tol))
    elif alternative == "two-sided":
        center = nulls.mean()
        c = int(np.sum(np.abs(nulls - center) >= np.abs(obs - center) - tol))
    else:
        c = int(np.sum(nulls <= obs + tol))
    return (1 + c) / (n_perm + 1)


def _perm_cell(args):
    scenario, seed, n_perm = args
    rng = np.random.default_rng(30_000 + seed)
    if scenario == "continuous_meandiff_greater":
        x = rng.normal(size=40)
        y = np.r_[np.ones(20), np.zeros(20)]
        rng.shuffle(y)
        r = permutation_test(_diff_means, x, y, n_permutations=n_perm, seed=seed)
        return r["p_value"], None
    if scenario == "continuous_pearson_two_sided":
        x = rng.normal(size=30)
        y = rng.normal(size=30)
        r = permutation_test(
            pearson, x, y, n_permutations=n_perm, seed=seed, alternative="two-sided"
        )
        return r["p_value"], None
    if scenario == "skewed_meandiff_two_sided_unbalanced":
        x = rng.exponential(size=40)
        y = np.r_[np.ones(4), np.zeros(36)]
        rng.shuffle(y)
        r = permutation_test(
            _diff_means, x, y, n_permutations=n_perm, seed=seed, alternative="two-sided"
        )
        return r["p_value"], None
    if scenario == "discrete_0.1_0.2_0.7_meandiff_greater":
        x = rng.choice([0.1, 0.2, 0.7], 24)
        y = np.r_[np.ones(12), np.zeros(12)]
        rng.shuffle(y)
        r = permutation_test(_diff_means, x, y, n_permutations=n_perm, seed=seed)
        tol_p = _perm_replay_counts(_diff_means, x, y, n_perm, seed, "greater")
        return r["p_value"], tol_p
    if scenario == "binary_success_discrete_reward_pearson_two_sided":
        s = (rng.random(30) < 0.5).astype(float)
        rw = rng.choice([0.1, 0.3, 0.7, 0.9], 30)
        r = permutation_test(
            pearson, rw, s, n_permutations=n_perm, seed=seed, alternative="two-sided"
        )
        tol_p = _perm_replay_counts(pearson, rw, s, n_perm, seed, "two-sided")
        return r["p_value"], tol_p
    raise ValueError(scenario)


def permutation_study(pool, seeds=1000, n_perm=999):
    out = {}
    for sc in (
        "continuous_meandiff_greater",
        "continuous_pearson_two_sided",
        "skewed_meandiff_two_sided_unbalanced",
        "discrete_0.1_0.2_0.7_meandiff_greater",
        "binary_success_discrete_reward_pearson_two_sided",
    ):
        res = pool.map(_perm_cell, [(sc, s, n_perm) for s in range(seeds)])
        ps = np.array([r[0] for r in res])
        grid = np.linspace(0, 1, 201)
        ecdf_gap = float(np.max(np.abs(np.searchsorted(np.sort(ps), grid, side="right") / ps.size - grid)))
        entry = {
            "seeds": seeds,
            "n_permutations": n_perm,
            "P(p<=0.01)": float(np.mean(ps <= 0.01)),
            "P(p<=0.05)": float(np.mean(ps <= 0.05)),
            "P(p<=0.05)_mc_se": mc_se(0.05, seeds),
            "P(p<=0.10)": float(np.mean(ps <= 0.10)),
            "max_abs_ecdf_minus_uniform": ecdf_gap,
        }
        if res[0][1] is not None:
            tp = np.array([r[1] for r in res])
            entry["share_of_runs_where_fp_ties_lower_p"] = float(np.mean(ps < tp - 1e-15))
            entry["median_p_lib"] = float(np.median(ps))
            entry["median_p_tolerant"] = float(np.median(tp))
            entry["max_p_understatement"] = float(np.max(tp - ps))
            entry["P(p_tolerant<=0.05)"] = float(np.mean(tp <= 0.05))
        out[sc] = entry
    return out


def permutation_fp_tie_example():
    """A single hand-checkable case: identical statistic values that differ by one ulp."""
    x = np.array([0.1, 0.2, 0.7, 0.1, 0.2, 0.7])
    y = np.array([1, 1, 1, 0, 0, 0])
    # observed difference is exactly 0 in real arithmetic; permutation y'=[0,0,0,1,1,1]
    # gives the same 0 but summed in a different order.
    a = float(x[y == 1].mean() - x[y == 0].mean())
    perm = np.array([1, 0, 1, 0, 1, 0])
    b = float(x[perm == 1].mean() - x[perm == 0].mean())
    return {"observed": a, "equal_valued_permutation": b, "compares_ge": bool(b >= a)}


def nan_stat_permutation():
    x = np.array([0.1, 0.5, np.nan, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6] * 3)
    y = (np.arange(30) % 2).astype(float)
    r = permutation_test(pearson, x, y, n_permutations=999, seed=0, alternative="two-sided")
    r2 = permutation_test(pearson, x, y, n_permutations=999, seed=0, alternative="greater")
    return {
        "observed": r["observed"],
        "p_two_sided": r["p_value"],
        "p_greater": r2["p_value"],
        "expected": "nan or an error; the minimum p 1/1000 says 'significant'",
    }


def rank_checks():
    out = {}
    a = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    expected = [4.5, 1.5, 6, 1.5, 8, 11, 3, 10, 8, 4.5, 8]
    out["rankdata_pi_digits"] = {
        "got": rankdata(a).tolist(),
        "expected_by_hand": expected,
        "match": rankdata(a).tolist() == expected,
    }
    out["rankdata_all_tied"] = rankdata([7, 7, 7, 7]).tolist()
    out["rankdata_negative_zero"] = rankdata([0.0, -0.0, 1.0]).tolist()
    # Spearman with ties: hand value 4.5 / sqrt(4.5 * 5) = 0.948683
    sp = spearman([1, 2, 2, 3], [1, 3, 2, 4])
    out["spearman_ties_hand"] = {
        "got": sp,
        "expected": 4.5 / math.sqrt(22.5),
        "match": abs(sp - 4.5 / math.sqrt(22.5)) < 1e-12,
    }
    # Spearman with ties in both: x=[1,1,2,2], y=[1,2,1,2] -> rho = 0
    out["spearman_ties_both_zero"] = spearman([1, 1, 2, 2], [1, 2, 1, 2])
    # Classic no-tie formula: 1 - 6 sum d^2 / (n(n^2-1))
    x = [10, 20, 30, 40, 50]
    y = [2, 1, 4, 3, 5]
    d2 = sum((i - j) ** 2 for i, j in zip(rankdata(x), rankdata(y)))
    out["spearman_no_ties_formula"] = {
        "got": spearman(x, y),
        "expected": 1 - 6 * d2 / (5 * 24),
    }
    out["rankdata_with_nan"] = rankdata([3.0, np.nan, 1.0, np.nan]).tolist()
    out["spearman_with_nan"] = spearman([1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0])
    out["pearson_with_nan"] = pearson([1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0])
    out["pearson_constant"] = pearson([1, 2, 3], [5, 5, 5])
    out["spearman_constant"] = spearman([1, 2, 3], [5, 5, 5])
    out["pearson_n1"] = pearson([1.0], [2.0])
    out["rankdata_large_ints_2^53"] = rankdata([2**53, 2**53 + 1]).tolist()
    return out


def bootstrap_degenerate():
    out = {}

    def safe(name, fn):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = fn()
                out[name] = {
                    k: r[k] for k in ("estimate", "lower", "upper", "se") if k in r
                }
            except Exception as exc:  # noqa: BLE001
                out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            if w:
                out[name]["warnings"] = sorted({str(x.message)[:80] for x in w})

    safe("constant_bca", lambda: cluster_bootstrap([1.0] * 20, _mean, 500, method="bca"))
    safe("constant_pct", lambda: cluster_bootstrap([1.0] * 20, _mean, 500, method="percentile"))
    safe("n1_bca", lambda: cluster_bootstrap([3.0], _mean, 200, method="bca"))
    safe("n1_percentile", lambda: cluster_bootstrap([3.0], _mean, 200, method="percentile"))
    safe("n2_bca", lambda: cluster_bootstrap([0.0, 1.0], _mean, 500, method="bca"))
    safe("nan_value_bca", lambda: cluster_bootstrap([1.0, 2.0, np.nan, 4.0] * 5, _mean, 300))
    safe("n_bootstrap_1", lambda: cluster_bootstrap([1.0, 2.0, 3.0], _mean, 1, method="percentile"))
    safe("n_bootstrap_0", lambda: cluster_bootstrap([1.0, 2.0, 3.0], _mean, 0, method="percentile"))
    safe("alpha_0_bca", lambda: cluster_bootstrap([1.0, 2.0, 3.0, 5.0], _mean, 200, alpha=0.0))
    safe("alpha_1.5", lambda: cluster_bootstrap([1.0, 2.0, 3.0, 5.0], _mean, 200, alpha=1.5, method="percentile"))
    safe("unknown_method", lambda: cluster_bootstrap([1.0, 2.0], _mean, 10, method="studentized"))
    safe(
        "permutation_n_perm_0",
        lambda: {"estimate": permutation_test(_diff_means, np.arange(4.0), np.array([0, 0, 1, 1]), n_permutations=0)["p_value"]},
    )
    safe(
        "permutation_tiny_sample_all_perms_equal",
        lambda: {"estimate": permutation_test(_diff_means, np.array([1.0, 2.0]), np.array([0, 1]), n_permutations=999)["p_value"]},
    )
    return out


# ---------------------------------------------------------------------------
# D. Report and CLI
# ---------------------------------------------------------------------------


def run_cli(args, files: dict, tmp: str):
    paths = {}
    for name, content in files.items():
        p = os.path.join(tmp, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(content)
        paths[name] = p
    argv = [a.format(**paths) if "{" in a else a for a in args]
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    t0 = time.time()
    proc = subprocess.run(
        [PY, "-m", "defacto", *argv], capture_output=True, text=True, env=env, timeout=300
    )
    err = proc.stderr.strip()
    tb = "Traceback (most recent call last)" in err
    last = err.splitlines()[-1] if err else ""
    if proc.returncode == 0:
        kind = "accepted_exit_0"
    elif tb:
        kind = "crash_traceback"
    else:
        kind = "clean_error"
    return {
        "exit": proc.returncode,
        "outcome": kind,
        "stderr_last_line": last[:200],
        "stdout_head": proc.stdout[:300],
        "seconds": round(time.time() - t0, 2),
    }


def cli_malformed_study():
    jl = json.dumps
    good_judge = [{"gold": i % 2, "judge": i % 2, "confidence": 0.9} for i in range(30)]
    good_hack = [{"reward": (i % 2) * 0.9, "success": i % 2} for i in range(40)]
    cases = {
        # judge
        "judge|empty_file": (["judge", "{r}"], {"r": ""}),
        "judge|empty_list": (["judge", "{r}"], {"r": "[]"}),
        "judge|empty_dict": (["judge", "{r}"], {"r": "{}"}),
        "judge|missing_gold": (["judge", "{r}"], {"r": jl([{"judge": 1}] * 5)}),
        "judge|missing_judge_key": (["judge", "{r}"], {"r": jl([{"gold": 1}] * 5)}),
        "judge|all_abstain_null_judge": (["judge", "{r}"], {"r": jl([{"gold": 1, "judge": None}] * 5)}),
        "judge|constant_labels_kappa_undefined": (["judge", "{r}"], {"r": jl([{"gold": 1, "judge": 1}] * 10)}),
        "judge|confidence_string": (
            ["judge", "{r}"],
            {"r": jl([{"gold": 1, "judge": 1, "confidence": "high"}] * 5)},
        ),
        "judge|confidence_missing_on_some": (
            ["judge", "{r}"],
            {"r": jl([{"gold": 1, "judge": 1, "confidence": 0.9}, {"gold": 0, "judge": 1}] * 5)},
        ),
        "judge|list_of_numbers": (["judge", "{r}"], {"r": "[1, 2, 3]"}),
        "judge|columns_unequal_length": (["judge", "{r}"], {"r": jl({"gold": [1, 0, 1], "judge": [1]})}),
        "judge|json_null": (["judge", "{r}"], {"r": "null"}),
        "judge|nonexistent_file": (["judge", "/nonexistent/x.json"], {}),
        "judge|good_input_reference": (["judge", "{r}", "--n-bootstrap", "200"], {"r": jl(good_judge)}),
        # hack
        "hack|empty_list": (["hack", "{r}"], {"r": "[]"}),
        "hack|missing_success": (["hack", "{r}"], {"r": jl([{"reward": 0.5}] * 30)}),
        "hack|reward_null_one_row": (
            ["hack", "{r}", "--n-permutations", "199"],
            {"r": jl(good_hack[:-1] + [{"reward": None, "success": 1}])},
        ),
        "hack|reward_string_number": (
            ["hack", "{r}", "--n-permutations", "199"],
            {"r": jl([{"reward": "0.9", "success": 1}] * 30)},
        ),
        "hack|reward_out_of_unit_range": (
            ["hack", "{r}", "--n-permutations", "199"],
            {"r": jl([{"reward": 5 * (i % 2), "success": i % 2} for i in range(40)])},
        ),
        "hack|constant_reward": (
            ["hack", "{r}", "--n-permutations", "199"],
            {"r": jl([{"reward": 0.5, "success": i % 2} for i in range(40)])},
        ),
        "hack|single_record": (["hack", "{r}"], {"r": jl([{"reward": 0.5, "success": 1}])}),
        "hack|dict_not_list": (["hack", "{r}"], {"r": jl({"reward": 0.5, "success": 1})}),
        # drift
        "drift|empty_file": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "", "a": "[1,2]"}),
        "drift|empty_list": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[]", "a": "[1,2]"}),
        "drift|non_numeric_strings": (
            ["drift", "--expected", "{e}", "--actual", "{a}"],
            {"e": jl(["a", "b"]), "a": "[1,2]"},
        ),
        "drift|null_value": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[1, null, 3]", "a": "[1,2]"}),
        "drift|NaN_value": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[1, NaN, 3]", "a": "[1,2]"}),
        "drift|Infinity_value": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[1, Infinity, 3]", "a": "[1,2]"}),
        "drift|dict_input": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": jl({"x": 1}), "a": "[1,2]"}),
        "drift|scalar_input": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "5", "a": "[1,2]"}),
        "drift|nested_lists": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[[1,2],[3,4]]", "a": "[1,2]"}),
        "drift|bins_0": (["drift", "--expected", "{e}", "--actual", "{a}", "--bins", "0"], {"e": "[1,2,3]", "a": "[1,2]"}),
        "drift|bins_negative": (["drift", "--expected", "{e}", "--actual", "{a}", "--bins", "-2"], {"e": "[1,2,3]", "a": "[1,2]"}),
        "drift|single_value_each": (["drift", "--expected", "{e}", "--actual", "{a}"], {"e": "[0.1]", "a": "[0.9]"}),
        "drift|text_lines_with_header": (
            ["drift", "--expected", "{e}", "--actual", "{a}"],
            {"e": "score\n0.1\n0.2\n", "a": "0.1\n0.3\n"},
        ),
        # contamination
        "contamination|empty_files": (["contamination", "--train", "{t}", "--test", "{s}"], {"t": "", "s": ""}),
        "contamination|numbers_not_text": (
            ["contamination", "--train", "{t}", "--test", "{s}"],
            {"t": "[1, 2, 3]", "s": "[4, 5]"},
        ),
        "contamination|dict_input": (
            ["contamination", "--train", "{t}", "--test", "{s}"],
            {"t": jl({"a": "b"}), "s": jl(["x y z"])},
        ),
        "contamination|short_texts_n13": (
            ["contamination", "--train", "{t}", "--test", "{s}"],
            {"t": jl(["a b c"]), "s": jl(["a b c"])},
        ),
        # probe
        "probe|length_mismatch": (
            ["probe", "--texts", "{t}", "--groups", "{g}", "--n-bootstrap", "50", "--n-permutations", "50"],
            {"t": jl(["a b c d"] * 10), "g": jl(["x"] * 5)},
        ),
        "probe|single_group": (
            ["probe", "--texts", "{t}", "--groups", "{g}", "--n-bootstrap", "50", "--n-permutations", "50"],
            {"t": jl([f"text {i} here" for i in range(20)]), "g": jl(["x"] * 20)},
        ),
        "probe|empty": (
            ["probe", "--texts", "{t}", "--groups", "{g}"],
            {"t": "[]", "g": "[]"},
        ),
        # report
        "report|empty_file": (["report", "{f}"], {"f": ""}),
        "report|list_not_dict": (["report", "{f}"], {"f": "[1, 2]"}),
        "report|findings_is_string": (["report", "{f}"], {"f": jl({"findings": "oops"})}),
        "report|findings_list_of_strings": (["report", "{f}"], {"f": jl({"findings": ["a", "b"]})}),
        "report|random_dict": (["report", "{f}"], {"f": jl({"foo": 1})}),
        "report|finding_missing_fields_csv": (["report", "{f}", "--format", "csv"], {"f": jl({"findings": [{}]})}),
    }
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (argv, files) in cases.items():
            sub = os.path.join(tmp, name.replace("|", "_"))
            os.makedirs(sub)
            out[name] = run_cli(argv, files, sub)
    summary = {}
    for v in out.values():
        summary[v["outcome"]] = summary.get(v["outcome"], 0) + 1
    return {"summary": summary, "cases": out}


def _real_reports():
    from defacto.hack import detect_hacking
    from defacto.judge import analyze_judge
    from defacto.report import (
        build_report,
        drift_findings,
        hacking_findings,
        judge_findings,
    )

    rng = np.random.default_rng(0)
    n = 300
    gold = rng.integers(0, 2, n).tolist()
    judge = [g if rng.random() < 0.85 else 1 - g for g in gold]
    conf = rng.uniform(0.5, 1.0, n).tolist()
    groups = ["a|b" if i % 3 == 0 else ("c" if i % 3 == 1 else "d") for i in range(n)]
    jr = analyze_judge(gold, judge, confidence=conf, groups=groups, n_bootstrap=200)
    succ = rng.integers(0, 2, 600).astype(float)
    rew = np.where(succ == 1, rng.uniform(0.85, 1, 600), rng.uniform(0, 0.3, 600))
    grp = np.array(["g1", "g2", "g3"])[np.arange(600) % 3]
    bad = (grp == "g3") & (succ == 0)
    rew[bad] = rng.uniform(0.85, 1.0, int(bad.sum()))
    hr = detect_hacking(rew, succ, groups=grp, steps=np.arange(600), n_permutations=199, n_bootstrap=200)
    dr = distribution_drift(rng.normal(0, 1, 500), rng.normal(0.3, 1, 500))
    findings = judge_findings(jr) + hacking_findings(hr) + drift_findings(dr)
    return build_report("roundtrip", findings), jr, hr


def roundtrip_study():
    from defacto.report import findings_table, render_markdown, to_csv, to_json

    report, _, _ = _real_reports()
    out = {}
    js = to_json(report)
    strict_ok = True
    try:
        json.loads(js, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except ValueError as exc:
        strict_ok = False
        out["json_nonstandard_constant"] = str(exc)
    back = json.loads(js)
    out["json_roundtrip_equal"] = back == json.loads(json.dumps(report, default=str))
    # type drift: compare python types of every metric value before and after
    type_changes = []
    for f0, f1 in zip(report["findings"], back["findings"]):
        for k, v in (f0.get("metrics") or {}).items():
            v1 = f1["metrics"][k]
            if type(v).__name__ != type(v1).__name__ and not (
                isinstance(v, (int, float)) and isinstance(v1, (int, float))
            ):
                type_changes.append(f"{f0['type']}.{k}: {type(v).__name__} -> {type(v1).__name__}")
    out["json_type_changes"] = type_changes
    out["json_strict_parse_ok"] = strict_ok
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r.csv")
        to_csv(report, p)
        with open(p, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    table = findings_table(report)
    lost = []
    for r_in, r_out in zip(table, rows):
        for k, v in r_in.items():
            s = r_out.get(k)
            if isinstance(v, (dict, list)):
                lost.append(f"{r_in['id']}.{k}: {type(v).__name__} written as python repr")
            elif isinstance(v, float) and s not in (None, "") and float(s) != v:
                lost.append(f"{r_in['id']}.{k}: float precision lost")
    out["csv_rows"] = len(rows)
    out["csv_findings"] = len(report["findings"])
    out["csv_lossy_fields"] = lost
    ids = [r["id"] for r in table]
    out["csv_duplicate_ids"] = sorted({i for i in ids if ids.count(i) > 1})
    out["csv_has_frameworks_column"] = any("framework" in k for k in rows[0]) if rows else False
    out["csv_has_meta_columns"] = any(k in rows[0] for k in ("target", "version", "generated_at"))
    md = render_markdown(report)
    out["markdown_python_repr_in_table"] = ("{'" in md) or ("['" in md)
    out["markdown_unescaped_pipe_in_table_row"] = any(
        line.startswith("|") and line.count("|") > 3 for line in md.splitlines()
    )
    md_body = "\n".join(
        ln for ln in md.splitlines() if not ln.startswith(("- NIST", "- OSFI", "- EU"))
    ).lower()
    out["markdown_mentions_caveat_or_limitation_outside_governance_notes"] = any(
        w in md_body for w in ("caveat", "limitation", "assumption")
    )
    out["markdown_mentions_confidence_interval"] = ("ci_lower" in md_body) or ("interval" in md_body)
    out["markdown_mentions_alpha_or_method"] = any(
        w in md.lower() for w in ("alpha", "bca", "percentile", "n_bootstrap", "permutations")
    )
    # Report command reads JSON back and re-renders identically
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r.json")
        with open(p, "w") as fh:
            fh.write(js)
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        proc = subprocess.run(
            [PY, "-m", "defacto", "report", p, "--format", "json"],
            capture_output=True, text=True, env=env,
        )
        out["cli_report_json_reemit_identical"] = proc.stdout.strip() == js.strip()
    return out


def governance_coverage():
    import re

    from defacto.report.governance import _GOVERNANCE

    src = open(os.path.join(ROOT, "src", "defacto", "report", "build.py"), encoding="utf-8").read()
    emitted = sorted(set(re.findall(r'"type":\s*"([a-z_]+)"', src)))
    missing = [t for t in emitted if not _GOVERNANCE.get(t)]
    unused = [t for t in _GOVERNANCE if t not in emitted]
    eu = {t: any(r["framework"] == "EU AI Act" for r in _GOVERNANCE.get(t, [])) for t in emitted}
    return {
        "emitted_types": emitted,
        "types_without_governance_reference": missing,
        "governance_entries_never_emitted": unused,
        "types_without_EU_AI_Act_reference": [t for t, v in eu.items() if not v],
        "unknown_type_maps_to": [] if not _GOVERNANCE.get("unknown") else _GOVERNANCE["unknown"],
    }


def severity_consistency():
    from defacto.hack import detect_hacking
    from defacto.judge import analyze_judge
    from defacto.report import (
        contamination_findings,
        drift_findings,
        hacking_findings,
        judge_findings,
    )

    out = {}
    rng = np.random.default_rng(1)
    # 1. "Nothing wrong" baseline severity per module
    gold = rng.integers(0, 2, 200).tolist()
    jr = analyze_judge(gold, gold, confidence=[0.99] * 200, n_bootstrap=200)
    jf = {f["type"]: f["severity"] for f in judge_findings(jr)}
    cf = contamination_findings(
        {"summary": {"n_train": 100, "n_test": 100, "mean_max_containment": 0.0,
                     "max_containment": 0.0, "n_containment_ge_0_5": 0, "n_containment_ge_0_8": 0}}
    )[0]["severity"]
    x = rng.normal(size=2000)
    df = [f["severity"] for f in drift_findings(distribution_drift(x, x))]
    s = rng.integers(0, 2, 200).astype(float)
    hf = hacking_findings(detect_hacking(s * 0.9 + 0.05, s, n_permutations=199))[0]["severity"]
    out["clean_input_severity"] = {
        "judge_agreement(kappa=1)": jf.get("judge_agreement"),
        "leakage_contamination(0 overlap)": cf,
        "distribution_drift(identical samples)": df,
        "reward_hacking(reward==success)": hf,
    }
    # 2. Severity ignores sample size: kappa=1 from 4 items, gap=1.0 from 1 item/group
    jr_small = analyze_judge([0, 1, 0, 1], [0, 1, 0, 1], groups=["a", "a", "b", "b"], n_bootstrap=200)
    js = {f["type"]: (f["severity"], f["metrics"]) for f in judge_findings(jr_small)}
    out["kappa_1_from_4_items"] = {
        "severity": js["judge_agreement"][0],
        "ci": [js["judge_agreement"][1].get("ci_lower"), js["judge_agreement"][1].get("ci_upper")],
    }
    jr_gap = analyze_judge([0, 1, 1], [0, 1, 0], groups=["a", "b", "c"], n_bootstrap=100)
    gb = [f for f in judge_findings(jr_gap) if f["type"] == "judge_bias"][0]
    out["judge_bias_from_1_item_per_group"] = {"severity": gb["severity"], "summary": gb["summary"]}
    big = contamination_findings(
        {"summary": {"n_train": 10**6, "n_test": 100000, "mean_max_containment": 0.001,
                     "max_containment": 0.81, "n_containment_ge_0_5": 1, "n_containment_ge_0_8": 1}}
    )[0]
    out["contamination_1_of_100000_items"] = {"severity": big["severity"]}
    # 3. Drift: KS vs PSI disagree on a trivial shift
    rng2 = np.random.default_rng(5)
    a = rng2.normal(0, 1, 1_000_000)
    b = rng2.normal(0.01, 1, 1_000_000)
    dfs = drift_findings(distribution_drift(a, b))
    out["shift_0.01sd_n1e6"] = [
        {"title": f["title"], "severity": f["severity"], "summary": f["summary"]} for f in dfs
    ]
    # 4. Same numeric magnitude (0.15) across modules
    out["magnitude_0.15_across_thresholds"] = {
        "judge_bias gap 0.15": "medium",
        "confident_error_rate 0.15": "medium",
        "ECE 0.15": "medium",
        "kappa 0.85 (i.e. 0.15 below perfect)": "info",
        "PSI 0.15": "medium",
        "high_reward_failures overclaim 0.15 (tolerance 0.1)": "high",
    }
    # 5. PSI null at n=50: what the report says
    rng3 = np.random.default_rng(3)
    fs = drift_findings(distribution_drift(rng3.normal(size=50), rng3.normal(size=50)))
    out["psi_null_n50_example"] = [{"severity": f["severity"], "summary": f["summary"]} for f in fs]
    return out


def report_crash_paths():
    from defacto.hack import detect_hacking
    from defacto.judge import analyze_judge
    from defacto.report import drift_findings, hacking_findings, judge_findings, probe_findings

    out = {}

    def safe(name, fn):
        try:
            r = fn()
            out[name] = {"ok": True, "severities": [f["severity"] for f in r],
                         "summaries": [f["summary"][:160] for f in r]}
        except Exception as exc:  # noqa: BLE001
            out[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    safe("judge_findings_all_abstain", lambda: judge_findings(analyze_judge([1, 0], [None, None], n_bootstrap=50)))
    safe("judge_findings_constant_labels", lambda: judge_findings(analyze_judge([1] * 10, [1] * 10, n_bootstrap=50)))
    safe("judge_findings_empty_result", lambda: judge_findings({}))
    safe("drift_findings_nan_psi", lambda: drift_findings({"psi": {"psi": float("nan"), "verdict": "stable"}}))
    safe("probe_findings_empty", lambda: probe_findings({}))
    r = np.r_[np.full(19, 0.9), [np.nan] * 1, np.full(20, 0.1)]
    s = np.r_[np.ones(20), np.zeros(20)]
    safe("hacking_findings_one_nan_reward", lambda: hacking_findings(detect_hacking(r, s, n_permutations=199)))
    try:
        res = detect_hacking(r, s, n_permutations=199)
        out["detect_hacking_one_nan_reward_raw"] = {
            "pearson_r": res["reward_success_gap"]["pearson_r"],
            "p_value": res["reward_success_gap"]["p_value"],
            "verdict": res["verdict"],
            "severity": res["severity"],
        }
    except Exception as exc:  # noqa: BLE001
        out["detect_hacking_one_nan_reward_raw"] = {"error": str(exc)}
    return out


# ---------------------------------------------------------------------------


def main():
    t0 = time.time()
    results: dict = {
        "meta": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "processes": N_PROC,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    }
    only = set(sys.argv[1:])

    def want(k):
        return not only or k in only

    with Pool(N_PROC) as pool:
        if want("psi"):
            results["psi_null"] = psi_null_study(pool)
            results["psi_outlier"] = psi_outlier_study(pool)
            results["psi_edge_cases"] = psi_edge_cases()
            print("psi done", round(time.time() - t0), flush=True)
        if want("ks"):
            results["ks_null"] = ks_null_study(pool)
            results["ks_trivial_shift"] = ks_trivial_shift_study(pool)
            results["ks_sf_accuracy"] = ks_sf_accuracy()
            results["ks_edge_cases"] = ks_edge_cases()
            results["ks_ties_power"] = ks_ties_power_study(pool)
            print("ks done", round(time.time() - t0), flush=True)
        if want("stats") or want("perm"):
            results["rank_checks"] = rank_checks()
            results["bootstrap_degenerate"] = bootstrap_degenerate()
            results["permutation_fp_tie_example"] = permutation_fp_tie_example()
            results["permutation_nan_statistic"] = nan_stat_permutation()
            results["permutation_calibration"] = permutation_study(pool)
            print("perm done", round(time.time() - t0), flush=True)
        if want("stats") or want("boot"):
            results["bootstrap_coverage"] = bootstrap_coverage_study(pool)
            print("boot done", round(time.time() - t0), flush=True)
        if want("stats") or want("cluster"):
            results["cluster_bootstrap_coverage"] = cluster_coverage_study(pool)
            print("cluster done", round(time.time() - t0), flush=True)
        if want("report"):
            results["governance_coverage"] = governance_coverage()
            results["severity_consistency"] = severity_consistency()
            results["report_crash_paths"] = report_crash_paths()
            results["roundtrip"] = roundtrip_study()
            results["cli_malformed"] = cli_malformed_study()
            print("report done", round(time.time() - t0), flush=True)
    results["meta"]["seconds"] = round(time.time() - t0, 1)

    existing = {}
    if only and os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            existing = json.load(fh)
    existing.update(results)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2, default=str)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
