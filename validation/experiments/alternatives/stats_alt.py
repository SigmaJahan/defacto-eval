# ruff: noqa: E402
"""Alternative statistics on the error_rates.py generators: KS against Anderson-Darling and Mann-Whitney for drift, ECE against the mean gap for calibration, max gap against chi-square for subgroups.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/stats_alt.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
from common import cell_seed
from scipy import stats

from defacto.judge import _subgroup_bias
from defacto.judge.calibration import ece
from defacto.monitoring import ks_two_sample

LIK = np.array([-1.5, -0.5, 0.5, 1.5])
B = 500


def perm_p(stat, pooled, n, rng, B=B):
    obs = stat(pooled[:n], pooled[n:])
    k = 0
    for _ in range(B):
        p = rng.permutation(pooled)
        k += stat(p[:n], p[n:]) >= obs - 1e-12
    return (1 + k) / (B + 1)


def _ad(a, b):
    return stats.anderson_ksamp([a, b]).statistic


def mw_p(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided").pvalue


def drift(rng, n, eff, likert, slow):
    ref = rng.normal(size=n)
    mon = rng.normal(loc=eff, size=n)
    if likert:
        ref = np.searchsorted(LIK, ref) + 1.0
        mon = np.searchsorted(LIK, mon) + 1.0
    s = int(rng.integers(2**31))
    out = {
        "ks_perm": ks_two_sample(ref, mon, seed=s)["significant"],
        "mann_whitney": mw_p(ref, mon) < 0.05,
    }
    if likert:
        cats = np.arange(1, 6)
        tab = np.array([[np.sum(ref == c) for c in cats], [np.sum(mon == c) for c in cats]])
        tab = tab[:, tab.sum(0) > 0]
        out["chi2"] = stats.chi2_contingency(tab)[1] < 0.05 if tab.shape[1] > 1 else False
    if slow:
        pooled = np.concatenate([ref, mon])
        out["ad_perm"] = perm_p(_ad, pooled, n, np.random.default_rng(s), B=200) <= 0.05
    return out


def calib(rng, n, eff, shape):
    conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    # "spread": overconfident above the median, underconfident below it.
    spread = conf - eff * np.sign(conf - np.median(conf))
    acc = conf - eff if shape == "uniform" else spread
    y = rng.random(n) < np.clip(acc, 0, 1)
    s = int(rng.integers(2**31))
    e = ece(conf, y, seed=s)
    r = np.random.default_rng(s)
    obs = abs(np.mean(conf - y))
    null = np.abs(np.mean(conf[None, :] - (r.random((1000, n)) < conf), axis=1))
    pm = (1 + np.sum(null >= obs - 1e-12)) / 1001
    return {
        "ece_test": e["p_value"] <= 0.05,
        "mean_gap": pm <= 0.05,
        "ece_or_mean_bonf": min(e["p_value"], pm) <= 0.025,
    }


def chi2_stat(correct, groups, G):
    p = correct.mean()
    if p in (0, 1):
        return 0.0
    st = 0.0
    for g in range(G):
        m = groups == g
        ng = m.sum()
        if ng:
            st += (correct[m].sum() - ng * p) ** 2 / (ng * p * (1 - p))
    return st


def subgroup(rng, n, eff):
    G = 4
    groups = np.arange(n) % G
    acc = np.where(groups == 0, 0.8 - eff, 0.8)
    hit = rng.random(n) < acc
    s = int(rng.integers(2**31))
    res = _subgroup_bias([1] * n, [int(h) for h in hit], list(groups), seed=s)
    r = np.random.default_rng(s)
    obs = chi2_stat(hit, groups, G)
    k = 0
    for _ in range(1000):
        k += chi2_stat(r.permutation(hit), groups, G) >= obs - 1e-12
    return {"max_gap": res["p_value"] <= 0.05, "chi2_perm": (1 + k) / 1001 <= 0.05}


def cell(a):
    fam, n, eff, reps = a
    out = {}
    for rr in range(reps):
        rng = np.random.default_rng(
            cell_seed(4242, zlib.crc32(fam.encode()) % 1000, n, int(eff * 1000), rr)
        )
        if fam == "drift_c":
            f = drift(rng, n, eff, False, n <= 300 and rr < 400)
        elif fam == "drift_l":
            f = drift(rng, n, eff, True, n <= 300 and rr < 400)
        elif fam == "cal_uniform":
            f = calib(rng, n, eff, "uniform")
        elif fam == "cal_spread":
            f = calib(rng, n, eff, "spread")
        else:
            f = subgroup(rng, n, eff)
        for k, v in f.items():
            out.setdefault(k, []).append(bool(v))
    return fam, n, eff, {k: round(100 * np.mean(v), 1) for k, v in out.items()}


if __name__ == "__main__":
    jobs = [
        (fam, n, e, 1000)
        for fam, effs in (
            ("drift_c", (0, 0.2)),
            ("drift_l", (0, 0.2)),
            ("cal_uniform", (0, 0.05)),
            ("cal_spread", (0.05, 0.1)),
            ("subgroup", (0, 0.1, 0.2)),
        )
        for n in (30, 100, 300, 1000)
        for e in effs
    ]
    with Pool(9) as p:
        for fam, n, eff, r in p.imap(cell, jobs):
            print(fam, n, eff, r, flush=True)
