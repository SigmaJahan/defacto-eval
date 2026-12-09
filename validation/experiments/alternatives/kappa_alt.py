# ruff: noqa: E402
"""Cluster jackknife-t against cluster BCa, and jackknife-t against BCa for unclustered small n.

PYTHONPATH=src python validation/experiments/alternatives/kappa_alt.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats
from stress_judge import ref_kappa_table

from defacto.judge import agreement


def kappa_cm(cm):
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = (cm.sum(1) @ cm.sum(0)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def jack_t(cms, alpha=0.05):
    """cms: per-unit confusion matrices. Leave-one-unit-out jackknife with t_{K-1}."""
    tot = cms.sum(0)
    k = kappa_cm(tot)
    K = len(cms)
    loo = np.array([kappa_cm(tot - c) for c in cms])
    loo = loo[np.isfinite(loo)]
    se = math.sqrt((K - 1) / K * np.sum((loo - loo.mean()) ** 2))
    t = stats.t.ppf(1 - alpha / 2, K - 1)
    return k, k - t * se, min(1.0, k + t * se)


def clustered(a):
    K, seed = a
    m = 10
    sd = 1.5
    rng = np.random.default_rng(seed)
    a_c = 1 / (1 + np.exp(-(math.log(4) + sd * rng.standard_normal(K))))
    cms = np.zeros((K, 2, 2))
    g = []
    j = []
    cl = []
    for c in range(K):
        gold = rng.integers(0, 2, m)
        corr = rng.random(m) < a_c[c]
        pred = np.where(corr, gold, 1 - gold)
        for x, y in zip(gold, pred, strict=False):
            cms[c, x, y] += 1
        g += list(gold)
        j += list(pred)
        cl += [c] * m
    jt = jack_t(cms)
    bc = agreement(
        [int(x) for x in g], [int(x) for x in j], clusters=cl, n_bootstrap=1000, seed=seed
    )
    return (
        jt[1:],
        tuple(bc.get("ci_bootstrap", (np.nan, np.nan))),
        (bc.get("ci_lower", np.nan), bc.get("ci_upper", np.nan)),
    )


def iid(a):
    P, n, seed = a
    rng = np.random.default_rng(seed)
    k = P.shape[0]
    cells = rng.choice(k * k, size=n, p=P.ravel() / P.sum())
    cms = np.zeros((n, k, k))
    for i, c in enumerate(cells):
        cms[i, c // k, c % k] = 1
    jt = jack_t(cms)
    bc = agreement(
        [int(c // k) for c in cells],
        [int(c % k) for c in cells],
        n_bootstrap=1000,
        seed=seed,
        method="bca",
    )
    return jt[1:], (bc.get("ci_lower", np.nan), bc.get("ci_upper", np.nan))


if __name__ == "__main__":
    z = np.random.default_rng(99).standard_normal(4_000_000)
    true_cl = 2 * float(np.mean(1 / (1 + np.exp(-(math.log(4) + 1.5 * z))))) - 1
    P_bal = np.full((3, 3), 0.25 / 6) + np.diag([0.75 / 3 - 0.25 / 6] * 3)
    P_bal /= P_bal.sum()
    prev, sens, spec = 0.1, 0.7, 0.95
    P_imb = np.array(
        [[(1 - prev) * spec, (1 - prev) * (1 - spec)], [prev * (1 - sens), prev * sens]]
    )
    P_hi = np.array([[0.475, 0.025], [0.025, 0.475]])
    with Pool(9) as pool:
        for K in (5, 10, 30):
            rs = pool.map(clustered, [(K, 50_000 * K + s) for s in range(1000)])
            for i, name in ((0, "jackknife_t"), (1, "cluster_bca"), (2, "wider_of_both")):
                lo = np.array([r[i][0] for r in rs])
                hi = np.array([r[i][1] for r in rs])
                print(
                    f"clusters K={K} {name}: cov {100 * np.mean((lo <= true_cl) & (true_cl <= hi)):.1f} width {np.mean(hi - lo):.3f}",
                    flush=True,
                )
        for nm, P in (("balanced3", P_bal), ("prev0.1", P_imb), ("kappa0.9", P_hi)):
            tk = ref_kappa_table(P)
            for n in (30, 100):
                rs = pool.map(iid, [(P, n, 60_000 * n + s) for s in range(2000)])
                for i, name in ((0, "jackknife_t"), (1, "bca_with_exact_bound")):
                    lo = np.array([r[i][0] for r in rs])
                    hi = np.array([r[i][1] for r in rs])
                    ok = np.isfinite(lo) & np.isfinite(hi)
                    print(
                        f"iid {nm} n={n} {name}: cov {100 * np.mean((lo <= tk) & (tk <= hi)):.1f} width {np.nanmean(hi - lo):.3f} nonfinite {np.sum(~ok)}",
                        flush=True,
                    )
