# ruff: noqa: E402
"""KS against Anderson-Darling for drift, and max gap against chi-square for subgroups, on the real-data controls.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/real_ad_chi.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
from multiprocessing import Pool

import numpy as np
import real_controls as rc
from scipy import stats
from stats_alt import chi2_stat

from defacto.judge import _subgroup_bias
from defacto.monitoring import ks_two_sample


def ad_perm(a, b, rng, B=200):
    pooled = np.concatenate([a, b])
    n = a.size
    obs = stats.anderson_ksamp([a, b]).statistic
    k = 0
    for _ in range(B):
        p = rng.permutation(pooled)
        k += stats.anderson_ksamp([p[:n], p[n:]]).statistic >= obs - 1e-12
    return (1 + k) / (B + 1)


def cell(a):
    scen, n, reps = a
    out = {}
    for r in range(reps):
        rng = np.random.default_rng([77, n, r, len(scen)])
        d = rc.data(int(rng.integers(12)))
        s = int(rng.integers(2**31))
        m = d["mnli"]
        if scen.startswith("drift"):
            if scen == "drift_halves":
                idx = rng.choice(m["conf"].size, 2 * n, replace=False)
                a_, b_ = m["conf"][idx[:n]], m["conf"][idx[n:]]
            else:
                o = d["anli" if scen == "drift_anli" else "mismatched"]["conf"]
                a_ = m["conf"][rng.choice(m["conf"].size, n, replace=False)]
                b_ = o[rng.choice(o.size, n, replace=False)]
            k = ks_two_sample(a_, b_, seed=s)
            f = {"ks": k["significant"], "ad": ad_perm(a_, b_, np.random.default_rng(s)) <= 0.05}
            f["ad_and_D"] = f["ad"] and k["d"] >= 0.1
            f["ks_and_D"] = k["flagged"]
        else:
            src = d["hans"] if scen == "sub_hans" else m
            idx = rng.choice(src["conf"].size, n, replace=False)
            g = src["groups"][idx]
            c = src["correct"][idx]
            if scen == "sub_shuffled":
                g = rng.permutation(g)
            labs = sorted(set(g.tolist()))
            gi = np.array([labs.index(x) for x in g])
            res = _subgroup_bias([1] * n, [int(x) for x in c], list(gi), seed=s)
            rr = np.random.default_rng(s)
            obs = chi2_stat(c, gi, len(labs))
            kk = sum(
                chi2_stat(rr.permutation(c), gi, len(labs)) >= obs - 1e-12 for _ in range(1000)
            )
            f = {"max_gap": res["p_value"] <= 0.05, "chi2": (1 + kk) / 1001 <= 0.05}
        for kx, v in f.items():
            out.setdefault(kx, []).append(bool(v))
    return scen, n, {k: round(100 * np.mean(v), 1) for k, v in out.items()}


if __name__ == "__main__":
    jobs = [
        (s, n, 600)
        for s in ("drift_halves", "drift_anli", "drift_mismatched")
        for n in (30, 100, 300)
    ]
    jobs += [
        (s, n, 1000)
        for s in ("sub_shuffled", "sub_genres", "sub_hans")
        for n in (30, 100, 300, 1000)
    ]
    with Pool(9) as p:
        for r in p.imap(cell, jobs):
            print(*r, flush=True)
