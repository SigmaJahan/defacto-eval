# ruff: noqa: E402
"""Confidence bounds for the KS distance D, to test it against the 0.1 effect floor.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/ks_floor.py

The KS verdict compares the point estimate of D with 0.1, so a model whose D
sits near 0.1 can change verdict between training seeds. A two-sided 90%
interval for D splits the verdict three ways: above the floor (lower bound
over 0.1), below it (upper bound under 0.1), and near it. Each one-sided
bound must hold at 95%. Methods:
    pct      bootstrap percentile, both samples resampled.
    basic    basic (reverse percentile) bootstrap.
    dkw      Dvoretzky-Kiefer-Wolfowitz with Massart's constant, alpha split
             over the two samples. Valid at every n, conservative.
Data: two normal samples with a mean shift chosen so the population D is
0.05, 0.10, 0.15 or 0.20, continuous and on the 5-point scale of
error_rates.py. Then the real ANLI R1 against MNLI confidences of every
model and seed.
"""

import math
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
from multiprocessing import Pool

import numpy as np
import real_controls as rc
from error_rates import LIKERT_CUTS
from scipy import optimize, stats

B = 1000
FLOOR = 0.1


def ks_d(a, b):
    z = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), z, side="right") / a.size
    fb = np.searchsorted(np.sort(b), z, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def ks_d_many(A, Bm, z):
    # Rows of A and Bm are resamples drawn from the original values z.
    As = np.sort(A, axis=1)
    Bs = np.sort(Bm, axis=1)
    fa = np.stack([np.searchsorted(r, z, side="right") for r in As]) / A.shape[1]
    fb = np.stack([np.searchsorted(r, z, side="right") for r in Bs]) / Bm.shape[1]
    return np.max(np.abs(fa - fb), axis=1)


def bounds(a, b, rng):
    d = ks_d(a, b)
    ia = rng.integers(0, a.size, (B, a.size))
    ib = rng.integers(0, b.size, (B, b.size))
    db = ks_d_many(a[ia], b[ib], np.unique(np.concatenate([a, b])))
    q05, q95 = np.quantile(db, [0.05, 0.95])
    eps = sum(math.sqrt(math.log(2 / 0.05) / (2 * m)) for m in (a.size, b.size))
    return {
        "d": d,
        "pct": (q05, q95),
        "basic": (2 * d - q95, 2 * d - q05),
        "dkw": (d - eps, d + eps),
    }


def shift_for(target, likert):
    def pop_d(delta):
        if not likert:
            return 2 * stats.norm.cdf(delta / 2) - 1
        cuts = LIKERT_CUTS
        return float(np.max(np.abs(stats.norm.cdf(cuts) - stats.norm.cdf(cuts - delta))))

    return optimize.brentq(lambda x: pop_d(x) - target, 1e-6, 3.0), pop_d


def sim(args):
    target, n, likert, reps = args
    delta, pop_d = shift_for(target, likert)
    true_d = pop_d(delta)
    hit = {m: [0, 0] for m in ("pct", "basic", "dkw")}
    verdict = {m: {"above": 0, "below": 0, "near": 0} for m in hit}
    point_above = 0
    for r in range(reps):
        rng = np.random.default_rng(zlib.crc32(f"{target}-{n}-{likert}-{r}".encode()))
        a = rng.normal(size=n)
        b = rng.normal(loc=delta, size=n)
        if likert:
            a = np.searchsorted(LIKERT_CUTS, a) + 1.0
            b = np.searchsorted(LIKERT_CUTS, b) + 1.0
        res = bounds(a, b, rng)
        point_above += res["d"] >= FLOOR
        for m in hit:
            lo, hi = res[m]
            hit[m][0] += lo <= true_d
            hit[m][1] += true_d <= hi
            v = "above" if lo > FLOOR else ("below" if hi < FLOOR else "near")
            verdict[m][v] += 1
    return target, n, likert, true_d, reps, hit, verdict, point_above


if __name__ == "__main__":
    reps = 1000
    jobs = [
        (t, n, lk, reps)
        for lk in (False, True)
        for t in (0.05, 0.1, 0.15, 0.2)
        for n in (100, 300, 1000)
    ]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for _t, n, lk, td, rp, hit, ver, pa in pool.imap(sim, jobs):
            cov = "  ".join(
                f"{m} lower {100 * h[0] / rp:.1f} upper {100 * h[1] / rp:.1f}"
                for m, h in hit.items()
            )
            vs = "  ".join(
                f"{m} " + "/".join(f"{100 * v[k] / rp:.0f}" for k in ("above", "near", "below"))
                for m, v in ver.items()
            )
            print(
                f"{'likert' if lk else 'cont'} D={td:.3f} n={n}: point>=0.1 {100 * pa / rp:.1f} | {cov} | above/near/below {vs}",
                flush=True,
            )
    print("real ANLI R1 against MNLI, full sets")
    for u, (m, s) in enumerate(rc.UNITS):
        d = rc.data(u)
        rng = np.random.default_rng(zlib.crc32(f"real-{u}".encode()))
        res = bounds(d["mnli"]["conf"], d["anli"]["conf"], rng)
        print(
            f"{m} seed {s}: D {res['d']:.3f} pct [{res['pct'][0]:.3f}, {res['pct'][1]:.3f}] basic [{res['basic'][0]:.3f}, {res['basic'][1]:.3f}] dkw [{res['dkw'][0]:.3f}, {res['dkw'][1]:.3f}]",
            flush=True,
        )
