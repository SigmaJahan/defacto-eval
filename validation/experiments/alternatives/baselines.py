# ruff: noqa: E402
"""Standard calibration and drift tests from the literature against DeFacto's.

PYTHONPATH=src python validation/experiments/alternatives/baselines.py [--reps 1000]

Calibration, on top-label confidence and correctness:
    ece          15-bin ECE alone against simulated calibrated judges (one half
                 of DeFacto's calibration test).
    spiegelhalter  Spiegelhalter's Z (1986), two-sided normal p.
    hl           Hosmer-Lemeshow C over 10 equal-mass groups, chi-square on
                 10 degrees of freedom (external validation form).
    skce         unbiased squared kernel calibration error (Widmann et al.
                 2019) with a Laplacian kernel on confidence, bandwidth the
                 median pairwise distance, p-value by consistency resampling.
    smece        smooth ECE (Blasiok and Nakkiran 2023): reflected Gaussian
                 kernel, bandwidth at the fixed point smECE(s) = s, p-value by
                 consistency resampling with the bandwidth refit per resample.
Drift, on two samples of scores:
    ks           DeFacto: KS with a permutation p.
    mmd          maximum mean discrepancy, Gaussian kernel at the median
                 heuristic, permutation p (Gretton et al. 2012).
    c2st         classifier two-sample test: leave-one-out k-nearest-neighbor
                 accuracy, k = sqrt(2n), permutation p (Lopez-Paz and Oquab
                 2017).

Scenarios: the simulated generators of error_rates.py, and the real-data
controls of real_controls.py. Writes results/study/alternatives/baselines.txt
when run with the output redirected.
"""

import argparse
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
from scipy import stats

from defacto.judge.calibration import ece
from defacto.monitoring import ks_two_sample

B = 200
GRID = np.linspace(0.0, 1.0, 101)
SIGMAS = np.geomspace(0.003, 0.5, 24)


def seed_of(*parts) -> int:
    return zlib.crc32(repr(parts).encode())


# Calibration tests -----------------------------------------------------------


def spiegelhalter(c, y):
    num = np.sum((y - c) * (1 - 2 * c))
    den = math.sqrt(np.sum((1 - 2 * c) ** 2 * c * (1 - c)))
    return 1.0 if den == 0 else math.erfc(abs(num / den) / math.sqrt(2))


def hosmer_lemeshow(c, y, g=10):
    order = np.argsort(c, kind="stable")
    stat = 0.0
    for part in np.array_split(order, g):
        if part.size == 0:
            continue
        e = c[part].sum()
        o = y[part].sum()
        m = part.size
        v = e * (1 - e / m)
        if v > 0:
            stat += (o - e) ** 2 / v
    return float(stats.chi2.sf(stat, g))


def _skce(c, Y, K):
    R = Y - c  # (B, n)
    tot = np.einsum("bi,ij,bj->b", R, K, R)
    diag = np.einsum("bi,i->b", R**2, np.diag(K))
    n = c.size
    return (tot - diag) / (n * (n - 1))


def skce_test(c, y, rng):
    d = np.abs(c[:, None] - c[None, :])
    nu = np.median(d[np.triu_indices(c.size, 1)]) or 1e-3
    K = np.exp(-d / nu)
    obs = _skce(c, y[None, :].astype(float), K)[0]
    null = _skce(c, (rng.random((B, c.size)) < c).astype(float), K)
    return (1 + np.sum(null >= obs)) / (B + 1)


def _reflected_kernels(c):
    # (len(SIGMAS), len(GRID), n) reflected Gaussian kernel on [0, 1].
    out = []
    for s in SIGMAS:
        k = np.zeros((GRID.size, c.size))
        for mirror in (c, -c, 2 - c):
            k += np.exp(-0.5 * ((GRID[:, None] - mirror[None, :]) / s) ** 2)
        out.append(k / (s * math.sqrt(2 * math.pi)))
    return np.stack(out)


def _smece(c, Y, Ks):
    # smECE_s = integral over t of |sum_i K_s(t, c_i)(y_i - c_i)| / n.
    R = Y - c  # (B, n)
    vals = np.abs(np.einsum("sgn,bn->bsg", Ks, R)).mean(axis=2) / c.size  # (B, S)
    # Fixed point: smECE_s decreases in s. Take the first s with smECE_s <= s.
    out = np.empty(Y.shape[0])
    for b in range(Y.shape[0]):
        gap = vals[b] - SIGMAS
        j = int(np.argmax(gap <= 0)) if np.any(gap <= 0) else len(SIGMAS) - 1
        if j == 0:
            out[b] = vals[b, 0]
        else:
            # Linear interpolation of the crossing between SIGMAS[j-1] and SIGMAS[j].
            g0, g1 = gap[j - 1], gap[j]
            w = g0 / (g0 - g1)
            out[b] = SIGMAS[j - 1] + w * (SIGMAS[j] - SIGMAS[j - 1])
    return out


def smece_test(c, y, rng):
    Ks = _reflected_kernels(c)
    obs = _smece(c, y[None, :].astype(float), Ks)[0]
    null = _smece(c, (rng.random((B, c.size)) < c).astype(float), Ks)
    return (1 + np.sum(null >= obs)) / (B + 1)


def cal_tests(c, y, rng):
    c = np.clip(np.asarray(c, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    return {
        "ece": ece(c, y.astype(bool), seed=int(rng.integers(2**31)), test="ece")["p_value"],
        "spiegelhalter": spiegelhalter(c, y),
        "hl": hosmer_lemeshow(c, y),
        "skce": skce_test(c, y, rng),
        "smece": smece_test(c, y, rng),
    }


# Drift tests -------------------------------------------------------------------


def mmd_test(a, b, rng):
    z = np.concatenate([a, b]).astype(float)
    d2 = (z[:, None] - z[None, :]) ** 2
    med = np.median(d2[np.triu_indices(z.size, 1)])
    K = np.exp(-d2 / (med if med > 0 else 1.0))
    n = a.size

    def stat(idx):
        x, yy = idx[:n], idx[n:]
        return K[np.ix_(x, x)].mean() + K[np.ix_(yy, yy)].mean() - 2 * K[np.ix_(x, yy)].mean()

    base = np.arange(z.size)
    obs = stat(base)
    null = np.array([stat(rng.permutation(z.size)) for _ in range(B)])
    return (1 + np.sum(null >= obs - 1e-12)) / (B + 1)


def c2st_test(a, b, rng):
    z = np.concatenate([a, b]).astype(float)
    lab = np.r_[np.zeros(a.size), np.ones(b.size)]
    k = max(1, int(round(math.sqrt(z.size))))
    # Small jitter breaks ties among discrete scores at random.
    zj = z + rng.normal(scale=1e-9, size=z.size)
    d = np.abs(zj[:, None] - zj[None, :])
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]

    def acc(lb):
        vote = lb[nn].mean(axis=1)
        pred = np.where(vote == 0.5, rng.random(z.size) < 0.5, vote > 0.5)
        return np.mean(pred == lb)

    obs = acc(lab)
    null = np.array([acc(rng.permutation(lab)) for _ in range(B)])
    return (1 + np.sum(null >= obs)) / (B + 1)


def drift_tests(a, b, rng):
    return {
        "ks": ks_two_sample(a, b, seed=int(rng.integers(2**31)))["p_value"],
        "mmd": mmd_test(a, b, rng),
        "c2st": c2st_test(a, b, rng),
    }


# Scenarios ---------------------------------------------------------------------


def sim_cal(rng, n, effect):
    conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    y = rng.random(n) < np.clip(conf - effect, 0, 1)
    return cal_tests(conf, y, rng)


def sim_drift(rng, n, effect, likert):
    a = rng.normal(size=n)
    b = rng.normal(loc=effect, size=n)
    if likert:
        a = np.searchsorted(LIKERT_CUTS, a).astype(float) + 1
        b = np.searchsorted(LIKERT_CUTS, b).astype(float) + 1
    return drift_tests(a, b, rng)


def real_cal(rng, n, src, fresh):
    d = rc.data(int(rng.integers(12)))[src]
    idx = rng.choice(d["conf"].size, n, replace=False)
    c = d["conf"][idx]
    y = rng.random(n) < c if fresh else d["correct"][idx]
    return cal_tests(c, y, rng)


def real_drift(rng, n, scen):
    d = rc.data(int(rng.integers(12)))
    m = d["mnli"]["conf"]
    if scen == "halves":
        idx = rng.permutation(m.size)
        a, b = m[idx[:n]], m[idx[n : 2 * n]]
    else:
        other = d["mismatched" if scen == "mismatched" else "anli"]["conf"]
        a = m[rng.choice(m.size, n, replace=False)]
        b = other[rng.choice(other.size, n, replace=False)]
    return drift_tests(a, b, rng)


SCENARIOS = {
    "sim cal effect 0": lambda r, n: sim_cal(r, n, 0.0),
    "sim cal effect 0.05": lambda r, n: sim_cal(r, n, 0.05),
    "sim cal effect 0.10": lambda r, n: sim_cal(r, n, 0.10),
    "real cal null (fresh outcomes)": lambda r, n: real_cal(r, n, "mnli", True),
    "real cal mnli raw": lambda r, n: real_cal(r, n, "mnli", False),
    "real cal hans raw": lambda r, n: real_cal(r, n, "hans", False),
    "real cal anli raw": lambda r, n: real_cal(r, n, "anli", False),
    "sim drift cont 0": lambda r, n: sim_drift(r, n, 0.0, False),
    "sim drift cont 0.2": lambda r, n: sim_drift(r, n, 0.2, False),
    "sim drift cont 0.5": lambda r, n: sim_drift(r, n, 0.5, False),
    "sim drift likert 0": lambda r, n: sim_drift(r, n, 0.0, True),
    "sim drift likert 0.2": lambda r, n: sim_drift(r, n, 0.2, True),
    "real drift halves (null)": lambda r, n: real_drift(r, n, "halves"),
    "real drift mismatched": lambda r, n: real_drift(r, n, "mismatched"),
    "real drift anli": lambda r, n: real_drift(r, n, "anli"),
}


def cell(a):
    name, n, reps = a
    hits: dict = {}
    for r in range(reps):
        rng = np.random.default_rng(seed_of("baselines", name, n, r))
        for k, p in SCENARIOS[name](rng, n).items():
            hits[k] = hits.get(k, 0) + (p <= 0.05)
    return name, n, {k: round(100 * v / reps, 1) for k, v in hits.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--ns", default="30,100,300")
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    jobs = [(s, n, args.reps) for s in SCENARIOS for n in ns]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        for name, n, res in p.imap(cell, jobs):
            print(
                f"{name:32s} n={n:5d} " + "  ".join(f"{k} {v}" for k, v in res.items()), flush=True
            )
