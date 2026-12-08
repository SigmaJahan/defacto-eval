"""Power of each DeFacto test against a reference test told the alternative.

    PYTHONPATH=src python validation/experiments/power_ceiling.py [--seeds 400]

The data generators are those of error_rates.py. For each planted problem we
run reference tests that are told the form of the alternative, which no audit
tool can know. The gap between a DeFacto test and its reference is the price
of testing without knowing the alternative. Monte Carlo error can put a
DeFacto test slightly above its reference (calibration at n = 30, see
tables/power_ceiling.md).

Reference tests, all at alpha 0.05:

drift_continuous
    z2   two-sided z test on the difference in means with the SD known (1).
         Uniformly most powerful unbiased for a mean shift of normal data.
    z1   the same test one-sided in the true direction. Most powerful for
         every positive shift (Neyman-Pearson).
drift_likert
    score2  two-sided score test for a latent location shift under the
            ordered-probit model with the true cut points.
    score1  the same test one-sided.
calibration, calibration_discrete
    np1     likelihood-ratio test of P(correct) = conf against conf - effect,
            at the planted effect (Neyman-Pearson, most powerful). Critical
            value from 1,000 null outcome vectors given the confidences.
    score2  two-sided score test for a uniform shift of accuracy from
            confidence, sum of (conf - y) / (conf (1 - conf)), with the same
            exact null.
subgroup
    known1  one-sided two-proportion z test of the affected group against the
            other three. Knows which group and the direction.
    worst1  largest one-sided z of any group against the rest, with a null
            from 1,000 parametric draws at the pooled accuracy. Knows only
            that one group is worse.

For each test and n we report power at every effect of error_rates.py and the
smallest effect detected with 80% power (8 bisection halvings, as in
detectable_effect.py). Writes validation/results/study/power_ceiling.json.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, cell_seed, meta, write_json  # noqa: E402
from error_rates import (  # noqa: E402
    EFFECTS,
    LIKERT_CUTS,
    N_GROUPS,
    NS,
    VERBAL,
    VERBAL_P,
)

ALPHA = 0.05
Z2 = 1.959964
Z1 = 1.644854
N_NULL = 1000
BASE_SEED = 20261208
TARGET = 0.8


def _phi(x):
    return np.exp(-0.5 * np.square(x)) / math.sqrt(2 * math.pi)


def _Phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2)))


# Ordered-probit score per category at a latent shift of 0, and its variance.
_CUTS = np.concatenate(([-np.inf], LIKERT_CUTS, [np.inf]))
_P = np.diff(_Phi(_CUTS))
_S = (_phi(_CUTS[:-1]) - _phi(_CUTS[1:])) / _P
_S[~np.isfinite(_S)] = 0.0
_I = float(np.sum(_P * _S**2))


def _drift(rng, n: int, effect: float, likert: bool) -> dict:
    ref = rng.normal(size=n)
    mon = rng.normal(loc=effect, size=n)
    if likert:
        r = _S[np.searchsorted(LIKERT_CUTS, ref)]
        m = _S[np.searchsorted(LIKERT_CUTS, mon)]
        z = (m.mean() - r.mean()) / math.sqrt(2 * _I / n)
        return {"score2": abs(z) > Z2, "score1": z > Z1}
    z = (mon.mean() - ref.mean()) / math.sqrt(2 / n)
    return {"z2": abs(z) > Z2, "z1": z > Z1}


def _calibration(rng, n: int, effect: float, discrete: bool) -> dict:
    if discrete:
        conf = rng.choice(VERBAL, size=n, p=VERBAL_P)
    else:
        conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    correct = rng.random(n) < np.clip(conf - effect, 0.0, 1.0)
    c = np.clip(conf, 1e-9, 1 - 1e-9)
    null = rng.random((N_NULL, n)) < c
    w = 1.0 / (c * (1 - c))
    t_obs = float(np.sum(w * (c - correct)))
    t_null = (w * (c - null)).sum(axis=1)
    out = {"score2": (1 + np.sum(np.abs(t_null) >= abs(t_obs))) / (N_NULL + 1) <= ALPHA}
    # The Neyman-Pearson test needs a planted effect. At effect 0 it uses the
    # smallest planted effect, so its null rate is still measured.
    d = effect if effect > 0 else 0.025
    alt = np.clip(c - d, 1e-9, 1 - 1e-9)
    a = np.log(alt / c)
    b = np.log((1 - alt) / (1 - c))
    lr_obs = float(np.sum(np.where(correct, a, b)))
    lr_null = np.where(null, a, b).sum(axis=1)
    out["np1"] = (1 + np.sum(lr_null >= lr_obs)) / (N_NULL + 1) <= ALPHA
    return out


def _worst_z(k: np.ndarray, m: np.ndarray) -> np.ndarray:
    # k: (..., G) correct counts, m: (G,) group sizes. One-sided z of each
    # group below the rest. Returns the largest over groups.
    tot_k = k.sum(axis=-1, keepdims=True)
    tot_m = m.sum()
    rest_k = tot_k - k
    rest_m = tot_m - m
    p = tot_k / tot_m
    se = np.sqrt(p * (1 - p) * (1 / m + 1 / rest_m))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(se > 0, (rest_k / rest_m - k / m) / se, 0.0)
    return z.max(axis=-1)


def _subgroup(rng, n: int, effect: float) -> dict:
    groups = np.arange(n) % N_GROUPS
    acc = np.where(groups == 0, 0.8 - effect, 0.8)
    hit = rng.random(n) < acc
    m = np.array([(groups == g).sum() for g in range(N_GROUPS)])
    k = np.array([hit[groups == g].sum() for g in range(N_GROUPS)])
    p = k.sum() / n
    se = math.sqrt(p * (1 - p) * (1 / m[0] + 1 / (n - m[0]))) if 0 < p < 1 else 0.0
    z_known = ((k[1:].sum() / (n - m[0])) - k[0] / m[0]) / se if se > 0 else 0.0
    w_obs = float(_worst_z(k[None, :], m)[0])
    k_null = rng.binomial(m[None, :], p, size=(N_NULL, N_GROUPS))
    w_null = _worst_z(k_null, m)
    return {
        "known1": z_known > Z1,
        "worst1": (1 + np.sum(w_null >= w_obs)) / (N_NULL + 1) <= ALPHA,
    }


GEN = {
    "drift_continuous": lambda r, n, e: _drift(r, n, e, False),
    "drift_likert": lambda r, n, e: _drift(r, n, e, True),
    "calibration": lambda r, n, e: _calibration(r, n, e, False),
    "calibration_discrete": lambda r, n, e: _calibration(r, n, e, True),
    "subgroup": _subgroup,
}
UPPER = {
    "drift_continuous": 2.0,
    "drift_likert": 2.0,
    "calibration": 0.5,
    "calibration_discrete": 0.5,
    "subgroup": 0.8,
}


def _power(test: str, n: int, effect: float, seeds: int, tag: int) -> dict:
    hits: dict = {}
    ti = list(GEN).index(test)
    for r in range(seeds):
        rng = np.random.default_rng(cell_seed(BASE_SEED, ti, n, tag, r))
        for k, v in GEN[test](rng, n, effect).items():
            hits[k] = hits.get(k, 0) + bool(v)
    return {k: v / seeds for k, v in hits.items()}


def power_cell(args: tuple) -> tuple:
    test, n, ei, effect, seeds = args
    return test, n, effect, _power(test, n, effect, seeds, ei)


def mde_cell(args: tuple) -> tuple:
    test, rule, n, seeds = args
    lo, hi = 0.0, UPPER[test]
    trace = []
    for step in range(8):
        mid = (lo + hi) / 2
        p = _power(test, n, mid, seeds, 100 + step)[rule]
        trace.append((mid, p))
        if p >= TARGET:
            hi = mid
        else:
            lo = mid
    return test, rule, n, {"mde": hi, "bracket": [lo, hi], "trace": trace}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--mde-seeds", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    jobs = [(t, n, ei, e, args.seeds) for t in GEN for n in NS for ei, e in enumerate(EFFECTS[t])]
    rules = {t: list(GEN[t](np.random.default_rng(0), 30, 0.1)) for t in GEN}
    mjobs = [(t, r, n, args.mde_seeds) for t in GEN for r in rules[t] for n in NS]
    with Pool(N_PROC) as pool:
        prow = pool.map(power_cell, jobs, chunksize=1)
        mrow = pool.map(mde_cell, mjobs, chunksize=1)
    out: dict = {"power": {}, "mde": {}}
    for test, n, effect, res in prow:
        out["power"].setdefault(test, {}).setdefault(str(n), {})[str(effect)] = res
    for test, rule, n, res in mrow:
        out["mde"].setdefault(test, {}).setdefault(rule, {})[str(n)] = res
        print(f"{test:22s} {rule:7s} n={n:5d} MDE {res['mde']:.3f}", flush=True)
    out["meta"] = meta(
        {
            "seeds": args.seeds,
            "mde_seeds": args.mde_seeds,
            "n_null": N_NULL,
            "alpha": ALPHA,
            "target_power": TARGET,
            "seconds": time.time() - t0,
        }
    )
    print(write_json("power_ceiling.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
