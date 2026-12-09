# ruff: noqa: E402
"""ECE test, Spiegelhalter's Z and their exact min-p combination.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/cal_spiegel.py

All three p-values come from one set of 1,000 outcome vectors drawn from the
confidences (consistency resampling), so the combination is exact. Spiegelhalter's
statistic is the absolute standardized sum of (y - c)(1 - 2c).
Scenarios:
    uniform       accuracy = confidence - effect.
    spread        overconfident above the median confidence, underconfident
                  below, so the mean gap is near 0.
    under         accuracy = confidence + effect (underconfidence).
    verbal        uniform overconfidence on verbalized confidences.
    real          raw MNLI, HANS and ANLI R1 confidences and outcomes of the
                  12 trained verifiers, and a null with outcomes drawn from the
                  real MNLI confidences.
"""

import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
from multiprocessing import Pool

import numpy as np
import real_controls as rc
from cal_joint import NB, ece_vec
from error_rates import VERBAL, VERBAL_P

from defacto.judge.calibration import _bin_indices

B = 1000


def spiegel_vec(c, Y):
    w = 1 - 2 * c
    den = np.sqrt(np.sum(w**2 * c * (1 - c)))
    return np.abs((Y - c) @ w) / max(den, 1e-12)


def tests(conf, y, rng):
    conf = np.clip(conf, 1e-9, 1 - 1e-9)
    bins, _ = _bin_indices(conf, NB, "equal_width")
    Y = (rng.random((B, conf.size)) < conf).astype(float)
    e0 = ece_vec(conf, Y, bins)
    s0 = spiegel_vec(conf, Y)
    yy = y[None, :].astype(float)
    e = ece_vec(conf, yy, bins)[0]
    s = spiegel_vec(conf, yy)[0]
    pe = (1 + np.sum(e0 >= e - 1e-12)) / (B + 1)
    ps = (1 + np.sum(s0 >= s - 1e-12)) / (B + 1)
    # Each null draw's own p-values, ranked within the null set.
    re = (1 + np.argsort(np.argsort(-e0))) / (B + 1)
    rs = (1 + np.argsort(np.argsort(-s0))) / (B + 1)
    pj = (1 + np.sum(np.minimum(re, rs) <= min(pe, ps) + 1e-12)) / (B + 1)
    return {"ece": pe, "spiegelhalter": ps, "joint": pj}


def gen(name, rng, n, eff):
    if name.startswith("real"):
        src = name.split()[1]
        d = rc.data(int(rng.integers(12)))["mnli" if src == "null" else src]
        idx = rng.choice(d["conf"].size, n, replace=False)
        c = d["conf"][idx]
        y = rng.random(n) < c if src == "null" else d["correct"][idx]
        return c, y
    if name == "verbal":
        c = rng.choice(VERBAL, size=n, p=VERBAL_P)
    else:
        c = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    if name in ("uniform", "verbal"):
        acc = c - eff
    elif name == "under":
        acc = c + eff
    else:
        acc = c - eff * np.sign(c - np.median(c))
    return c, rng.random(n) < np.clip(acc, 0, 1)


def cell(a):
    name, n, eff, reps = a
    hits: dict = {}
    for r in range(reps):
        rng = np.random.default_rng(zlib.crc32(f"spiegel-{name}-{n}-{eff}-{r}".encode()))
        c, y = gen(name, rng, n, eff)
        for k, p in tests(c, y, rng).items():
            hits[k] = hits.get(k, 0) + (p <= 0.05)
    return name, n, eff, {k: round(100 * v / reps, 1) for k, v in hits.items()}


if __name__ == "__main__":
    jobs = []
    for name, effs in (
        ("uniform", (0.0, 0.05, 0.1)),
        ("spread", (0.05, 0.1)),
        ("under", (0.05,)),
        ("verbal", (0.0, 0.05)),
        ("real null", (0,)),
        ("real mnli", (0,)),
        ("real hans", (0,)),
        ("real anli", (0,)),
    ):
        for n in (30, 100, 300, 1000):
            for e in effs:
                jobs.append((name, n, e, 1000))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        for name, n, e, res in p.imap(cell, jobs):
            print(
                f"{name:10s} n={n:5d} effect {e:<5} "
                + "  ".join(f"{k} {v}" for k, v in res.items()),
                flush=True,
            )
