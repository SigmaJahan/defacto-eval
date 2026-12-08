# ruff: noqa: E402
"""ECE test, mean-gap test and their exact min-p combination, on simulated uniform and spread miscalibration.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/cal_joint.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
import zlib
from multiprocessing import Pool

import numpy as np
from common import cell_seed

from defacto.judge.calibration import _bin_indices

NB = 15


def ece_vec(conf, Y, bins):
    # Y holds (m, n) outcomes. The result is one ECE per row.
    n = conf.size
    oh = np.zeros((n, NB))
    oh[np.arange(n), bins] = 1
    cnt = oh.sum(0)
    u = cnt > 0
    cm = (conf @ oh)[u] / cnt[u]
    acc = (Y @ oh)[:, u] / cnt[u]
    return np.abs(acc - cm) @ (cnt[u] / n)


def joint(conf, y, seed, B=1000):
    bins, _ = _bin_indices(conf, NB, "equal_width")
    r = np.random.default_rng(seed)
    Y = (r.random((B, conf.size)) < conf).astype(float)
    e0 = ece_vec(conf, Y, bins)
    g0 = np.abs(Y.mean(1) - conf.mean())
    e = ece_vec(conf, y[None, :].astype(float), bins)[0]
    g = abs(y.mean() - conf.mean())
    pe = (1 + np.sum(e0 >= e - 1e-12)) / (B + 1)
    pg = (1 + np.sum(g0 >= g - 1e-12)) / (B + 1)
    # null distribution of min-p, each null draw ranked against the others
    re = (1 + (np.argsort(np.argsort(-e0)))) / (B + 1)  # approx p of each null draw (rank-based)
    rg = (1 + (np.argsort(np.argsort(-g0)))) / (B + 1)
    mn = np.minimum(re, rg)
    pj = (1 + np.sum(mn <= min(pe, pg) + 1e-12)) / (B + 1)
    return pe, pg, pj


def cell(a):
    shape, n, eff, reps = a
    out = {"ece": [], "mean": [], "joint": []}
    for rr in range(reps):
        rng = np.random.default_rng(
            cell_seed(8181, n, int(eff * 1000), zlib.crc32(shape.encode()) % 97, rr)
        )
        conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
        acc = conf - eff if shape == "uniform" else conf - eff * np.sign(conf - np.median(conf))
        y = rng.random(n) < np.clip(acc, 0, 1)
        pe, pg, pj = joint(conf, y, int(rng.integers(2**31)))
        out["ece"].append(pe <= 0.05)
        out["mean"].append(pg <= 0.05)
        out["joint"].append(pj <= 0.05)
    return shape, n, eff, {k: round(100 * np.mean(v), 1) for k, v in out.items()}


if __name__ == "__main__":
    jobs = [
        (s, n, e, 2000)
        for s, effs in (("uniform", (0, 0.05)), ("spread", (0.05, 0.1)))
        for n in (30, 100, 300, 1000)
        for e in effs
    ]
    with Pool(9) as p:
        for r in p.imap(cell, jobs):
            print(*r, flush=True)
