# ruff: noqa: E402
"""Holm over 14 tests (PSI and KS counted separately) against one drift hypothesis per column,
and Holm against Hochberg (step-up, FWER under independence) and Benjamini-Hochberg (FDR).

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/family.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import sys
from multiprocessing import Pool

import audit_familywise as af
import numpy as np
from common import cell_seed

from defacto.judge import _subgroup_bias
from defacto.judge.calibration import ece
from defacto.monitoring import ks_two_sample, psi


def ps_of(rng, n, part, eff):
    conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=n)
    y = rng.random(n) < np.clip(conf - (eff if part == "cal" else 0), 0, 1)
    pc = ece(conf, y, seed=int(rng.integers(2**31)))["p_value"]
    groups = np.arange(n) % 4
    hit = rng.random(n) < 0.8
    pg = _subgroup_bias(
        [1] * n, hit.astype(int).tolist(), groups.tolist(), seed=int(rng.integers(2**31))
    )["p_value"]
    cols = []
    for ci, col in enumerate(af.COLUMNS):
        ref = rng.normal(size=n)
        mon = rng.normal(loc=eff if (part == "drift" and ci == 0) else 0, size=n)
        if col.startswith("l"):
            ref = np.searchsorted(af.LIKERT_CUTS, ref) + 1.0
            mon = np.searchsorted(af.LIKERT_CUTS, mon) + 1.0
        s = int(rng.integers(2**31))
        P = psi(ref, mon, seed=s)
        K = ks_two_sample(ref, mon, seed=s)
        cols.append((P["p_value"], P["band"] != "stable", K["p_value"]))
    return pc, pg, cols


def rules(pc, pg, cols):
    out = {}
    p14 = [pc, pg] + [x for c in cols for x in (c[0], c[2])]
    ok14 = [True, True] + [x for c in cols for x in (c[1], True)]
    h = af.holm(np.array(p14)) & np.array(ok14)
    out["holm14"] = (h[0], h[2] or h[3], h[1] or h[4:].any())  # (cal, drift c0, other)
    p8 = [pc, pg] + [c[2] for c in cols]
    h = af.holm(np.array(p8))
    out["holm8_ks"] = (h[0], h[2], h[1] or h[3:].any())
    p8b = [pc, pg] + [min(1, 2 * min(c[0], c[2])) for c in cols]
    h = af.holm(np.array(p8b))
    out["holm8_min2"] = (h[0], h[2], h[1] or h[3:].any())
    out["hochberg8"] = (lambda h: (h[0], h[2], h[1] or h[3:].any()))(hochberg(np.array(p8)))
    out["bh8"] = (lambda h: (h[0], h[2], h[1] or h[3:].any()))(bh(np.array(p8)))
    return out


def hochberg(p, alpha=0.05):
    m = p.size
    order = np.argsort(p)[::-1]
    rej = np.zeros(m, bool)
    for i, j in enumerate(order):
        if p[j] <= alpha / (i + 1):
            rej[order[i:]] = True
            break
    return rej


def bh(p, alpha=0.05):
    m = p.size
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    rej = np.zeros(m, bool)
    if ok.any():
        rej[order[: np.max(np.nonzero(ok)) + 1]] = True
    return rej


def cell(a):
    scen, n, reps = a
    acc = {}
    for r in range(reps):
        rng = np.random.default_rng(cell_seed(3131, len(scen), n, r))
        part, eff = {"clean": ("", 0), "drift": ("drift", 0.5), "cal": ("cal", 0.1)}[scen]
        for k, (c, d, o) in rules(*ps_of(rng, n, part, eff)).items():
            fa = o or (d if part != "drift" else False) or (c if part != "cal" else False)
            det = c if part == "cal" else (d if part == "drift" else False)
            acc.setdefault(k, [[], []])
            acc[k][0].append(fa)
            acc[k][1].append(det)
    return (
        scen,
        n,
        {k: (round(100 * np.mean(v[0]), 1), round(100 * np.mean(v[1]), 1)) for k, v in acc.items()},
    )


if __name__ == "__main__":
    with Pool(9) as p:
        for r in p.imap(
            cell, [(s, n, 1000) for s in ("clean", "drift", "cal") for n in (30, 100, 300)]
        ):
            print(*r, flush=True)
