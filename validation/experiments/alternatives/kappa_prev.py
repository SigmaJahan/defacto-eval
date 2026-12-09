# ruff: noqa: E402
"""Kappa intervals at low prevalence and small n, and Gwet's AC1 as a companion.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/kappa_prev.py

Intervals for Cohen's kappa on iid items:
    bca        the library's interval (BCa, exact bound for perfect agreement).
    pct        bootstrap percentile.
    wald       kappa +- 1.96 SE, with the asymptotic SE of Fleiss, Cohen and
               Everitt (1969).
    wald_z     the same interval on the Fisher z scale, atanh(kappa), mapped back.
    boot_t_z   studentized bootstrap on the Fisher z scale with the same SE.
Gwet's AC1 (2008) with a bootstrap percentile interval, against its own
population value. A draw where kappa is undefined (one label used by both
raters) counts as a miss for kappa, and the share is reported.
"""

import math
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
from multiprocessing import Pool

import numpy as np

from defacto.judge import agreement

Z = 1.959964
B = 1000


def kappa_of(T):
    """Kappa for (..., k, k) count tables. NaN where undefined."""
    n = T.sum(axis=(-1, -2))
    P = T / n[..., None, None]
    po = np.trace(P, axis1=-2, axis2=-1)
    pe = np.einsum("...i,...i->...", P.sum(-1), P.sum(-2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pe < 1 - 1e-12, (po - pe) / (1 - pe), np.nan)


def ac1_of(T):
    n = T.sum(axis=(-1, -2))
    P = T / n[..., None, None]
    q = P.shape[-1]
    po = np.trace(P, axis1=-2, axis2=-1)
    pi = (P.sum(-1) + P.sum(-2)) / 2
    pe = (pi * (1 - pi)).sum(-1) / (q - 1)
    return (po - pe) / (1 - pe)


def fce_se(T):
    """Asymptotic SE of kappa (Fleiss, Cohen and Everitt 1969), vectorized."""
    n = T.sum(axis=(-1, -2))
    P = T / n[..., None, None]
    r = P.sum(-1)
    c = P.sum(-2)
    po = np.trace(P, axis1=-2, axis2=-1)
    pe = np.einsum("...i,...i->...", r, c)
    d = np.diagonal(P, axis1=-2, axis2=-1)
    a = np.sum(d * ((1 - pe)[..., None] - (r + c) * (1 - po)[..., None]) ** 2, -1)
    S = (c[..., :, None] + r[..., None, :]) ** 2
    off = P * S
    off_sum = off.sum((-1, -2)) - np.trace(off, axis1=-2, axis2=-1)
    b = (1 - po) ** 2 * off_sum
    cc = (po * pe - 2 * pe + po) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (a + b - cc) / (n * (1 - pe) ** 4)
    return np.sqrt(np.maximum(v, 0))


def one(args):
    P, n, seed = args
    rng = np.random.default_rng(seed)
    k = P.shape[0]
    T = rng.multinomial(n, P.ravel()).reshape(k, k).astype(float)
    kap = float(kappa_of(T))
    out = {"undefined": not np.isfinite(kap)}
    if not np.isfinite(kap):
        nan2 = (np.nan, np.nan)
        out.update(bca=nan2, pct=nan2, wald=nan2, wald_z=nan2, boot_t_z=nan2)
    else:
        g, j = np.nonzero(T)
        gold, judge = [], []
        for a, b in zip(g, j, strict=False):
            gold += [int(a)] * int(T[a, b])
            judge += [int(b)] * int(T[a, b])
        ag = agreement(gold, judge, n_bootstrap=B, seed=seed % 2**31)
        out["bca"] = (ag.get("ci_lower", np.nan), ag.get("ci_upper", np.nan))
        Tb = rng.multinomial(n, (T / n).ravel(), size=B).reshape(B, k, k).astype(float)
        kb = kappa_of(Tb)
        fin = np.isfinite(kb)
        out["pct"] = tuple(np.quantile(kb[fin], [0.025, 0.975])) if fin.any() else (np.nan,) * 2
        se = float(fce_se(T))
        out["wald"] = (kap - Z * se, min(1.0, kap + Z * se))
        zk = math.atanh(min(kap, 1 - 1e-9))
        sez = se / max(1e-9, 1 - kap**2)
        out["wald_z"] = (math.tanh(zk - Z * sez), math.tanh(zk + Z * sez))
        seb = fce_se(Tb)
        with np.errstate(invalid="ignore", divide="ignore"):
            zb = np.arctanh(np.clip(kb, -1 + 1e-9, 1 - 1e-9))
            tb = (zb - zk) / (seb / np.maximum(1e-9, 1 - kb**2))
        ok = np.isfinite(tb)
        if ok.sum() > 20 and sez > 0:
            lo_q, hi_q = np.quantile(tb[ok], [0.025, 0.975])
            out["boot_t_z"] = (math.tanh(zk - hi_q * sez), math.tanh(zk - lo_q * sez))
        else:
            out["boot_t_z"] = (np.nan, np.nan)
    a1 = float(ac1_of(T))
    Tb = rng.multinomial(n, (T / n).ravel(), size=B).reshape(B, k, k).astype(float)
    out["ac1_pct"] = tuple(np.quantile(ac1_of(Tb), [0.025, 0.975]))
    out["ac1"] = a1
    return out


def table(prev, sens, spec):
    return np.array(
        [[(1 - prev) * spec, (1 - prev) * (1 - spec)], [prev * (1 - sens), prev * sens]]
    )


if __name__ == "__main__":
    P_bal = np.full((3, 3), 0.25 / 6) + np.diag([0.75 / 3 - 0.25 / 6] * 3)
    P_bal /= P_bal.sum()
    scen = {
        "prev0.1": table(0.1, 0.7, 0.95),
        "prev0.05": table(0.05, 0.7, 0.95),
        "balanced3": P_bal,
        "kappa0.9": np.array([[0.475, 0.025], [0.025, 0.475]]),
    }
    reps = 2000
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name, P in scen.items():
            tk = float(kappa_of(P))
            ta = float(ac1_of(P))
            for n in (30, 50, 100, 300):
                seeds = [zlib.crc32(f"{name}-{n}-{r}".encode()) for r in range(reps)]
                rs = pool.map(one, [(P, n, s) for s in seeds], chunksize=20)
                und = np.mean([r["undefined"] for r in rs])
                parts = [f"{name} n={n} true kappa {tk:.3f} undefined {100 * und:.1f}%"]
                for m in ("bca", "pct", "wald", "wald_z", "boot_t_z"):
                    lo = np.array([r[m][0] for r in rs], float)
                    hi = np.array([r[m][1] for r in rs], float)
                    cov = np.mean((lo <= tk) & (tk <= hi))
                    w = np.nanmean(hi - lo)
                    parts.append(f"{m} {100 * cov:.1f} (w {w:.2f})")
                lo = np.array([r["ac1_pct"][0] for r in rs])
                hi = np.array([r["ac1_pct"][1] for r in rs])
                parts.append(
                    f"| AC1 true {ta:.3f} pct {100 * np.mean((lo <= ta) & (ta <= hi)):.1f} (w {np.mean(hi - lo):.2f})"
                )
                print("  ".join(parts), flush=True)
