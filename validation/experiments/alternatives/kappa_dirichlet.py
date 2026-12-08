# ruff: noqa: E402
"""Dirichlet posterior intervals for kappa against BCa at low prevalence.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/kappa_dirichlet.py

Draw the cell probabilities of the confusion table from Dirichlet(counts + a)
and take the 2.5% and 97.5% quantiles of kappa. a = 0.5 (Jeffreys) and
a = 1 (uniform), a = 2 / cells (total prior mass 2, which is Jeffreys for
a 2-by-2 table) and Perks, a = 1 / cells. Two combinations with BCa: the wider of BCa and Jeffreys
("union"), and Jeffreys only when the rarest label appears fewer than 10
times in gold or judge ("switch10"). The same scenarios and seeds as
kappa_prev.py.
"""

import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
from multiprocessing import Pool

import numpy as np
from kappa_prev import kappa_of, table

from defacto.judge import agreement

D = 4000


def one(args):
    P, n, seed = args
    rng = np.random.default_rng(seed)
    k = P.shape[0]
    T = rng.multinomial(n, P.ravel()).reshape(k, k).astype(float)
    out = {}
    for name, a in (
        ("dir0.5", 0.5),
        ("dir1.0", 1.0),
        ("dir_2/cells", 2 / k**2),
        ("perks", 1 / k**2),
    ):
        Q = rng.dirichlet(T.ravel() + a, size=D).reshape(D, k, k)
        kb = kappa_of(Q)
        out[name] = tuple(np.nanquantile(kb, [0.025, 0.975]))
    if np.isfinite(kappa_of(T)):
        g, j = np.nonzero(T)
        gold, judge = [], []
        for x, y in zip(g, j, strict=False):
            gold += [int(x)] * int(T[x, y])
            judge += [int(y)] * int(T[x, y])
        ag = agreement(gold, judge, n_bootstrap=1000, seed=seed % 2**31)
        out["bca"] = (ag["ci_lower"], ag["ci_upper"])
    else:
        out["bca"] = (np.nan, np.nan)
    j5 = out["dir0.5"]
    b = out["bca"]
    out["union"] = (np.fmin(b[0], j5[0]), np.fmax(b[1], j5[1]))
    rare = min(T.sum(0).min(), T.sum(1).min())
    out["switch10"] = j5 if rare < 10 or not np.isfinite(b[0]) else b
    return out


if __name__ == "__main__":
    P_bal = np.full((3, 3), 0.25 / 6) + np.diag([0.75 / 3 - 0.25 / 6] * 3)
    P_bal /= P_bal.sum()
    scen = {
        "prev0.1": table(0.1, 0.7, 0.95),
        "prev0.05": table(0.05, 0.7, 0.95),
        "balanced3": P_bal,
        "kappa0.9": np.array([[0.475, 0.025], [0.025, 0.475]]),
    }
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name, P in scen.items():
            tk = float(kappa_of(P))
            for n in (30, 50, 100, 300):
                seeds = [zlib.crc32(f"{name}-{n}-{r}".encode()) for r in range(2000)]
                rs = pool.map(one, [(P, n, s) for s in seeds], chunksize=20)
                parts = [f"{name} n={n} true {tk:.3f}"]
                for m in ("bca", "dir0.5", "dir_2/cells", "perks", "union", "switch10"):
                    lo = np.array([r[m][0] for r in rs], float)
                    hi = np.array([r[m][1] for r in rs], float)
                    parts.append(
                        f"{m} {100 * np.mean((lo <= tk) & (tk <= hi)):.1f} (w {np.nanmean(hi - lo):.2f})"
                    )
                print("  ".join(parts), flush=True)
