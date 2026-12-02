"""Write null.dat, the ECE histogram in panel (b) of overview.tex.

Run from the repository root with ``python docs/figures/make_null.py``, then
build the figure with ``pdflatex overview.tex`` inside ``docs/figures``.
"""

import os

import numpy as np

from defacto.judge import ece
from defacto.judge.calibration import _bin_indices, _calibrated_ece_null

N, BINS, SIMS = 30, 15, 20_000

conf = np.random.default_rng(3).uniform(0.55, 0.95, N)
bins, _ = _bin_indices(conf, BINS, "equal_width")
null = _calibrated_ece_null(conf, bins, BINS, SIMS, 0)

rng = np.random.default_rng(105)
overconfident = (rng.random(N) < conf - 0.25).astype(int)
res = ece(conf, overconfident, n_sim=SIMS, seed=1)
print(f"share of calibrated judges above 0.10: {(null > 0.1).mean():.2f}")
print(f"95th percentile: {np.quantile(null, 0.95):.3f}")
print(f"overconfident judge: ECE {res['ece']:.3f}, p {res['p_value']:.3f}")

width = 0.015
counts, edges = np.histogram(null, bins=np.arange(0, 0.46, width))
density = counts / counts.sum() / width
path = os.path.join(os.path.dirname(__file__), "null.dat")
with open(path, "w") as f:
    f.write("x y\n")
    for x, y in zip(edges[:-1], density, strict=True):
        f.write(f"{x:.4f} {y:.4f}\n")
    f.write(f"{edges[-1]:.4f} 0\n")
