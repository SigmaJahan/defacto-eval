"""Dependency-free statistics used across DeFacto.

Everything here is implemented on NumPy plus the Python standard library so the
package has exactly one hard dependency and every number it emits is
reproducible and auditable. The normal-distribution quantiles use
``statistics.NormalDist`` (standard library) rather than SciPy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

_NORMAL = NormalDist()


def norm_ppf(p: float) -> float:
    """Inverse normal CDF (quantile function) via the standard library."""
    return float(_NORMAL.inv_cdf(p))


def norm_cdf(x: float) -> float:
    """Normal CDF via the standard library."""
    return float(_NORMAL.cdf(x))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (Wilson-Hilferty approximation)."""
    if df <= 0:
        return float("nan")
    if x <= 0:
        return 1.0
    k = float(df)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
    return 1.0 - norm_cdf(z)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for num in (
            m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(x: float, df: float) -> float:
    """CDF of Student's t with ``df`` degrees of freedom."""
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + x * x))
    return 1.0 - tail if x >= 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t, by bisection on :func:`t_cdf`."""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def pearson(x: ArrayLike, y: ArrayLike) -> float:
    """Pearson correlation coefficient."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.size == 0:
        raise ValueError("x and y must be non-empty arrays of equal length")
    xm = xa - xa.mean()
    ym = ya - ya.mean()
    den = float(np.sqrt((xm * xm).sum() * (ym * ym).sum()))
    if den == 0.0:
        return 0.0
    return float((xm * ym).sum() / den)


def rankdata(a: ArrayLike) -> np.ndarray:
    """Return average ranks (ties get the mean of their ranks), SciPy-style."""
    aa = np.asarray(a, dtype=float)
    n = aa.size
    if n == 0:
        return np.empty(0, dtype=float)
    sorter = np.argsort(aa, kind="mergesort")
    sorted_a = aa[sorter]
    obs = np.r_[True, sorted_a[1:] != sorted_a[:-1]]
    starts = np.nonzero(obs)[0]
    ranks = np.empty(n, dtype=float)
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < starts.size else n
        ranks[sorter[start:end]] = (start + end + 1) / 2.0
    return ranks


def spearman(x: ArrayLike, y: ArrayLike) -> float:
    """Spearman rank correlation coefficient."""
    return pearson(rankdata(x), rankdata(y))


def _quantile(a: np.ndarray, q: float) -> float:
    return float(np.quantile(a, q))


def cluster_bootstrap(
    groups: Sequence,
    statistic: Callable[[Sequence], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
    method: str = "bca",
    features: np.ndarray | None = None,
    from_sums: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Bootstrap a statistic by resampling whole clusters (groups) with replacement.

    Cluster resampling keeps within-cluster dependence, which an item-level
    bootstrap ignores (for example, multiple annotations per annotator,
    multiple items per program or per prompt family). With few clusters it
    still under-covers (see :func:`defacto.judge.agreement.agreement`).

    Parameters
    ----------
    groups:
        The atomic sampling units. Each element is handed unchanged to
        ``statistic``; the statistic must accept a list of groups and return a
        scalar (typically it flattens the groups and computes an estimator).
    statistic:
        Callable ``statistic(list_of_groups) -> float``.
    n_bootstrap:
        Number of bootstrap resamples.
    alpha:
        Two-sided confidence level is ``1 - alpha``.
    seed:
        RNG seed for reproducibility.
    method:
        ``"bca"`` (bias-corrected and accelerated), ``"percentile"``, or
        ``"basic"``.
    features, from_sums:
        Optional fast path for a statistic that depends only on sums over
        clusters, such as kappa from a confusion table. ``features`` holds one
        row per group and ``from_sums`` maps an array of summed rows to the
        statistic for each row. Each resample then costs one matrix product,
        and the BCa jackknife subtracts one group's row from the total. The
        resamples are the same as on the slow path, so the interval is the
        same up to rounding.

    Returns
    -------
    dict
        Keys: ``estimate``, ``lower``, ``upper``, ``se``, ``bias``, ``n``,
        ``method``, ``alpha``.
    """
    groups = list(groups)
    n = len(groups)
    if n == 0:
        raise ValueError("cluster_bootstrap requires at least one group")
    rng = np.random.default_rng(seed)
    observed = float(statistic(groups))
    sums_fn = from_sums if features is not None else None
    F = np.asarray(features, dtype=float) if features is not None else None

    if sums_fn is not None and F is not None:
        boot = sums_fn(_resampled_sums(F, n_bootstrap, rng)).astype(float)
    else:
        boot = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            sample = [groups[i] for i in rng.integers(0, n, size=n)]
            boot[b] = statistic(sample)

    se = float(boot.std(ddof=1))
    bias = float(boot.mean() - observed)

    if method == "percentile":
        lower = _quantile(boot, alpha / 2.0)
        upper = _quantile(boot, 1.0 - alpha / 2.0)
    elif method == "basic":
        lower = 2.0 * observed - _quantile(boot, 1.0 - alpha / 2.0)
        upper = 2.0 * observed - _quantile(boot, alpha / 2.0)
    elif method == "bca":
        if sums_fn is not None and F is not None:
            jack = sums_fn(F.sum(axis=0)[None, :] - F).astype(float)
        else:
            jack = _jackknife(groups, statistic, seed)
        lower, upper = _bca(boot, observed, jack, alpha)
    else:
        raise ValueError(f"unknown method {method!r}")

    return {
        "estimate": observed,
        "lower": lower,
        "upper": upper,
        "se": se,
        "bias": bias,
        "n": n,
        "n_bootstrap": n_bootstrap,
        "method": method,
        "alpha": alpha,
    }


def _resampled_sums(features: np.ndarray, n_bootstrap: int, rng) -> np.ndarray:
    """Column sums of ``features`` over each cluster resample.

    Draws the same indices as resampling one list at a time, turns each
    resample into counts per group, and multiplies the counts by the rows.
    """
    n = features.shape[0]
    out = np.empty((n_bootstrap, features.shape[1]))
    chunk = max(1, 4_000_000 // n)
    for start in range(0, n_bootstrap, chunk):
        b = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(b, n))
        flat = (idx + (np.arange(b) * n)[:, None]).ravel()
        counts = np.bincount(flat, minlength=b * n).reshape(b, n)
        out[start : start + b] = counts @ features
    return out


JACKKNIFE_MAX_UNITS = 1000


def _jackknife(groups: list, statistic: Callable[[Sequence], float], seed) -> np.ndarray:
    """Leave-one-out values of ``statistic`` for the BCa acceleration.

    With more than ``JACKKNIFE_MAX_UNITS`` groups, the groups are split at
    random into that many blocks and one block is left out at a time. The
    acceleration is a ratio of the third to the 1.5th power of the second
    moment of the jackknife values, and both moments add over the groups in a
    block, so the blocked estimate targets the same value. The cost drops
    from n evaluations on n groups to 1,000.
    """
    n = len(groups)
    if n <= JACKKNIFE_MAX_UNITS:
        units = [[i] for i in range(n)]
    else:
        order = np.random.default_rng(seed).permutation(n)
        units = [list(b) for b in np.array_split(order, JACKKNIFE_MAX_UNITS)]
    jack = np.empty(len(units), dtype=float)
    for u, drop in enumerate(units):
        dropped = set(drop)
        jack[u] = statistic([g for i, g in enumerate(groups) if i not in dropped])
    return jack


def _bca(boot, observed, jack, alpha):
    """Bias-corrected and accelerated (BCa) interval from bootstrap replicates."""
    p0 = float(np.mean(boot < observed))
    # Guard against degenerate bootstrap distributions at the tails.
    p0 = min(max(p0, 1.0 / (2.0 * boot.size)), 1.0 - 1.0 / (2.0 * boot.size))
    z0 = norm_ppf(p0)

    theta_dot = float(jack.mean())
    centered = theta_dot - jack
    num = float(np.sum(centered**3))
    den = float(6.0 * (np.sum(centered**2) ** 1.5))
    accel = num / den if den != 0.0 else 0.0

    za = norm_ppf(alpha / 2.0)
    zb = norm_ppf(1.0 - alpha / 2.0)
    al1 = norm_cdf(z0 + (z0 + za) / (1.0 - accel * (z0 + za)))
    al2 = norm_cdf(z0 + (z0 + zb) / (1.0 - accel * (z0 + zb)))
    al1 = float(np.clip(al1, 0.0, 1.0))
    al2 = float(np.clip(al2, 0.0, 1.0))
    return _quantile(boot, al1), _quantile(boot, al2)


def permutation_test(
    statistic: Callable[[ArrayLike, ArrayLike], float],
    x: ArrayLike,
    y: ArrayLike,
    n_permutations: int = 1000,
    seed: int | None = 0,
    alternative: str = "greater",
) -> dict:
    """Permutation test of ``statistic(x, y)`` against a label-shuffled null.

    ``alternative`` is ``"greater"``, ``"less"`` or ``"two-sided"``. The p-value
    is the standard Monte Carlo ``(1 + count) / (n_permutations + 1)`` so it can
    never report an exact zero.
    """
    xa = np.asarray(x)
    ya = np.asarray(y)
    if len(xa) != len(ya):
        raise ValueError("x and y must have equal length")
    rng = np.random.default_rng(seed)
    observed = float(statistic(xa, ya))
    nulls = np.empty(n_permutations, dtype=float)
    for p in range(n_permutations):
        nulls[p] = statistic(xa, rng.permutation(ya))

    if alternative == "greater":
        count = int(np.sum(nulls >= observed))
    elif alternative == "less":
        count = int(np.sum(nulls <= observed))
    elif alternative == "two-sided":
        center = float(nulls.mean())
        count = int(np.sum(np.abs(nulls - center) >= np.abs(observed - center)))
    else:
        raise ValueError(f"unknown alternative {alternative!r}")

    return {
        "observed": observed,
        "p_value": (1.0 + count) / (n_permutations + 1.0),
        "null_mean": float(nulls.mean()),
        "null_std": float(nulls.std(ddof=1)) if n_permutations > 1 else 0.0,
        "n_permutations": n_permutations,
        "alternative": alternative,
    }
