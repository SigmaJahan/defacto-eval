"""Distribution drift and stability metrics for production monitoring.

Population Stability Index (PSI) and the two-sample Kolmogorov-Smirnov (KS)
statistic are the two shift measures used most often in model risk management.
PSI summarizes how a score distribution moved between a reference window and a
monitoring window. KS tests whether the two samples could come from the same
distribution. Both run on NumPy only.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .._validate import (
    InputError,
    check_choice,
    check_fraction,
    check_int,
    check_nonnegative,
    finite_rows,
    numeric_array,
)


def _sample(values: ArrayLike, name: str, nan_policy: str) -> tuple[np.ndarray, int]:
    """Validate one sample. Returns the finite values and how many were dropped."""
    a = numeric_array(values, name)
    clean, dropped = finite_rows({name: a}, nan_policy=nan_policy)
    a = clean[name]
    if a.size == 0:
        raise InputError(f"{name} has no finite values")
    return a, int(dropped.size)


def _psi_band(psi: float) -> str:
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_shift"


def _psi_values(e_hist: np.ndarray, a_hist: np.ndarray, epsilon: float) -> np.ndarray:
    """PSI per row of ``a_hist`` against one reference histogram."""
    k = e_hist.shape[-1]
    e_prop = (e_hist + epsilon) / (e_hist.sum() + epsilon * k)
    n_a = a_hist.sum(axis=-1, keepdims=True)
    a_prop = (a_hist + epsilon) / (n_a + epsilon * k)
    return ((a_prop - e_prop) * np.log(a_prop / e_prop)).sum(axis=-1)


def _psi_null_p(
    e_hist: np.ndarray, n_a: int, observed: float, epsilon: float, n_sim: int, seed: int
) -> tuple[float, float]:
    """P-value of an observed PSI when both samples share one distribution.

    Given the reference histogram, the share of the common distribution in
    each bin is drawn from Dirichlet(reference counts + 1 / bins), and the
    monitoring counts from a multinomial with those shares. With bin edges at
    reference order statistics on continuous data, the bin shares follow a
    Dirichlet whose parameters sum to n + 1, which these parameters match.
    The test then holds its level at small sample sizes. An earlier prior of
    counts + 0.5 summed to n + bins / 2, gave too narrow a null and raised
    false alarms in 7.6% of runs at n = 30 with 10 bins (5.75% now, 2,000
    seeds). Each simulation costs one draw per bin, whatever the number of
    rows.

    Returns the Monte Carlo p-value and the median PSI under no shift.
    """
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet(e_hist + 1.0 / e_hist.size, n_sim)
    sims = rng.multinomial(n_a, shares).astype(float)
    null = _psi_values(e_hist.astype(float), sims, epsilon)
    p = (1.0 + float(np.sum(null >= observed - 1e-12))) / (n_sim + 1.0)
    return p, float(np.median(null))


def _quantile_bins(exp: np.ndarray, act: np.ndarray, bins: int):
    """Bins at the reference sample's quantiles, open at both ends.

    Returns bin indices for both samples and (lower, upper) bounds per bin,
    with ``None`` for the open ends. Tied quantiles merge into one bin.
    """
    qs = np.arange(1, bins) / bins
    cuts = np.unique(np.quantile(exp, qs, method="inverted_cdf"))
    # A cut at the reference maximum would leave an empty top bin.
    cuts = cuts[cuts < exp.max()]
    e_idx = np.searchsorted(cuts, exp, side="left")
    a_idx = np.searchsorted(cuts, act, side="left")
    lowers = [None] + [float(c) for c in cuts]
    uppers = [float(c) for c in cuts] + [None]
    return e_idx, a_idx, list(zip(lowers, uppers, strict=True))


def _uniform_bins(exp: np.ndarray, act: np.ndarray, bins: int):
    """Fixed-width bins over the combined range of both samples."""
    lo = min(float(exp.min()), float(act.min()))
    hi = max(float(exp.max()), float(act.max()))
    edges = np.linspace(lo, hi, bins + 1)
    e_idx = np.clip(np.searchsorted(edges, exp, side="right") - 1, 0, bins - 1)
    a_idx = np.clip(np.searchsorted(edges, act, side="right") - 1, 0, bins - 1)
    bounds = [(float(edges[i]), float(edges[i + 1])) for i in range(bins)]
    return e_idx, a_idx, bounds


def psi(
    expected: ArrayLike,
    actual: ArrayLike,
    bins: int = 10,
    epsilon: float = 1e-6,
    nan_policy: str = "raise",
    binning: str = "quantile",
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 0,
) -> dict:
    """Population Stability Index between a reference and a monitoring sample.

    With ``binning="quantile"`` (the default) the bin edges are the reference
    sample's quantiles, so each bin holds about the same share of reference
    values and the first and last bins are open-ended. One extreme value then
    cannot stretch the bins and hide a shift in the bulk of the data. Tied
    quantiles, as in discrete scores, merge into fewer bins.
    ``binning="uniform"`` uses fixed-width bins over the combined range of both
    samples, the method before version 0.3.

    The epsilon term prevents log-of-zero; the per-bin proportions are
    renormalized so they still sum to one.

    Thresholds follow credit-risk practice: below 0.10 is stable, 0.10 to 0.25
    is a moderate shift worth review, and 0.25 or above is a significant shift.
    ``band`` reports that reading. With small samples, sampling variability alone
    pushes PSI past these thresholds (a median near 0.36 for two samples of 50
    with 10 bins), so the function also tests whether the PSI exceeds what
    two samples of these sizes from one distribution produce. ``p_value`` is
    that test, by ``n_sim`` simulations (see :func:`_psi_null_p`), and
    ``chance_psi`` is the median PSI under no shift. ``verdict`` equals ``band``
    when the PSI is stable or ``p_value <= alpha``, and ``"not_significant"``
    otherwise.

    A NaN or infinite value raises an error unless ``nan_policy="omit"``,
    which drops it from its own sample and reports the count.
    """
    exp, drop_e = _sample(expected, "expected", nan_policy)
    act, drop_a = _sample(actual, "actual", nan_policy)
    check_int(bins, "bins", 2)
    check_choice(binning, "binning", ("quantile", "uniform"))
    check_fraction(alpha, "alpha")
    check_int(n_sim, "n_sim", 1)
    if not epsilon > 0:
        raise InputError(f"epsilon must be positive, got {epsilon!r}")
    n_e = exp.size
    n_a = act.size
    base = {
        "n_expected": n_e,
        "n_actual": n_a,
        "n_dropped_expected": drop_e,
        "n_dropped_actual": drop_a,
        "binning": binning,
        "alpha": alpha,
    }

    if float(exp.min()) == float(exp.max()) and binning == "quantile":
        # A constant reference has no quantiles to bin by.
        binning = base["binning"] = "uniform"
    if max(float(exp.max()), float(act.max())) <= min(float(exp.min()), float(act.min())):
        return {
            "psi": 0.0,
            "verdict": "stable",
            "band": "stable",
            "p_value": 1.0,
            "chance_psi": 0.0,
            **base,
            "bins": [],
        }

    if binning == "quantile":
        e_idx, a_idx, bounds = _quantile_bins(exp, act, bins)
    else:
        e_idx, a_idx, bounds = _uniform_bins(exp, act, bins)
    k = len(bounds)
    e_hist = np.bincount(e_idx, minlength=k)
    a_hist = np.bincount(a_idx, minlength=k)
    e_prop = (e_hist + epsilon) / (n_e + epsilon * k)
    a_prop = (a_hist + epsilon) / (n_a + epsilon * k)

    contribution = (a_prop - e_prop) * np.log(a_prop / e_prop)
    value = float(contribution.sum())
    p_value, chance = _psi_null_p(e_hist, n_a, value, epsilon, n_sim, seed)
    band = _psi_band(value)
    verdict = band if (band == "stable" or p_value <= alpha) else "not_significant"

    table = [
        {
            "bin": i,
            "lower": bounds[i][0],
            "upper": bounds[i][1],
            "expected_count": int(e_hist[i]),
            "actual_count": int(a_hist[i]),
            "expected_pct": float(e_prop[i]),
            "actual_pct": float(a_prop[i]),
            "contribution": float(contribution[i]),
        }
        for i in range(k)
    ]

    return {
        "psi": value,
        "verdict": verdict,
        "band": band,
        "p_value": p_value,
        "chance_psi": chance,
        **base,
        "bins": table,
    }


def _kolmogorov_sf(x: float) -> float:
    """Kolmogorov survival function Q_ks(x), evaluated by its series expansion."""
    if x <= 0.0:
        return 1.0
    if x > 5.0:
        return 0.0
    total = 0.0
    for k in range(1, 100000):
        term = (-1.0) ** (k - 1) * math.exp(-2.0 * k * k * x * x)
        total += term
        if abs(term) < 1e-14 * max(1.0, abs(total)):
            break
    return float(np.clip(2.0 * total, 0.0, 1.0))


KS_PERMUTATION_MAX_N = 20_000


def _ks_permutation_p(
    pooled: np.ndarray, n: int, d_obs: float, n_permutations: int, seed: int
) -> float:
    """Monte Carlo p-value of KS ``D`` from shuffling the pooled sample.

    Tied values form one block, so the comparison happens only where the
    pooled sample changes value, as it does for the observed statistic.
    """
    total = pooled.size
    m = total - n
    order = np.sort(pooled)
    ends = np.r_[np.nonzero(np.diff(order))[0], total - 1]
    rng = np.random.default_rng(seed)
    base = np.zeros(total, dtype=np.int32)
    base[:n] = 1
    chunk = max(1, 2_000_000 // total)
    count = 0
    done = 0
    while done < n_permutations:
        b = min(chunk, n_permutations - done)
        lab = rng.permuted(np.tile(base, (b, 1)), axis=1)
        cx = np.cumsum(lab, axis=1)[:, ends]
        pos = ends + 1
        diff = np.abs(cx / n - (pos - cx) / m)
        count += int((diff.max(axis=1) >= d_obs - 1e-12).sum())
        done += b
    return (1 + count) / (n_permutations + 1)


def ks_two_sample(
    expected: ArrayLike,
    actual: ArrayLike,
    nan_policy: str = "raise",
    alpha: float = 0.05,
    min_effect: float = 0.1,
    method: str = "auto",
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict:
    """Two-sample Kolmogorov-Smirnov test of whether two samples differ.

    ``method`` picks the p-value. ``"asymptotic"`` uses the Kolmogorov
    distribution, which is accurate for large samples of continuous values.
    With ties (such as Likert scores) or small samples it is far too
    conservative: at n = 10, or on 5-point scores, it rejected 0.1% to 1.25%
    of the time at a nominal 5%. ``"permutation"`` shuffles the pooled sample
    ``n_permutations`` times and counts how often ``D`` is at least as large.
    ``"auto"`` (the default) uses the permutation test when the samples share
    any tied value or the smaller one has fewer than 1,000 values, as long as
    the pooled size is at most 20,000, and the asymptotic test otherwise.
    Above that size the asymptotic p-value stays conservative on tied data,
    and ``min_effect`` on ``D`` decides the flag.
    ``p_method`` says which one ran.

    With a million rows per sample, a shift of 0.01 standard deviations is
    statistically significant. ``D`` itself is the effect size, the largest
    gap between the two cumulative distributions. ``flagged`` requires both
    ``p_value < alpha`` and ``D >= min_effect``. The default 0.1 matches a
    shift of about a quarter of a standard deviation in a normal score, which
    is near where PSI on 10 bins reaches its 0.1 review threshold.
    """
    exp, drop_e = _sample(expected, "expected", nan_policy)
    act, drop_a = _sample(actual, "actual", nan_policy)
    check_fraction(alpha, "alpha")
    check_nonnegative(min_effect, "min_effect")
    check_choice(method, "method", ("auto", "asymptotic", "permutation"))
    check_int(n_permutations, "n_permutations", 1)
    n = exp.size
    m = act.size

    pooled = np.concatenate([exp, act])
    points = np.unique(pooled)
    fx = np.searchsorted(np.sort(exp), points, side="right") / n
    fy = np.searchsorted(np.sort(act), points, side="right") / m
    d = float(np.max(np.abs(fx - fy)))
    scaled = math.sqrt(n * m / (n + m)) * d

    tied = points.size < pooled.size
    if method == "auto":
        small_or_tied = tied or min(n, m) < 1000
        method = (
            "permutation" if small_or_tied and pooled.size <= KS_PERMUTATION_MAX_N else "asymptotic"
        )
    if method == "permutation":
        p_value = _ks_permutation_p(pooled, n, d, n_permutations, seed)
    else:
        p_value = _kolmogorov_sf(scaled)

    return {
        "d": d,
        "scaled": scaled,
        "p_value": p_value,
        "p_method": method,
        "ties": bool(tied),
        "n_expected": n,
        "n_actual": m,
        "n_dropped_expected": drop_e,
        "n_dropped_actual": drop_a,
        "alpha": alpha,
        "min_effect": min_effect,
        "significant": p_value < alpha,
        "flagged": bool(p_value < alpha and d >= min_effect),
    }


def distribution_drift(
    expected: ArrayLike,
    actual: ArrayLike,
    bins: int = 10,
    epsilon: float = 1e-6,
    nan_policy: str = "raise",
    binning: str = "quantile",
    alpha: float = 0.05,
    ks_min_effect: float = 0.1,
    seed: int = 0,
) -> dict:
    """Combined drift report: PSI plus the two-sample KS statistic."""
    return {
        "psi": psi(
            expected,
            actual,
            bins=bins,
            epsilon=epsilon,
            nan_policy=nan_policy,
            binning=binning,
            alpha=alpha,
            seed=seed,
        ),
        "ks": ks_two_sample(
            expected,
            actual,
            nan_policy=nan_policy,
            alpha=alpha,
            min_effect=ks_min_effect,
            seed=seed,
        ),
    }
