"""Agreement statistics for LLM judges and reward-model labels.

Cohen's kappa (unweighted, linear and quadratic weighted), Fleiss' kappa for
multiple raters, and cluster-bootstrap confidence intervals. Abstentions (a
judge refusing to answer) are excluded from the agreement computation and
reported separately.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from .._stats import cluster_bootstrap, t_ppf
from .._validate import InputError, check_choice, check_fraction, check_int, same_length

# Stands in for an abstention when abstentions are scored as errors.
ABSTAINED = "__defacto_abstained__"


def _label_index(labels: list, values) -> dict:
    """Map each label to its position, refusing data labels missing from ``labels``."""
    try:
        idx = {lab: i for i, lab in enumerate(labels)}
    except TypeError:
        raise InputError("labels must be hashable values such as strings or integers") from None
    missing = {v for v in values if v not in idx}
    if missing:
        raise InputError(
            f"the data contains label(s) {sorted(map(repr, missing))} that are not in labels"
        )
    return idx


def _sorted_labels(values) -> list:
    try:
        return sorted(set(values))
    except TypeError:
        try:
            return sorted(set(values), key=repr)
        except TypeError:
            raise InputError("labels must be hashable values such as strings or integers") from None


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(
        v, (bool, np.bool_)
    )


def _ordered_labels(values: list, weights: str | None) -> list:
    """Labels inferred from the data, refusing an order that may be wrong.

    Weighted kappa scores a disagreement by how far apart the two labels sit
    in ``labels``. Sorting text labels puts "high" before "low" before
    "medium", which gives the wrong distances, so weighted kappa needs the
    order from the caller unless every label is a number. With two labels
    the order does not change the result.
    """
    labels = _sorted_labels(values)
    if weights is not None and len(labels) > 2 and not all(_is_number(v) for v in labels):
        raise InputError(
            f"weights={weights!r} needs the label order. Pass labels=[...] from lowest to "
            "highest, for example labels=['low', 'medium', 'high']"
        )
    return labels


def _weight_matrix(k: int, kind: str) -> np.ndarray:
    i = np.arange(k)[:, None]
    j = np.arange(k)[None, :]
    d = np.abs(i - j)
    if kind == "linear":
        return 1.0 - d / (k - 1)
    if kind == "quadratic":
        return 1.0 - (d / (k - 1)) ** 2
    raise ValueError(f"unknown weight kind {kind!r}; use 'linear' or 'quadratic'")


def cohen_kappa(
    gold: Sequence,
    judge: Sequence,
    labels: Sequence | None = None,
    weights: str | None = None,
) -> float:
    """Cohen's kappa between two raters, excluding abstentions (``None`` values).

    ``weights`` may be ``None`` (unweighted), ``"linear"`` or ``"quadratic"``.
    Weighted kappa needs ``labels`` in order from lowest to highest unless
    every label is a number.
    Returns NaN when no item has both a gold label and a judge answer, and
    when both raters give every item one label. Chance agreement is then 1
    and kappa is 0/0, as in scikit-learn.
    """
    gold = list(gold)
    judge = list(judge)
    same_length(gold=gold, judge=judge)
    if weights is not None:
        check_choice(weights, "weights", ("linear", "quadratic"))
    pairs = [(g, j) for g, j in zip(gold, judge, strict=False) if g is not None and j is not None]
    if not pairs:
        return float("nan")
    g = [p[0] for p in pairs]
    j = [p[1] for p in pairs]
    if labels is None:
        labels = _ordered_labels(g + j, weights)
    labels = list(labels)
    k = len(labels)
    if k < 2:
        return float("nan")
    idx = _label_index(labels, g + j)
    cm = np.zeros((k, k), dtype=float)
    for a, b in zip(g, j, strict=False):
        cm[idx[a], idx[b]] += 1.0
    n = cm.sum()
    row = cm.sum(axis=1)
    col = cm.sum(axis=0)
    if weights is None:
        po = float(np.trace(cm) / n)
        pe = float((row @ col) / (n * n))
        return (po - pe) / (1.0 - pe) if pe < 1.0 else float("nan")
    w = _weight_matrix(k, weights)
    o = cm / n
    e = np.outer(row, col) / (n * n)
    num = float((w * o).sum())  # weighted observed agreement
    den = float((w * e).sum())  # weighted chance agreement
    return (num - den) / (1.0 - den) if den < 1.0 else float("nan")


def fleiss_kappa(ratings: Sequence[Sequence], labels: Sequence | None = None) -> float:
    """Fleiss' kappa for ``ratings`` of shape (n_subjects, n_raters)."""
    ratings = [list(r) for r in ratings]
    n = len(ratings)
    if n == 0:
        return 0.0
    m = len(ratings[0])
    if m < 2:
        raise ValueError("Fleiss' kappa requires at least two raters per subject")
    if labels is None:
        labels = sorted({v for r in ratings for v in r})
    labels = list(labels)
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    counts = np.zeros((n, k), dtype=float)
    for i, r in enumerate(ratings):
        if len(r) != m:
            raise ValueError("all subjects must have the same number of raters")
        for v in r:
            counts[i, idx[v]] += 1.0
    pi = (np.sum(counts**2, axis=1) - m) / (m * (m - 1))
    pbar = float(pi.mean())
    pj = counts.sum(axis=0) / (n * m)
    pe = float((pj**2).sum())
    return (pbar - pe) / (1.0 - pe) if pe < 1.0 else 0.0


def _pair_statistic(labels: Sequence | None, weights: str | None) -> Callable[[Sequence], float]:
    def stat(groups: Sequence) -> float:
        g: list = []
        j: list = []
        for grp in groups:
            for a, b in grp:
                g.append(a)
                j.append(b)
        return cohen_kappa(g, j, labels=labels, weights=weights)

    return stat


def _kappa_from_tables(tables: np.ndarray, k: int, weights: str | None) -> np.ndarray:
    """Cohen's kappa for each flattened k-by-k confusion table in ``tables``."""
    t = tables.reshape(-1, k, k)
    n = t.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        o = t / n[:, None, None]
        row = o.sum(axis=2)
        col = o.sum(axis=1)
        e = row[:, :, None] * col[:, None, :]
        if weights is None:
            po = np.trace(o, axis1=1, axis2=2)
            pe = np.trace(e, axis1=1, axis2=2)
        else:
            w = _weight_matrix(k, weights)
            po = (w * o).sum(axis=(1, 2))
            pe = (w * e).sum(axis=(1, 2))
        kappa = np.where(pe < 1.0, (po - pe) / np.where(pe < 1.0, 1.0 - pe, 1.0), 0.0)
    return np.where(n > 0, kappa, np.nan)


def _fast_kappa_path(groups: list, labels: list, weights: str | None) -> dict:
    """Per-cluster confusion tables for the vectorized bootstrap."""
    k = len(labels)
    if k < 2:
        return {}
    idx = {lab: i for i, lab in enumerate(labels)}
    feats = np.zeros((len(groups), k * k))
    for c, grp in enumerate(groups):
        for a, b in grp:
            feats[c, idx[a] * k + idx[b]] += 1.0
    return {"features": feats, "from_sums": lambda s: _kappa_from_tables(s, k, weights)}


MIN_CI_CLUSTERS = 30
MIN_CI_ITEMS = 100


def _ci_warning(n_units: int, n_items: int, clustered: bool) -> str | None:
    """A note when the bootstrap interval is likely to be too narrow."""
    if clustered and n_units < MIN_CI_CLUSTERS:
        return (
            f"The interval resamples {n_units} clusters. With fewer than "
            f"{MIN_CI_CLUSTERS}, a 95% interval covered 90% of the time with 5 "
            "clusters and 93% with 10 in our simulation study."
        )
    if n_items < MIN_CI_ITEMS:
        return (
            f"The interval comes from {n_items} items. With fewer than {MIN_CI_ITEMS}, a "
            "95% bootstrap interval for kappa covered as little as 67% of the time in "
            "our simulation study (prevalence 0.05). The default Dirichlet interval "
            "covered at least 93%."
        )
    return None


def _dirichlet_interval(
    pairs: list, labels: list, weights: str | None, draws: int, seed: int, alpha: float
) -> tuple[float, float, float]:
    """Posterior interval for kappa from Dirichlet draws of the confusion table.

    The prior adds 2 / k**2 to each of the k-by-k cells, a total mass of 2,
    which is the Jeffreys prior for a 2-by-2 table. Adding the per-cell Jeffreys
    value 0.5 to each cell of a 3-by-3 table pulled kappa toward 0 and covered
    89% at n = 30 (validation/results/study/alternatives/kappa_dirichlet.txt).
    """
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros(k * k)
    for a, b in pairs:
        cm[idx[a] * k + idx[b]] += 1.0
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(cm + 2.0 / k**2, size=draws)
    kb = _kappa_from_tables(q, k, weights)
    kb = kb[np.isfinite(kb)]
    lo, hi = np.quantile(kb, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float(np.std(kb))


def _jackknife_t(groups: list, stat, alpha: float) -> tuple[float, float]:
    """Leave-one-cluster-out jackknife interval with a t quantile on K - 1 df."""
    k = len(groups)
    full = stat(groups)
    loo = np.array([stat(groups[:i] + groups[i + 1 :]) for i in range(k)], dtype=float)
    loo = loo[np.isfinite(loo)]
    if loo.size < 2 or not np.isfinite(full):
        return float("nan"), float("nan")
    se = float(np.sqrt((loo.size - 1) / loo.size * np.sum((loo - loo.mean()) ** 2)))
    t = t_ppf(1 - alpha / 2, k - 1)
    return float(full - t * se), float(min(1.0, full + t * se))


def agreement(
    gold: Sequence,
    judge: Sequence,
    labels: Sequence | None = None,
    weights: str | None = None,
    clusters: Sequence | None = None,
    ci: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    method: str = "auto",
) -> dict:
    """Agreement between a judge and ground-truth labels.

    Parameters
    ----------
    gold, judge:
        Parallel label sequences. ``None`` in ``judge`` is an abstention and is
        excluded from the kappa computation.
    labels:
        Category labels. Inferred from the data when omitted.
    weights:
        ``None``, ``"linear"`` or ``"quadratic"``. Weighted kappa needs
        ``labels`` in order from lowest to highest unless every label is a
        number.
    clusters:
        Optional cluster ids (one per row) for cluster bootstrap. When omitted,
        items are treated as independent, and the default interval is the
        Dirichlet posterior interval (see ``method``).
    ci:
        Whether to compute an interval for kappa (see ``method``).
    n_bootstrap, seed, alpha:
        Draws, seed and level of the interval.
    method:
        ``"auto"`` (default), ``"dirichlet"``, or a bootstrap method of
        :func:`defacto._stats.cluster_bootstrap` (``"bca"``, ``"percentile"``,
        ``"basic"``). ``"auto"`` uses ``"dirichlet"`` without clusters and
        ``"bca"`` with them. The Dirichlet interval draws the confusion table
        from its posterior under a Dirichlet prior with total mass 2 (Jeffreys
        for a 2-by-2 table) and takes quantiles of kappa. In our simulation
        study (validation/results/study/kappa_coverage.json) its coverage was
        93.3% to 96.4% in every setting from n = 30 to 1,000, where BCa fell to
        88.5% at prevalence 0.1 and 66.7% at prevalence 0.05 with 30 items.

    Returns
    -------
    dict with ``kappa``, ``po``, ``pe``, ``n_pairs``, ``n_total``,
    ``n_abstained``, ``labels`` and (when ``ci``) ``ci_lower``/``ci_upper``.
    ``ci_method`` names the interval used. ``ci_bootstrap`` is the bootstrap
    interval before either adjustment below.
    With 3 to 29 clusters the interval is widened to the cluster
    jackknife-t interval, reported as ``ci_jackknife_t``.
    When every answered item agrees, ``ci_lower`` comes from the exact
    binomial bound on agreement (``ci_exact_bound`` is then ``True``), since
    the bootstrap interval would be [1, 1].
    ``ci_warning`` explains when a bootstrap interval is likely too narrow,
    with fewer than 30 clusters or fewer than 100 answered items.
    When the judge abstains on any item with a gold label (and ``weights`` is
    ``None``), it also has ``kappa_abstain_as_error`` and
    ``accuracy_abstain_as_error``, which count each abstention as a wrong
    answer, with ``abstain_as_error_ci_lower``/``_upper`` when ``ci``.
    """
    gold = list(gold)
    judge = list(judge)
    n_total = same_length(gold=gold, judge=judge, clusters=clusters)
    if weights is not None:
        check_choice(weights, "weights", ("linear", "quadratic"))
    check_fraction(alpha, "alpha")
    if ci:
        check_int(n_bootstrap, "n_bootstrap", 1)
    clustered = clusters is not None
    clusters = list(range(n_total)) if clusters is None else list(clusters)

    by_cluster: dict = defaultdict(list)
    by_cluster_all: dict = defaultdict(list)
    for g, j, c in zip(gold, judge, clusters, strict=False):
        if g is None:
            continue
        by_cluster_all[c].append((g, ABSTAINED if j is None else j))
        if j is not None:
            by_cluster[c].append((g, j))
    groups = list(by_cluster.values())

    pairs = [p for grp in groups for p in grp]
    if labels is None:
        labels = _ordered_labels([p[0] for p in pairs] + [p[1] for p in pairs], weights)
    labels = list(labels)
    _label_index(labels, [p[0] for p in pairs] + [p[1] for p in pairs])

    stat = _pair_statistic(labels, weights)
    kappa = stat(groups)

    result: dict = {
        "kappa": kappa,
        "n_pairs": len(pairs),
        "n_total": n_total,
        "n_abstained": n_total - len(pairs),
        "labels": labels,
    }
    if labels and len(pairs):
        g_arr = [p[0] for p in pairs]
        j_arr = [p[1] for p in pairs]
        idx = {lab: i for i, lab in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), dtype=float)
        for a, b in zip(g_arr, j_arr, strict=False):
            cm[idx[a], idx[b]] += 1.0
        n = cm.sum()
        row = cm.sum(axis=1)
        col = cm.sum(axis=0)
        result["po"] = float(np.trace(cm) / n)
        result["pe"] = float((row @ col) / (n * n))
    else:
        result["po"] = float("nan")
        result["pe"] = float("nan")

    if pairs and not np.isfinite(kappa):
        result["kappa_undefined"] = True
    if method == "auto":
        method = "bca" if clustered else "dirichlet"
    check_choice(method, "method", ("dirichlet", "bca", "percentile", "basic"))
    if method == "dirichlet" and clustered:
        raise InputError(
            "method='dirichlet' treats items as independent. Use a bootstrap method with clusters."
        )
    if ci and pairs and np.isfinite(kappa) and method == "dirichlet":
        lo, hi, se = _dirichlet_interval(pairs, labels, weights, n_bootstrap, seed, alpha)
        result.update(ci_lower=lo, ci_upper=hi, ci_se=se, ci_method="dirichlet")
    elif ci and pairs and np.isfinite(kappa):
        ci_res = cluster_bootstrap(
            groups,
            stat,
            n_bootstrap=n_bootstrap,
            seed=seed,
            alpha=alpha,
            method=method,
            **_fast_kappa_path(groups, labels, weights),
        )
        result["ci_lower"] = ci_res["lower"]
        result["ci_upper"] = ci_res["upper"]
        result["ci_se"] = ci_res["se"]
        result["ci_method"] = method
        result["ci_bootstrap"] = [ci_res["lower"], ci_res["upper"]]
        # When every answered item agrees, every bootstrap resample agrees too
        # and the interval collapses to [1, 1]. Bound the observed agreement
        # with the exact binomial (Clopper-Pearson) limit over the resampled
        # units instead, and map it to kappa with pe held at its observed value.
        pe = result["pe"]
        if weights is None and result["po"] == 1.0 and pe < 1.0:
            po_lower = (alpha / 2) ** (1.0 / len(groups))
            result["ci_lower"] = min(result["ci_lower"], (po_lower - pe) / (1.0 - pe))
            result["ci_upper"] = 1.0
            result["ci_exact_bound"] = True
        # With few clusters the cluster bootstrap under-covers (84% at 5
        # clusters). The leave-one-cluster-out jackknife with a t quantile on
        # K - 1 degrees of freedom covered 91% at 5 clusters
        # (validation/results/study/alternatives/kappa_alt.txt), so the
        # interval takes the wider endpoint of the two.
        if clustered and 3 <= len(groups) < MIN_CI_CLUSTERS:
            lo_j, hi_j = _jackknife_t(groups, stat, alpha)
            if np.isfinite(lo_j) and np.isfinite(hi_j):
                result["ci_lower"] = min(result["ci_lower"], lo_j)
                result["ci_upper"] = max(result["ci_upper"], hi_j)
                result["ci_jackknife_t"] = [lo_j, hi_j]
        warning = _ci_warning(len(groups), len(pairs), clustered)
        if warning:
            result["ci_warning"] = warning

    # A judge that abstains on the items it would get wrong looks perfect on
    # the items it answers. Scoring each abstention as a wrong answer, an
    # extra category that never matches gold, shows that cost.
    n_gold_abstained = sum(len(v) for v in by_cluster_all.values()) - len(pairs)
    if n_gold_abstained and weights is None:
        groups_all = list(by_cluster_all.values())
        stat_all = _pair_statistic(labels + [ABSTAINED], None)
        result["kappa_abstain_as_error"] = stat_all(groups_all)
        correct = sum(1 for grp in groups_all for g, j in grp if g == j)
        result["accuracy_abstain_as_error"] = correct / sum(len(v) for v in groups_all)
        if ci:
            ci_all = cluster_bootstrap(
                groups_all,
                stat_all,
                n_bootstrap=n_bootstrap,
                seed=seed,
                alpha=alpha,
                method="bca" if method == "dirichlet" else method,
                **_fast_kappa_path(groups_all, labels + [ABSTAINED], None),
            )
            result["abstain_as_error_ci_lower"] = ci_all["lower"]
            result["abstain_as_error_ci_upper"] = ci_all["upper"]
    return result
