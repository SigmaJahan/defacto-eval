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

from .._stats import cluster_bootstrap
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
    Returns NaN when no item has both a gold label and a judge answer.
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
        if all(x == labels[0] for x in g) and all(x == labels[0] for x in j):
            return 1.0
        return 0.0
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
        return (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0
    w = _weight_matrix(k, weights)
    o = cm / n
    e = np.outer(row, col) / (n * n)
    num = float((w * o).sum())  # weighted observed agreement
    den = float((w * e).sum())  # weighted chance agreement
    return (num - den) / (1.0 - den) if den < 1.0 else 0.0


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
    method: str = "bca",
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
        rows are resampled independently (i.i.d. bootstrap).
    ci:
        Whether to compute a bootstrap confidence interval.
    n_bootstrap, seed, alpha, method:
        Passed to :func:`defacto._stats.cluster_bootstrap`.

    Returns
    -------
    dict with ``kappa``, ``po``, ``pe``, ``n_pairs``, ``n_total``,
    ``n_abstained``, ``labels`` and (when ``ci``) ``ci_lower``/``ci_upper``.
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

    if ci and pairs:
        ci_res = cluster_bootstrap(
            groups, stat, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha, method=method
        )
        result["ci_lower"] = ci_res["lower"]
        result["ci_upper"] = ci_res["upper"]
        result["ci_se"] = ci_res["se"]
        result["ci_method"] = method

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
                method=method,
            )
            result["abstain_as_error_ci_lower"] = ci_all["lower"]
            result["abstain_as_error_ci_upper"] = ci_all["upper"]
    return result
