"""Split/dataset-identity probe: does the text itself leak which group it came from?

This generalizes the published evaluation-gap diagnostic, where a classifier
predicting *program identity* from within-program evaluation features reached
0.62 accuracy versus 0.026 chance, exposing data leakage. Here a linear probe
(nearest class centroid on hashed n-gram features) predicts group membership;
balanced accuracy far above ``1/K`` chance is a leakage red flag.

The in-sample number is an upper bound on separability: if the probe cannot
separate groups in-sample, the features carry no group-identity signal at all.
A strongly above-chance result means the text carries group-identity signal and
warrants a held-out follow-up.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np

from .._stats import cluster_bootstrap, permutation_test

_DEFAULT_DIM = 512


def _hash_ngram(ng) -> int:
    h = hashlib.md5(str(ng).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _text_features(
    texts: Sequence[str],
    n: int,
    dim: int,
    tokenizer: str,
) -> np.ndarray:
    """Hashed n-gram features (feature hashing with sign), L2-normalized."""
    X = np.zeros((len(texts), dim), dtype=float)
    for i, t in enumerate(texts):
        toks = t.split() if tokenizer == "word" else list(t)
        for k in range(len(toks) - n + 1):
            h = _hash_ngram(tuple(toks[k : k + n]))
            idx = h % dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            X[i, idx] += sign
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return X / norms


def _standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0.0] = 1.0
    return (X - mean) / std


def _fit_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nearest class centroid (a linear classifier) on standardized features."""
    Xs = _standardize(X)
    classes = np.unique(y)
    centroids = {int(c): Xs[y == c].mean(axis=0) for c in classes}
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        best_c = int(classes[0])
        best_d = float("inf")
        for c in classes:
            d = float(np.sum((Xs[i] - centroids[int(c)]) ** 2))
            if d < best_d:
                best_d = d
                best_c = int(c)
        pred[i] = best_c
    return pred


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for c in np.unique(y_true):
        sel = y_true == c
        recalls.append(float(np.mean(y_pred[sel] == c)))
    return float(np.mean(recalls))


def _as_int_labels(groups: Sequence) -> np.ndarray:
    raw = list(groups)
    uniq = sorted({g for g in raw}, key=lambda x: str(x))
    idx = {g: i for i, g in enumerate(uniq)}
    return np.array([idx[g] for g in raw], dtype=int)


def identity_probe(
    texts: Optional[Sequence[str]] = None,
    groups: Optional[Sequence] = None,
    features: Optional[np.ndarray] = None,
    n: int = 3,
    tokenizer: str = "word",
    feature_dim: int = _DEFAULT_DIM,
    clusters: Optional[Sequence] = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Probe whether text (or features) carries group-identity signal above chance.

    Provide either ``texts`` + ``groups`` (features are built internally) or a
    precomputed ``features`` matrix + ``groups``.

    Returns balanced accuracy, chance (1/K), a permutation p-value, and a
    cluster-bootstrap confidence interval for balanced accuracy.
    """
    if features is None:
        if texts is None or groups is None:
            raise ValueError("provide either features+groups or texts+groups")
        X = _text_features(list(texts), n, feature_dim, tokenizer)
    else:
        X = np.asarray(features, dtype=float)
        if X.ndim != 2:
            raise ValueError("features must be a 2D array")
    if groups is None:
        raise ValueError("groups is required")
    y = _as_int_labels(groups)
    if len(y) != X.shape[0]:
        raise ValueError("groups and features/texts must have equal length")

    if clusters is None:
        clusters = list(range(len(y)))
    else:
        clusters = list(clusters)
        if len(clusters) != len(y):
            raise ValueError("clusters must have the same length as groups")

    k = int(y.max()) + 1
    chance = 1.0 / k

    stat = lambda X_, y_: _balanced_accuracy(y_, _fit_predict(X_, y_))
    observed = float(stat(X, y))

    perm = permutation_test(
        stat, X, y, n_permutations=n_permutations, seed=seed, alternative="greater"
    )

    # Cluster bootstrap: resample clusters, then probe on the resampled rows.
    cluster_rows: dict = defaultdict(list)
    for r, c in enumerate(clusters):
        cluster_rows[c].append(r)
    groups_of_rows = [rows for rows in cluster_rows.values()]

    def bootstrap_stat(rows_list):
        rows = [r for rows in rows_list for r in rows]
        if not rows:
            return float("nan")
        Xb = X[np.array(rows)]
        yb = y[np.array(rows)]
        return stat(Xb, yb)

    ci_res = cluster_bootstrap(
        groups_of_rows,
        bootstrap_stat,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        method="bca",
    )

    return {
        "balanced_accuracy": observed,
        "chance": chance,
        "n_groups": k,
        "n_rows": len(y),
        "n_clusters": len(cluster_rows),
        "p_value": perm["p_value"],
        "null_mean": perm["null_mean"],
        "null_std": perm["null_std"],
        "ci_lower": ci_res["lower"],
        "ci_upper": ci_res["upper"],
        "ci_method": ci_res["method"],
        "verdict": _verdict(observed, chance, perm["p_value"], alpha),
    }


def _verdict(observed: float, chance: float, p_value: float, alpha: float) -> str:
    if p_value >= alpha or observed <= chance:
        return "no_group_identity_signal"
    if observed >= chance * 3.0:
        return "strong_leakage_signal"
    return "leakage_signal"
