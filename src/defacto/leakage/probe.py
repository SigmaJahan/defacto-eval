"""Split/dataset-identity probe: does the text itself leak which group it came from?

This generalizes the published evaluation-gap diagnostic, where a classifier
predicting *program identity* from within-program evaluation features reached
0.62 accuracy versus 0.026 chance, exposing data leakage. Here a ridge linear
probe on hashed n-gram features predicts group membership.

The reported accuracy is held-out: clusters are split into probe-train and
probe-test, the ridge fits on train and is scored on test. In-sample accuracy
would be meaningless here, because the ridge has more features than examples
and can fit any labeling, so an in-sample permutation test has no power. The
held-out number, with a permutation test and cluster bootstrap computed on it,
does not overfit and answers the question honestly.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .._stats import cluster_bootstrap
from .._validate import (
    InputError,
    check_choice,
    check_fraction,
    check_int,
    distinct_keys,
    finite_rows,
    text_list,
)

_DEFAULT_DIM = 256


def _hash_ngram(ng) -> int:
    h = hashlib.md5(str(ng).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _text_features(texts: Sequence[str], n: int, dim: int, tokenizer: str) -> np.ndarray:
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


def _standardize(X: np.ndarray, mean=None, std=None) -> np.ndarray:
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0.0] = 1.0
    return (X - mean) / std


def _augment(Xs: np.ndarray) -> np.ndarray:
    return np.hstack([Xs, np.ones((Xs.shape[0], 1))])


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    Y = np.zeros((len(y), k), dtype=float)
    Y[np.arange(len(y)), y] = 1.0
    return Y


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Fit ridge regression on one-hot targets; return coefficients and scalers."""
    k = int(y.max()) + 1
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0.0] = 1.0
    Xa = _augment(_standardize(X, mean, std))
    d = Xa.shape[1]
    reg = lam * np.eye(d)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ _one_hot(y, k))
    return {"W": W, "mean": mean, "std": std, "k": k}


def _ridge_predict(fit: dict, X: np.ndarray) -> np.ndarray:
    Xa = _augment(_standardize(X, fit["mean"], fit["std"]))
    return (Xa @ fit["W"]).argmax(axis=1)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for c in np.unique(y_true):
        sel = y_true == c
        recalls.append(float(np.mean(y_pred[sel] == c)))
    return float(np.mean(recalls))


def _as_int_labels(groups: Sequence) -> np.ndarray:
    raw = list(groups)
    uniq = sorted(set(raw), key=lambda x: str(x))
    idx = {g: i for i, g in enumerate(uniq)}
    return np.array([idx[g] for g in raw], dtype=int)


def _cluster_split(clusters: list, test_size: float, seed: int) -> tuple[list, list]:
    uniq = sorted(set(clusters))
    if len(uniq) < 2:
        raise InputError("the probe needs at least two clusters")
    if not 0.0 < test_size < 1.0:
        raise InputError("held_out must be a fraction in (0, 1)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    n_test = min(max(1, int(round(len(uniq) * test_size))), len(uniq) - 1)
    test_set = {uniq[i] for i in order[:n_test]}
    train_idx = [i for i, c in enumerate(clusters) if c not in test_set]
    test_idx = [i for i, c in enumerate(clusters) if c in test_set]
    return train_idx, test_idx


PROBE_CI_WARNING = (
    "The interval scores one held-out split of each resample, and in our simulation study "
    "a 95% interval covered the true value 82% to 92% of the time, and 48.5% with 60 "
    "items split 90/10 between two groups. Decide from the permutation p-value."
)


def identity_probe(
    texts: Sequence[str] | None = None,
    groups: Sequence | None = None,
    features: np.ndarray | None = None,
    n: int = 3,
    tokenizer: str = "word",
    feature_dim: int = _DEFAULT_DIM,
    clusters: Sequence | None = None,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    held_out: float = 0.2,
    lam: float = 1.0,
) -> dict:
    """Probe whether text (or features) carries group-identity signal above chance.

    Provide either ``texts`` + ``groups`` (features are built internally) or a
    precomputed ``features`` matrix + ``groups``.

    Clusters are split into probe-train and probe-test (the ``held_out``
    fraction). A ridge classifier fits on train and is scored on test. The
    returned balanced accuracy, permutation p-value, and cluster-bootstrap CI
    are all computed on that held-out score, so the probe cannot overfit.

    The probe measures whether the text reveals which group it came from,
    such as its source, split or program. A signal means the groups differ in
    a way a model can learn, so a score computed across them can reward that
    difference instead of the task. The probe does not detect test items
    copied into training. On injected verbatim contamination of 20% to 100% it
    stayed at chance. Use :func:`ngram_containment` for copied items.
    """
    if groups is None:
        raise InputError("groups is required")
    groups = list(groups)
    check_int(n_bootstrap, "n_bootstrap", 1)
    check_int(n_permutations, "n_permutations", 1)
    check_fraction(alpha, "alpha")
    check_fraction(held_out, "held_out")
    if not lam > 0:
        raise InputError(f"lam must be positive, got {lam!r}")
    if features is None:
        if texts is None:
            raise InputError("provide either features+groups or texts+groups")
        texts = text_list(texts, "texts")
        check_int(n, "n", 1)
        check_int(feature_dim, "feature_dim", 1)
        check_choice(tokenizer, "tokenizer", ("word", "char"))
        X = _text_features(texts, n, feature_dim, tokenizer)
    else:
        try:
            X = np.asarray(features, dtype=float)
        except (TypeError, ValueError):
            raise InputError("features must be a 2D array of numbers") from None
        if X.ndim != 2:
            raise InputError(f"features must be a 2D array, got shape {X.shape}")
        if X.size:
            finite_rows({"features": X.ravel()})
    if len(groups) != X.shape[0]:
        raise InputError(
            f"groups and features/texts must have equal length, got {len(groups)} and {X.shape[0]}"
        )
    distinct_keys(groups, "groups")
    if len(set(groups)) < 2:
        raise InputError(
            f"the probe needs at least two groups, got {len(set(groups))} over {len(groups)} rows"
        )
    y = _as_int_labels(groups)

    if clusters is None:
        clusters = list(range(len(y)))
    else:
        clusters = list(clusters)
        if len(clusters) != len(y):
            raise InputError(
                f"clusters must have the same length as groups, got {len(clusters)} and {len(y)}"
            )

    k = int(y.max()) + 1
    chance = 1.0 / k

    cluster_rows: dict = defaultdict(list)
    for r, c in enumerate(clusters):
        cluster_rows[c].append(r)

    train_idx, test_idx = _cluster_split(clusters, held_out, seed)
    Xtr, ytr = X[train_idx], y[train_idx]
    Xte, yte = X[test_idx], y[test_idx]

    # The features stay fixed when labels are shuffled, so the ridge solve
    # (X'X + lam I)^-1 X' is computed once and reused for every permutation.
    # This gives the same fit as _ridge_fit on each shuffled label vector.
    mean_tr = Xtr.mean(axis=0)
    std_tr = Xtr.std(axis=0)
    std_tr[std_tr == 0.0] = 1.0
    Xtr_a = _augment(_standardize(Xtr, mean_tr, std_tr))
    Xte_a = _augment(_standardize(Xte, mean_tr, std_tr))
    reg = lam * np.eye(Xtr_a.shape[1])
    reg[-1, -1] = 0.0
    solver = np.linalg.solve(Xtr_a.T @ Xtr_a + reg, Xtr_a.T)

    def evaluate(ytr_: np.ndarray, yte_: np.ndarray) -> float:
        W = solver @ _one_hot(ytr_, int(ytr_.max()) + 1)
        return _balanced_accuracy(yte_, (Xte_a @ W).argmax(axis=1))

    observed = evaluate(ytr, yte)

    # When every cluster carries one group label, the label was assigned per
    # cluster, so the null shuffles labels between clusters. Shuffling rows
    # would break the clusters apart and make the null too easy to beat.
    cluster_ids = list(cluster_rows)
    cluster_label = {c: set(y[cluster_rows[c]].tolist()) for c in cluster_ids}
    per_cluster = all(len(v) == 1 for v in cluster_label.values()) and len(cluster_ids) < len(y)
    permutation_unit = "cluster" if per_cluster else "row"
    rows_of = [np.asarray(cluster_rows[c]) for c in cluster_ids]
    labels_of = (
        np.array([next(iter(cluster_label[c])) for c in cluster_ids]) if per_cluster else None
    )

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_permutations, dtype=float)
    for p in range(n_permutations):
        if per_cluster:
            yp = np.empty_like(y)
            for rows, lab in zip(rows_of, rng.permutation(labels_of), strict=True):
                yp[rows] = lab
        else:
            yp = rng.permutation(y)
        nulls[p] = evaluate(yp[train_idx], yp[test_idx])
    p_value = (1.0 + float(np.sum(nulls >= observed))) / (n_permutations + 1.0)

    def bootstrap_stat(units):
        rows = [r for cid in units for r in cluster_rows[cid]]
        if not rows:
            return float("nan")
        Xb = X[np.array(rows)]
        yb = y[np.array(rows)]
        cb = [cid for cid in units for _ in cluster_rows[cid]]
        try:
            tr_idx, te_idx = _cluster_split(cb, held_out, seed)
        except ValueError:
            return float("nan")
        if not tr_idx or not te_idx:
            return float("nan")
        fit = _ridge_fit(Xb[tr_idx], yb[tr_idx], lam)
        pred = _ridge_predict(fit, Xb[te_idx])
        return _balanced_accuracy(yb[te_idx], pred)

    ci_res = cluster_bootstrap(
        list(cluster_rows.keys()),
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
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "held_out": held_out,
        "p_value": p_value,
        "permutation_unit": permutation_unit,
        "null_mean": float(nulls.mean()),
        "null_std": float(nulls.std(ddof=1)) if n_permutations > 1 else 0.0,
        "ci_lower": ci_res["lower"],
        "ci_upper": ci_res["upper"],
        "ci_method": ci_res["method"],
        "ci_warning": PROBE_CI_WARNING,
        "probe": "ridge",
        "verdict": _verdict(observed, chance, p_value, alpha),
    }


def _verdict(observed: float, chance: float, p_value: float, alpha: float) -> str:
    if p_value >= alpha or observed <= chance:
        return "no_group_identity_signal"
    if observed >= 0.8:
        return "strong_group_identity_signal"
    return "group_identity_signal"
