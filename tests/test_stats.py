import numpy as np
import pytest

from defacto._stats import (
    cluster_bootstrap,
    pearson,
    permutation_test,
    rankdata,
    spearman,
)


def test_rankdata_ties():
    out = rankdata([1, 2, 2, 3])
    assert list(out) == [1.0, 2.5, 2.5, 4.0]


def test_pearson_spearman():
    x = [1, 2, 3, 4, 5]
    assert pearson(x, x) == pytest.approx(1.0)
    assert spearman(x, x) == pytest.approx(1.0)
    y = [5, 4, 3, 2, 1]
    assert pearson(x, y) == pytest.approx(-1.0)
    assert spearman(x, y) == pytest.approx(-1.0)


def test_pearson_constant_yields_zero():
    assert pearson([1, 2, 3], [1, 1, 1]) == 0.0


def test_cluster_bootstrap_percentile_contains_estimate():
    groups = [[0.0, 1.0], [0.0], [1.0, 1.0, 1.0]]

    def stat(g):
        return float(np.mean([v for grp in g for v in grp]))

    res = cluster_bootstrap(groups, stat, n_bootstrap=200, seed=1, method="percentile")
    assert res["estimate"] == pytest.approx(2.0 / 3.0)
    assert res["lower"] <= res["estimate"] <= res["upper"]
    assert res["n"] == 3


def test_cluster_bootstrap_bca_runs():
    groups = [[0.0, 1.0], [0.0], [1.0, 1.0, 1.0]]

    def stat(g):
        return float(np.mean([v for grp in g for v in grp]))

    res = cluster_bootstrap(groups, stat, n_bootstrap=100, seed=2, method="bca")
    assert "lower" in res and "upper" in res


def test_permutation_test_never_zero_p():
    x = np.arange(20)
    y = np.array([0] * 10 + [1] * 10)

    def stat(a, b):
        return float(np.abs(a[b == 1].mean() - a[b == 0].mean()))

    res = permutation_test(stat, x, y, n_permutations=100, seed=0)
    assert 0.0 < res["p_value"] <= 1.0
    assert res["p_value"] >= 1.0 / (100 + 1)
