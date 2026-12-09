"""Regression tests for the Tier 4 speed and interval findings in validation/FINDINGS.md."""

import time

import numpy as np
import pytest

from defacto._stats import JACKKNIFE_MAX_UNITS, _jackknife, cluster_bootstrap
from defacto.judge import agreement
from defacto.judge.agreement import _fast_kappa_path, _pair_statistic
from defacto.leakage import identity_probe, near_duplicates_minhash
from defacto.leakage.probe import (
    _augment,
    _balanced_accuracy,
    _ridge_fit,
    _ridge_predict,
    _text_features,
)
from defacto.report import judge_findings, probe_findings


def _labels(n, seed=0, k=3):
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, k, n).tolist()
    judge = [g if rng.random() < 0.8 else int(rng.integers(0, k)) for g in gold]
    return gold, judge


# Judge intervals at scale: 64 s at 8,000 rows, about 1.8 hours projected at 100,000.
@pytest.mark.parametrize("weights", [None, "linear"])
def test_fast_kappa_bootstrap_matches_the_slow_path(weights):
    gold, judge = _labels(300, seed=1)
    clusters = [i // 3 for i in range(300)]
    groups: dict = {}
    for g, j, c in zip(gold, judge, clusters, strict=True):
        groups.setdefault(c, []).append((g, j))
    groups_list = list(groups.values())
    labels = [0, 1, 2]
    stat = _pair_statistic(labels, weights)
    slow = cluster_bootstrap(groups_list, stat, n_bootstrap=300, seed=4)
    fast = cluster_bootstrap(
        groups_list, stat, n_bootstrap=300, seed=4, **_fast_kappa_path(groups_list, labels, weights)
    )
    for key in ("estimate", "lower", "upper", "se", "bias"):
        assert fast[key] == pytest.approx(slow[key], abs=1e-12)


def test_kappa_interval_at_scale_is_fast():
    gold, judge = _labels(50_000, seed=2)
    judge = [None if i % 20 == 0 else j for i, j in enumerate(judge)]
    start = time.perf_counter()
    res = agreement(gold, judge, n_bootstrap=2000)
    assert time.perf_counter() - start < 20
    assert res["ci_lower"] < res["kappa"] < res["ci_upper"]
    assert res["abstain_as_error_ci_lower"] < res["kappa_abstain_as_error"]


def test_blocked_jackknife_caps_the_number_of_evaluations():
    groups = list(np.random.default_rng(3).normal(size=2500))
    calls = []

    def mean(gs):
        calls.append(1)
        return float(np.mean(gs))

    jack = _jackknife(groups, mean, seed=0)
    assert jack.size == JACKKNIFE_MAX_UNITS
    assert len(calls) == JACKKNIFE_MAX_UNITS


def test_blocked_jackknife_gives_nearly_the_same_bca_interval():
    rng = np.random.default_rng(5)
    groups = list(rng.exponential(size=1500))

    def mean(gs):
        return float(np.mean(gs))

    blocked = cluster_bootstrap(groups, mean, n_bootstrap=1000, seed=6)
    full_jack = np.array([np.mean(groups[:i] + groups[i + 1 :]) for i in range(len(groups))])
    from defacto._stats import _bca

    rng2 = np.random.default_rng(6)
    boot = np.array(
        [np.mean([groups[i] for i in rng2.integers(0, 1500, 1500)]) for _ in range(1000)]
    )
    lo, hi = _bca(boot, float(np.mean(groups)), full_jack, 0.05)
    assert blocked["lower"] == pytest.approx(lo, abs=0.01)
    assert blocked["upper"] == pytest.approx(hi, abs=0.01)


# MinHash on 10,000 texts shorter than n took 409 s and 3.9 GB.
def test_minhash_on_many_short_texts_is_fast():
    rng = np.random.default_rng(7)
    words = [f"w{i}" for i in range(3000)]
    texts = [" ".join(rng.choice(words, 8)) for _ in range(20_000)]
    texts[1] = texts[0]
    start = time.perf_counter()
    pairs = near_duplicates_minhash(texts)
    assert time.perf_counter() - start < 10
    assert {"i": 0, "j": 1, "jaccard": 1.0} in pairs


# The identity probe on 10,000 texts took 400 s.
def test_probe_permutations_reuse_one_ridge_solve():
    rng = np.random.default_rng(8)
    words = [f"w{i}" for i in range(200)]
    texts = [" ".join(rng.choice(words, 15)) for _ in range(120)]
    groups = rng.integers(0, 3, 120).tolist()
    res = identity_probe(texts, groups, n=1, n_permutations=50, n_bootstrap=20, seed=9)
    X = _text_features(texts, 1, 256, "word")
    y = np.array(groups)
    from defacto.leakage.probe import _cluster_split

    tr, te = _cluster_split(list(range(120)), 0.2, 9)
    fit = _ridge_fit(X[tr], y[tr], 1.0)
    assert res["balanced_accuracy"] == pytest.approx(
        _balanced_accuracy(y[te], _ridge_predict(fit, X[te]))
    )
    assert _augment(X[:2]).shape[1] == 257


# Interval coverage: no warning was shown when an interval was likely too narrow.
def test_interval_warning_with_few_items_or_clusters():
    gold, judge = _labels(40, seed=10)
    few = agreement(gold, judge, n_bootstrap=200, method="bca")
    assert "40 items" in few["ci_warning"]
    # The default Dirichlet interval held at least 93% coverage from 30 items.
    assert "ci_warning" not in agreement(gold, judge)
    gold, judge = _labels(400, seed=11)
    clustered = agreement(gold, judge, clusters=[i // 40 for i in range(400)], n_bootstrap=200)
    assert "10 clusters" in clustered["ci_warning"]
    plenty = agreement(gold, judge, n_bootstrap=200)
    assert "ci_warning" not in plenty


def test_interval_warning_reaches_the_report():
    from defacto.judge import analyze_judge

    gold, judge = _labels(100, seed=12)
    res = analyze_judge(gold, judge, clusters=[i // 20 for i in range(100)])
    f = next(x for x in judge_findings(res) if x["type"] == "judge_agreement")
    assert "covered 90% of the time with 5" in f["summary"]


def test_probe_interval_carries_its_measured_coverage():
    rng = np.random.default_rng(13)
    texts = [" ".join(rng.choice([f"w{i}" for i in range(100)], 10)) for _ in range(60)]
    res = identity_probe(texts, [i % 2 for i in range(60)], n_permutations=20, n_bootstrap=20)
    assert "82% to 92%" in res["ci_warning"]
    assert "permutation p-value" in probe_findings(res)[0]["summary"]
