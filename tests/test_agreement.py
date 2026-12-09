import json

import numpy as np
import pytest

from defacto._validate import InputError
from defacto.judge import agreement, analyze_judge, cohen_kappa, fleiss_kappa
from defacto.report import build_report, judge_findings, to_json


def _example():
    # confusion matrix [[20, 5], [10, 15]] -> kappa = 0.4
    gold = ["A"] * 25 + ["B"] * 25
    judge = ["A"] * 20 + ["B"] * 5 + ["A"] * 10 + ["B"] * 15
    return gold, judge


def test_cohen_kappa_known_value():
    gold, judge = _example()
    assert cohen_kappa(gold, judge) == pytest.approx(0.4)


def test_cohen_kappa_perfect():
    gold = ["a", "b", "a", "b"]
    assert cohen_kappa(gold, gold) == pytest.approx(1.0)


def test_binary_weighted_equals_unweighted():
    gold, judge = _example()
    assert cohen_kappa(gold, judge, weights="linear") == pytest.approx(0.4)
    assert cohen_kappa(gold, judge, weights="quadratic") == pytest.approx(0.4)


def test_quadratic_weighted_kappa_known():
    gold = [1, 2, 3, 4, 5]
    judge = [1, 2, 3, 4, 4]
    # One off-by-one at the extreme label; quadratic weight 15/16 on that cell.
    kw = cohen_kappa(gold, judge, weights="quadratic")
    assert kw == pytest.approx(0.9411765, abs=1e-5)


def test_agreement_excludes_abstentions():
    gold = ["a", "b", "a", "b", "a"]
    judge = ["a", "b", "a", None, "b"]
    res = agreement(gold, judge, ci=False)
    assert res["n_total"] == 5
    assert res["n_abstained"] == 1
    assert res["n_pairs"] == 4
    # Non-abstained pairs: (a,a),(b,b),(a,a),(a,b) -> confusion [[2,1],[0,1]] -> kappa 0.5
    assert res["kappa"] == pytest.approx(0.5)


def test_agreement_ci():
    gold, judge = _example()
    res = agreement(gold, judge, n_bootstrap=100, seed=3)
    assert "ci_lower" in res and "ci_upper" in res
    assert res["ci_lower"] <= res["kappa"] <= res["ci_upper"]


def test_fleiss_kappa_known():
    # 3 subjects, 2 raters, binary: Pbar=2/3, Pe=0.5 -> kappa=1/3
    ratings = [[1, 1], [1, 0], [0, 0]]
    assert fleiss_kappa(ratings) == pytest.approx(1.0 / 3.0)


def test_perfect_agreement_interval_is_not_a_point():
    # 30 items, all agree: the bootstrap gives [1, 1], the exact bound does not.
    gold = ["a", "b"] * 15
    res = agreement(gold, gold, n_bootstrap=200, method="bca")
    assert res["kappa"] == pytest.approx(1.0)
    assert res["ci_exact_bound"] is True
    assert res["ci_upper"] == 1.0
    # po lower = 0.025 ** (1 / 30), pe = 0.5.
    assert res["ci_lower"] == pytest.approx(2 * 0.025 ** (1 / 30) - 1)
    assert res["ci_lower"] < 0.9


def test_imperfect_agreement_keeps_the_bootstrap_interval():
    gold, judge = _example()
    res = agreement(gold, judge, n_bootstrap=200, method="bca")
    assert "ci_exact_bound" not in res


def test_t_quantile_matches_tables():
    from defacto._stats import t_ppf

    # Two-sided 95% quantiles from standard t tables.
    for df, q in ((1, 12.706), (4, 2.776), (9, 2.262), (29, 2.045)):
        assert t_ppf(0.975, df) == pytest.approx(q, abs=1e-3)


def test_few_clusters_use_the_wider_jackknife_interval():
    import numpy as np

    rng = np.random.default_rng(3)
    gold, judge, clusters = [], [], []
    for c in range(5):
        acc = [0.95, 0.6, 0.85, 0.7, 0.9][c]
        g = rng.integers(0, 2, 10)
        j = np.where(rng.random(10) < acc, g, 1 - g)
        gold += g.tolist()
        judge += j.tolist()
        clusters += [c] * 10
    res = agreement(gold, judge, clusters=clusters, n_bootstrap=300)
    lo, hi = res["ci_jackknife_t"]
    assert res["ci_lower"] <= lo
    assert res["ci_upper"] >= hi
    many = agreement(gold * 7, judge * 7, clusters=list(range(350)), n_bootstrap=100)
    assert "ci_jackknife_t" not in many


def test_kappa_is_undefined_when_both_raters_use_one_label():
    # Chance agreement is 1, so kappa is 0/0. Version 0.2.0 reported 1.0
    # with the interval [1, 1].
    assert np.isnan(cohen_kappa([1] * 20, [1] * 20))
    res = analyze_judge([1] * 20, [1] * 20)
    ag = res["agreement"]
    assert ag["kappa_undefined"] is True
    assert "ci_lower" not in ag
    report = build_report("judge", judge_findings(res))
    text = " ".join(f["summary"] for f in report["findings"])
    assert "kappa undefined" in text
    json.loads(to_json(report))


def test_unclustered_interval_is_the_dirichlet_posterior():
    # Prevalence 0.1, 30 items: BCa covered 88.6% in our study, the Dirichlet
    # interval 95.3%. With perfect agreement it is not a point either.
    gold, judge = _example()
    res = agreement(gold, judge, n_bootstrap=2000)
    assert res["ci_method"] == "dirichlet"
    assert res["ci_lower"] < 0.4 < res["ci_upper"]
    perfect = agreement(["a", "b"] * 15, ["a", "b"] * 15)
    assert perfect["ci_upper"] <= 1.0
    assert perfect["ci_lower"] < 0.95
    clustered = agreement(gold, judge, clusters=list(range(25)) * 2, n_bootstrap=200)
    assert clustered["ci_method"] == "bca"
    with pytest.raises(InputError):
        agreement(gold, judge, clusters=list(range(25)) * 2, method="dirichlet")
