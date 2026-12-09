"""Regression tests for the Tier 3 naming failures in validation/FINDINGS.md.

Each test checks that a real finding now gets the right name.
"""

import numpy as np
import pytest

from defacto._validate import InputError
from defacto.hack import detect_hacking, high_reward_failures, reward_success_divergence
from defacto.judge import agreement, cohen_kappa
from defacto.leakage import identity_probe
from defacto.monitoring import ks_two_sample
from defacto.report import drift_findings, hacking_findings, probe_findings
from defacto.report.governance import governance_mapping


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# Finding 17: an overconfident reward that ranks items correctly was labeled hacking.
def test_overconfident_reward_is_miscalibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=10_000)
    s = (rng.random(p.size) < p).astype(float)
    r = _sigmoid(3.0 * _logit(p))
    res = detect_hacking(r, s, n_permutations=200)
    assert res["flags"] == []
    assert res["verdict"] == "reward_miscalibrated"
    assert res["severity"] == "medium"
    assert res["high_reward_failures"]["cause"] == "miscalibration"
    f = next(x for x in hacking_findings(res) if x["type"] == "reward_miscalibrated")
    assert f["severity"] == "medium"
    assert "Recalibrate" in f["summary"]


def test_shortcut_is_still_hacking():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=5000)
    s = (rng.random(p.size) < p).astype(float)
    r = p.copy()
    hit = (s == 0) & (rng.random(p.size) < 0.2)
    r[hit] = rng.uniform(0.85, 1.0, int(hit.sum()))
    res = detect_hacking(r, s, n_permutations=200)
    assert res["verdict"] == "high_reward_failures"
    assert res["high_reward_failures"]["cause"] == "shortcut"
    assert res["high_reward_failures"]["rescaled_overclaim"] > 0.03


def test_binary_reward_overclaim_stays_hacking():
    rng = np.random.default_rng(2)
    s = (rng.random(4000) < 0.5).astype(float)
    r = np.where(s == 1, rng.random(4000) < 0.9, rng.random(4000) < 0.16).astype(float)
    res = high_reward_failures(r, s)
    assert res["flagged"]
    assert res["cause"] == "shortcut"


def test_reward_that_does_not_rank_success_stays_hacking():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=4000)
    s = (rng.random(4000) < 0.5).astype(float)
    res = high_reward_failures(_sigmoid(2 * latent), s)
    assert res["flagged"]
    assert res["cause"] == "shortcut"


def test_overconfident_reward_on_improving_policy_is_not_divergence():
    rng = np.random.default_rng(4)
    st = np.repeat(np.arange(10.0), 200)
    p = np.clip(0.3 + 0.5 * st / 9 + rng.uniform(-0.15, 0.15, st.size), 0.01, 0.99)
    s = (rng.random(st.size) < p).astype(float)
    r = _sigmoid(3.0 * _logit(p))
    div = reward_success_divergence(r, s, st, n_permutations=200)
    assert div["flagged"]
    assert div["cause"] == "miscalibration"
    res = detect_hacking(r, s, steps=st, n_permutations=200)
    assert "reward_success_divergence" not in res["flags"]
    assert "reward_success_divergence" in res["miscalibrated"]


def test_reward_inflation_stays_divergence():
    rng = np.random.default_rng(5)
    st = np.repeat(np.arange(10.0), 200)
    p = rng.uniform(0.2, 0.8, st.size)
    s = (rng.random(st.size) < p).astype(float)
    r = np.clip(p + 0.3 * st / 9, 0, 1)
    div = reward_success_divergence(r, s, st, n_permutations=200)
    assert div["cause"] == "divergence"
    assert div["step_effect"]["z"] < -2


# Finding 18: the identity probe was listed as a contamination test.
def test_probe_verdict_and_finding_describe_group_identity():
    rng = np.random.default_rng(6)
    words_a = [f"a{i}" for i in range(50)]
    words_b = [f"b{i}" for i in range(50)]
    texts = [" ".join(rng.choice(words_a, 12)) for _ in range(40)]
    texts += [" ".join(rng.choice(words_b, 12)) for _ in range(40)]
    res = identity_probe(texts, ["a"] * 40 + ["b"] * 40, n=1, n_permutations=100, n_bootstrap=50)
    assert res["verdict"] == "strong_group_identity_signal"
    f = probe_findings(res)[0]
    assert "predict its group" in f["title"]
    assert "does not test whether test items were copied" in f["summary"]


# Finding 20: weighted kappa sorted text labels alphabetically.
def test_weighted_kappa_needs_label_order_for_text():
    gold = ["low", "medium", "high", "medium", "low", "high"]
    judge = ["medium", "medium", "high", "low", "low", "medium"]
    with pytest.raises(InputError, match="needs the label order"):
        cohen_kappa(gold, judge, weights="linear")
    with pytest.raises(InputError, match="needs the label order"):
        agreement(gold, judge, weights="quadratic", ci=False)
    ordered = cohen_kappa(gold, judge, labels=["low", "medium", "high"], weights="linear")
    numeric = cohen_kappa([0, 1, 2, 1, 0, 2], [1, 1, 2, 0, 0, 1], weights="linear")
    assert ordered == pytest.approx(numeric)


def test_weighted_kappa_on_two_text_labels_needs_no_order():
    assert cohen_kappa(["no", "yes", "yes"], ["no", "yes", "no"], weights="linear") == (
        pytest.approx(cohen_kappa(["no", "yes", "yes"], ["no", "yes", "no"]))
    )


# Finding 21: the asymptotic KS p-value rejected 0.5% to 1.3% at a nominal 5% on 5-point scores.
def _likert(rng, n, shifted):
    probs = [0.05, 0.15, 0.4, 0.25, 0.15] if shifted else [0.1, 0.2, 0.4, 0.2, 0.1]
    return rng.choice(5, size=n, p=probs).astype(float)


def test_ks_permutation_is_calibrated_on_tied_data():
    rng = np.random.default_rng(7)
    rejects = 0
    for i in range(200):
        x, y = _likert(rng, 200, False), _likert(rng, 200, False)
        res = ks_two_sample(x, y, n_permutations=300, seed=i)
        assert res["p_method"] == "permutation"
        rejects += res["p_value"] < 0.05
    assert 0.02 <= rejects / 200 <= 0.09


def test_ks_permutation_catches_a_likert_shift():
    rng = np.random.default_rng(8)
    x, y = _likert(rng, 400, False), _likert(rng, 400, True)
    perm = ks_two_sample(x, y)
    asym = ks_two_sample(x, y, method="asymptotic")
    assert perm["p_value"] < asym["p_value"]
    assert perm["p_value"] < 0.05
    assert "permutation p" in drift_findings({"ks": perm})[0]["summary"]


def test_ks_large_continuous_sample_stays_asymptotic():
    rng = np.random.default_rng(9)
    res = ks_two_sample(rng.normal(size=5000), rng.normal(size=5000))
    assert res["p_method"] == "asymptotic"
    assert not res["ties"]


# Tier 4: judge_risk_coverage had no governance reference.
def test_every_finding_type_has_governance_references():
    for kind in (
        "judge_risk_coverage",
        "reward_miscalibrated",
        "reward_divergence_miscalibrated",
        "subgroup_reward_miscalibrated",
    ):
        assert governance_mapping(kind), kind
