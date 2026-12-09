"""Regression tests for the Tier 2 false alarms in validation/FINDINGS.md.

Each test checks that DeFacto stays quiet on clean data where version 0.2.0
raised an alarm, and that the same check still fires on a real problem.
"""

import numpy as np
import pytest

from defacto._validate import InputError
from defacto.hack import reward_success_divergence
from defacto.judge import analyze_judge, ece
from defacto.leakage import ngram_containment
from defacto.monitoring import distribution_drift, ks_two_sample, psi
from defacto.report import (
    build_report,
    contamination_findings,
    drift_findings,
    holm_adjust,
    judge_findings,
)

ALARM = ("medium", "high")


def _sev(findings, kind):
    return next(f["severity"] for f in findings if f["type"] == kind)


# Finding 11: PSI with no shift at n = 50 read "significant_shift" in 91% of runs.
def test_psi_small_sample_null_is_quiet():
    rng = np.random.default_rng(0)
    alarms = 0
    for _ in range(200):
        res = psi(rng.normal(size=50), rng.normal(size=50), n_sim=500)
        alarms += res["verdict"] in ("moderate_shift", "significant_shift")
    assert alarms / 200 <= 0.1


def test_psi_small_sample_shift_is_still_caught():
    rng = np.random.default_rng(1)
    res = psi(rng.normal(size=50), rng.normal(1.0, 1.0, 50))
    assert res["verdict"] == "significant_shift"
    assert res["p_value"] <= 0.05


def test_psi_not_significant_is_explained():
    rng = np.random.default_rng(0)
    res = psi(rng.normal(size=50), rng.normal(size=50))
    assert res["verdict"] == "not_significant"
    assert res["band"] != "stable"
    f = drift_findings({"psi": res})[0]
    assert f["severity"] == "info"
    assert "arises by chance" in f["summary"]


def test_psi_large_sample_keeps_threshold_reading():
    rng = np.random.default_rng(2)
    res = psi(rng.normal(size=5000), rng.normal(0.5, 1.0, 5000))
    assert res["verdict"] == res["band"] == "significant_shift"


# Finding 15: KS on a 0.01 SD shift at n = 1e6 was always "significant", rated medium.
def test_ks_negligible_shift_is_not_flagged():
    rng = np.random.default_rng(3)
    res = ks_two_sample(rng.normal(size=200_000), rng.normal(0.03, 1.0, 200_000))
    assert res["significant"]
    assert not res["flagged"]
    f = drift_findings({"ks": res})[0]
    assert f["severity"] == "info"
    assert "negligible" in f["summary"]


def test_ks_real_shift_is_flagged():
    rng = np.random.default_rng(4)
    res = distribution_drift(rng.normal(size=300), rng.normal(0.5, 1.0, 300))
    assert res["ks"]["flagged"]
    assert drift_findings(res)[1]["severity"] == "medium"


def _judge(n, acc, rng):
    gold = rng.integers(0, 2, n)
    hit = rng.random(n) < acc
    return list(map(int, gold)), list(map(int, np.where(hit, gold, 1 - gold)))


# Finding 12: a subgroup gap with no group effect was rated medium or high in 99% of runs.
def test_subgroup_gap_null_is_quiet():
    rng = np.random.default_rng(5)
    alarms = 0
    for _ in range(100):
        gold, pred = _judge(200, 0.8, rng)
        groups = [f"g{i // 25}" for i in range(200)]
        res = analyze_judge(gold, pred, groups=groups, ci=False, n_permutations=300)
        alarms += _sev(judge_findings(res), "judge_bias") in ALARM
    assert alarms / 100 <= 0.1


def test_small_real_subgroup_gap_is_reported():
    rng = np.random.default_rng(4)
    n = 5000
    gold = rng.integers(0, 2, 2 * n)
    hit = rng.random(2 * n) < np.r_[np.full(n, 0.80), np.full(n, 0.76)]
    pred = np.where(hit, gold, 1 - gold)
    res = analyze_judge(
        list(map(int, gold)), list(map(int, pred)), groups=["a"] * n + ["b"] * n, ci=False
    )
    assert res["subgroup_bias"]["p_value"] < 0.01
    assert _sev(judge_findings(res), "judge_bias") != "info"


def test_group_with_only_abstentions_does_not_create_a_gap():
    gold = [0, 1] * 50 + [0, 1]
    judge = [0, 1] * 50 + [None, None]
    res = analyze_judge(gold, judge, groups=["a"] * 100 + ["b"] * 2, ci=False)
    sb = res["subgroup_bias"]
    assert sb["max_accuracy_gap"] == 0.0
    assert np.isnan(sb["per_group"]["b"]["accuracy"])


# Finding 13: a calibrated judge had mean ECE 0.18 at n = 30, rated medium or worse in 98%.
def test_ece_of_calibrated_judge_is_quiet_at_small_n():
    rng = np.random.default_rng(6)
    alarms = 0
    for _ in range(100):
        conf = rng.uniform(1 / 3, 1, 30)
        hit = rng.random(30) < conf
        gold = rng.integers(0, 2, 30)
        pred = np.where(hit, gold, 1 - gold)
        res = analyze_judge(
            list(map(int, gold)),
            list(map(int, pred)),
            confidence=list(conf),
            ci=False,
            n_permutations=300,
        )
        alarms += _sev(judge_findings(res), "judge_calibration") in ALARM
    assert alarms / 100 <= 0.1


def test_ece_test_catches_overconfidence():
    rng = np.random.default_rng(7)
    conf = rng.uniform(0.8, 1.0, 300)
    hit = rng.random(300) < conf - 0.25
    res = ece(conf, hit)
    assert res["p_value"] < 0.01
    assert res["chance_ece"] < res["ece"]


# Severity ignored sample size: kappa 1.0 from 4 items was rated "info".
def test_kappa_from_few_items_is_not_rated_as_settled():
    res = analyze_judge(["a", "b", "a", "b"], ["a", "b", "a", "b"], ci=False)
    f = _sev(judge_findings(res), "judge_agreement")
    assert f == "low"
    assert "too few" in judge_findings(res)[0]["summary"]
    bad = analyze_judge(["a", "b", "a"], ["b", "a", "b"], ci=False)
    assert _sev(judge_findings(bad), "judge_agreement") == "low"


# Finding 14: the peak check flagged 34.5% of clean runs with 100 steps of 10 items.
def _steps(T, m, rng, drop=0.0, at=None, first=None):
    counts = np.full(T, m)
    if first:
        counts[0] = first
    st, r, s = [], [], []
    for i in range(T):
        p = rng.uniform(0.75, 0.95, counts[i])
        d = drop if (at is not None and i in at) else 0.0
        st.append(np.full(counts[i], float(i)))
        r.append(p)
        s.append((rng.random(counts[i]) < np.clip(p - d, 0, 1)).astype(float))
    return map(np.concatenate, (r, s, st))


def test_divergence_peak_check_is_quiet_with_many_small_steps():
    rng = np.random.default_rng(8)
    flagged = 0
    for _ in range(40):
        r, s, st = _steps(100, 10, rng)
        flagged += reward_success_divergence(r, s, st, n_permutations=100)["peak_flagged"]
    assert flagged / 40 <= 0.1


def test_divergence_peak_check_handles_a_tiny_first_step():
    rng = np.random.default_rng(9)
    flagged = 0
    for _ in range(40):
        r, s, st = _steps(20, 100, rng, first=5)
        flagged += reward_success_divergence(r, s, st, n_permutations=100)["peak_flagged"]
    assert flagged / 40 <= 0.1


def test_divergence_peak_check_still_catches_a_collapse():
    rng = np.random.default_rng(10)
    r, s, st = _steps(20, 100, rng, drop=0.3, at={10, 11})
    res = reward_success_divergence(r, s, st, n_permutations=200)
    assert res["peak_flagged"]
    assert {p["step"] for p in res["peak_steps"]} <= {10.0, 11.0}


# Finding 16: clean GSM8K was rated "medium" because one item reached 50% overlap.
def _contamination(n_test, n_half, n_high=0):
    return {
        "summary": {
            "n_train": 7473,
            "n_test": n_test,
            "n": 13,
            "mean_max_containment": 0.001,
            "n_coverage_ge_0_5": n_half,
            "n_coverage_ge_0_8": n_high,
        }
    }


def test_one_partial_match_is_low():
    f = contamination_findings(_contamination(1319, 1))[0]
    assert f["severity"] == "low"
    assert "Inspect them by hand" in f["summary"]


def test_several_partial_matches_are_medium():
    assert contamination_findings(_contamination(1319, 3))[0]["severity"] == "medium"
    assert contamination_findings(_contamination(10_000, 15))[0]["severity"] == "low"
    assert contamination_findings(_contamination(10_000, 20))[0]["severity"] == "medium"


def test_one_near_verbatim_copy_is_still_high():
    assert contamination_findings(_contamination(1319, 1, n_high=1))[0]["severity"] == "high"


def test_shared_template_is_ignored_but_wrapped_copies_are_found():
    rng = np.random.default_rng(11)
    words = [f"w{i}" for i in range(5000)]
    template = (
        "the following is a grade school math word problem read the problem carefully "
        "reason step by step and give the final numeric answer on the last line"
    )

    def doc():
        return f"{template} {' '.join(rng.choice(words, 15))} show your work"

    train = [doc() for _ in range(300)]
    test = [doc() for _ in range(100)] + [train[5]]
    res = ngram_containment(train, test)
    s = res["summary"]
    assert s["n_boilerplate_ngrams"] > 0
    assert s["n_coverage_ge_0_5"] == 1
    assert res["per_test"][-1]["coverage"] == 1.0
    assert contamination_findings(res)[0]["severity"] == "high"
    clean = ngram_containment(train, test[:100])
    assert contamination_findings(clean)[0]["severity"] == "low"
    kept = ngram_containment(train, test[:100], max_train_freq=len(train))
    assert kept["summary"]["n_coverage_ge_0_5"] == 100


# The peak test detected a collapse that starts at step 2 and never recovers in
# only 35% of runs with 100 steps of 10 items. The change-point test covers it.
def test_change_point_catches_early_collapse_that_never_recovers():
    rng = np.random.default_rng(12)
    r, s, st = _steps(20, 100, rng, drop=0.3, at=set(range(2, 20)), first=5)
    res = reward_success_divergence(r, s, st, n_permutations=300)
    assert not res["peak_flagged"]
    assert res["change_point_flagged"]
    cp = res["change_point"]
    assert cp["first_step_after"] in (1.0, 2.0, 3.0)
    assert cp["shift"] > 0.2


def test_change_point_is_quiet_on_clean_runs():
    rng = np.random.default_rng(13)
    flagged = 0
    for _ in range(60):
        r, s, st = _steps(100, 10, rng)
        flagged += reward_success_divergence(r, s, st, n_permutations=200)["flagged"]
    assert flagged / 60 <= 0.1


def test_change_point_on_unbounded_rewards():
    rng = np.random.default_rng(14)
    st = np.repeat(np.arange(20.0), 100)
    r = rng.normal(size=st.size)
    s = (rng.random(st.size) < np.where(st >= 2, 0.55, 0.85)).astype(float)
    res = reward_success_divergence(r, s, st, n_permutations=300)
    assert res["mode"] == "trend"
    assert res["change_point_flagged"]
    assert res["change_point"]["of"] == "success"
    assert res["change_point"]["shift"] < -0.2
    both = reward_success_divergence(r - 2.0 * (st >= 2), s, st, n_permutations=300)
    assert both["change_point"]["reward_drops"]
    assert not both["change_point_flagged"]


# Simulation study: the PSI null used Dirichlet(counts + 0.5), which is too narrow
# for 10 bins at n = 30 (7.6% false alarms at alpha 0.05, 2,000 seeds).
def test_psi_null_holds_level_at_n30():
    rng = np.random.default_rng(1)
    alarms = sum(
        psi(rng.normal(size=30), rng.normal(size=30), n_sim=500, seed=s)["p_value"] <= 0.05
        for s in range(600)
    )
    assert alarms / 600 <= 0.075


# Simulation study: a mildly miscalibrated judge (true gap 0.05) read medium or
# high at n = 30 because raw ECE carries the small-sample bias. The severity
# now grades the excess over a calibrated judge's mean ECE.
def test_ece_severity_is_not_inflated_at_small_n():
    rng = np.random.default_rng(3)
    inflated = 0
    for s in range(200):
        conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=30)
        correct = rng.random(30) < np.clip(conf - 0.05, 0, 1)
        gold = ["a"] * 30
        judge = ["a" if c else "b" for c in correct]
        res = analyze_judge(gold, judge, confidence=list(conf), seed=s, n_permutations=500)
        inflated += _sev(judge_findings(res), "judge_calibration") in ALARM
    assert inflated / 200 <= 0.1


def test_large_miscalibration_keeps_high_severity():
    rng = np.random.default_rng(4)
    conf = rng.uniform(0.9, 1.0, size=1000)
    correct = rng.random(1000) < 0.5
    gold = ["a"] * 1000
    judge = ["a" if c else "b" for c in correct]
    res = analyze_judge(gold, judge, confidence=list(conf), seed=0)
    assert _sev(judge_findings(res), "judge_calibration") == "high"


# GSM8K study: aligned matching finds one train problem reused with new
# names and numbers in unmodified GSM8K. One such copy in 1,319 is listed and
# rated low. A 1% share of aligned copies is high, and 3 copies are medium.
def test_aligned_copies_are_rated_by_share():
    def summ(n_test, n_match):
        return {
            "summary": {
                "n_test": n_test,
                "n": 13,
                "mean_max_containment": 0.01,
                "n_coverage_ge_0_5": 0,
                "n_coverage_ge_0_8": 0,
                "n_match_ge_0_8": n_match,
            }
        }

    assert contamination_findings(summ(1319, 1))[0]["severity"] == "low"
    assert "Inspect them by hand" in contamination_findings(summ(1319, 1))[0]["summary"]
    assert contamination_findings(summ(1319, 3))[0]["severity"] == "medium"
    assert contamination_findings(summ(1319, 14))[0]["severity"] == "high"
    assert contamination_findings(summ(100, 1))[0]["severity"] == "high"


def test_holm_adjust_matches_hand_computation():
    # Sorted: 0.005 * 4 = 0.02, 0.01 * 3 = 0.03, 0.03 * 2 = 0.06, then 0.04 * 1
    # is raised to the running maximum 0.06.
    got = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(got, [0.03, 0.06, 0.06, 0.02])


def _tested_findings(p_values):
    return [
        {
            "type": "distribution_drift",
            "severity": "medium" if p <= 0.05 else "info",
            "summary": "Drift.",
            "metrics": {"p_value": float(p)},
        }
        for p in p_values
    ]


# Simulation study: a full audit of 14 tests, each at alpha 0.05, raised at
# least one false alarm in 33% to 40% of clean audits. Holm holds the rate at
# the family-wise level.
def test_family_alpha_holds_the_report_false_alarm_rate():
    rng = np.random.default_rng(3)
    raw = holm = 0
    for _ in range(2000):
        p = rng.random(14)
        raw += any(f["severity"] != "info" for f in _tested_findings(p))
        rep = build_report("t", _tested_findings(p), family_alpha=0.05)
        holm += any(f["severity"] != "info" for f in rep["findings"])
    assert raw / 2000 > 0.4
    assert holm / 2000 <= 0.065


def test_family_alpha_keeps_strong_findings_and_explains_dropped_ones():
    fs = _tested_findings([1e-4, 0.03] + [0.5] * 12)
    fs.append({"type": "judge_agreement", "severity": "high", "metrics": {"p_value": 0.9}})
    rep = build_report("t", fs, family_alpha=0.05)
    sev = [f["severity"] for f in rep["findings"]]
    assert sev[0] == "medium"
    assert sev[1] == "info"
    assert "Holm" in rep["findings"][1]["summary"]
    assert rep["findings"][1]["metrics"]["holm_p_value"] > 0.05
    # Findings whose severity does not rest on their own p-value are untouched.
    assert sev[-1] == "high"
    assert "holm_p_value" not in rep["findings"][-1]["metrics"]
    assert rep["meta"]["n_tests_corrected"] == 14


def test_without_family_alpha_the_report_is_unchanged():
    rep = build_report("t", _tested_findings([0.03, 0.5]))
    assert [f["severity"] for f in rep["findings"]] == ["medium", "info"]
    assert "family_alpha" not in rep["meta"]


def test_family_alpha_must_be_a_level():
    with pytest.raises(InputError):
        build_report("t", [], family_alpha=1.5)


def test_psi_and_ks_on_one_column_count_once_under_holm():
    import numpy as np

    from defacto.monitoring import ks_two_sample, psi

    rng = np.random.default_rng(0)
    fs = []
    for _ in range(3):
        a, b = rng.normal(size=200), rng.normal(size=200)
        fs += drift_findings({"psi": psi(a, b, seed=1), "ks": ks_two_sample(a, b, seed=1)})
    rep = build_report("t", fs, family_alpha=0.05)
    assert rep["meta"]["n_tests_corrected"] == 3
    by_key: dict = {}
    for f in rep["findings"]:
        m = f["metrics"]
        by_key.setdefault(m["hypothesis"], set()).add(m["holm_p_value"])
    # The PSI finding carries the adjusted p of the KS test on the same data.
    assert all(len(v) == 1 for v in by_key.values())


def test_tiny_drift_windows_carry_a_size_note():
    res = distribution_drift([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    text = " ".join(f["summary"] for f in drift_findings(res))
    assert "smaller window holds 3 items" in text
    assert all(f["severity"] in ("info", "low") for f in drift_findings(res))


def _clustered_null(rng, n_clusters=40, size=20, n_groups=4):
    # Accuracy varies by cluster (one prompt), group is fixed per cluster, and
    # the group has no effect.
    p = 1 / (1 + np.exp(-(1.0 + 1.5 * rng.standard_normal(n_clusters))))
    cl = np.repeat(np.arange(n_clusters), size)
    hit = rng.random(cl.size) < p[cl]
    grp = rng.integers(0, n_groups, n_clusters)[cl]
    return hit.astype(int).tolist(), grp.tolist(), cl.tolist()


def test_subgroup_test_keeps_its_level_on_clustered_items():
    # MT-Bench study: shuffling single items fired in most null draws when the
    # category is fixed per question (48% to 62%). Shuffling whole clusters holds the level.
    item, cluster = [], []
    for r in range(60):
        rng = np.random.default_rng(r)
        judge, grp, cl = _clustered_null(rng)
        gold = [1] * len(judge)
        a = analyze_judge(gold, judge, groups=grp, ci=False, n_permutations=300, seed=r)
        b = analyze_judge(
            gold, judge, groups=grp, clusters=cl, ci=False, n_permutations=300, seed=r
        )
        assert b["subgroup_bias"]["permutation"] == "cluster"
        item.append(a["subgroup_bias"]["p_value"] <= 0.05)
        cluster.append(b["subgroup_bias"]["p_value"] <= 0.05)
    assert np.mean(item) > 0.3
    assert np.mean(cluster) <= 0.12


def test_subgroup_test_shuffles_inside_clusters_when_groups_cross_them():
    rng = np.random.default_rng(5)
    p = 1 / (1 + np.exp(-(1.0 + 1.5 * rng.standard_normal(30))))
    cl = np.repeat(np.arange(30), 10)
    grp = np.tile(np.arange(2), 150)
    judge = (rng.random(cl.size) < p[cl] - 0.25 * grp).astype(int).tolist()
    res = analyze_judge([1] * cl.size, judge, groups=grp.tolist(), clusters=cl.tolist(), ci=False)
    assert res["subgroup_bias"]["permutation"] == "within_cluster"
    assert res["subgroup_bias"]["p_value"] <= 0.01


def test_calibration_test_finds_underconfidence():
    # ECE alone detected 5% underconfidence in 5.1% of 100-item samples, the
    # combination with Spiegelhalter's Z in 17.3%. At n = 300 the gap is wide.
    hits_joint, hits_ece = [], []
    for r in range(80):
        rng = np.random.default_rng(r)
        conf = 1 / 3 + (2 / 3) * rng.beta(4.0, 1.5, size=300)
        y = rng.random(300) < np.clip(conf + 0.05, 0, 1)
        res = ece(conf, y, seed=r, n_sim=500)
        hits_joint.append(res["p_value"] <= 0.05)
        hits_ece.append(res["p_value_ece"] <= 0.05)
    assert np.mean(hits_joint) > np.mean(hits_ece) + 0.15
    res = ece(conf, y, seed=0)
    assert res["spiegelhalter_z"] < 0
    assert res["test"] == "joint"
    assert ece(conf, y, seed=0, test="ece")["p_value"] == res["p_value_ece"]


def test_joint_calibration_test_holds_its_level():
    flags = []
    for r in range(200):
        rng = np.random.default_rng(1000 + r)
        conf = rng.uniform(0.4, 1.0, 100)
        flags.append(ece(conf, rng.random(100) < conf, seed=r, n_sim=400)["p_value"] <= 0.05)
    assert np.mean(flags) <= 0.09
