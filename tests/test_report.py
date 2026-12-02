from defacto.report import (
    build_report,
    contamination_findings,
    drift_findings,
    governance_mapping,
    hacking_findings,
    judge_findings,
    probe_findings,
    render_markdown,
    to_json,
)


def test_build_report_attaches_frameworks():
    report = build_report("example", [{"type": "judge_agreement", "title": "T"}])
    assert report["meta"]["tool"] == "defacto"
    f = report["findings"][0]
    assert f["severity"] == "info"
    assert any("NIST" in fr["framework"] for fr in f["frameworks"])


def test_governance_mapping_known():
    refs = governance_mapping("leakage_contamination")
    assert len(refs) >= 3
    assert governance_mapping("not_a_type") == []


def test_render_markdown_and_json():
    report = build_report(
        "demo",
        judge_findings({"agreement": {"kappa": 0.8, "n_pairs": 10, "n_abstained": 2}}),
    )
    md = render_markdown(report)
    assert "# DeFacto Audit Report" in md
    assert "Judge agreement" in md
    data = to_json(report)
    assert '"defacto"' in data


def test_judge_findings_full():
    result = {
        "agreement": {
            "kappa": 0.5,
            "n_pairs": 20,
            "n_abstained": 1,
            "po": 0.7,
            "pe": 0.4,
            "ci_lower": 0.3,
            "ci_upper": 0.7,
        },
        "abstention": {
            "n_total": 21,
            "n_answered": 20,
            "n_abstained": 1,
            "abstention_rate": 1 / 21,
            "accuracy_answered": 0.85,
        },
        "classification": {"accuracy": 0.8, "macro_f1": 0.7, "weighted_f1": 0.75, "n": 20},
        "calibration": {"ece": 0.1, "mce": 0.2, "n": 20},
        "confident_errors": {
            "threshold": 0.8,
            "n_confident": 10,
            "n_confident_errors": 2,
            "confident_error_rate": 0.2,
        },
        "risk_coverage": {"n_answered": 20, "risk": [0.5, 0.3, 0.1], "coverage": [0.1, 0.5, 1.0]},
        "subgroup_bias": {
            "max_accuracy_gap": 0.1,
            "per_group": {
                "g1": {"n": 10, "accuracy": 0.9, "kappa": 0.8},
                "g2": {"n": 10, "accuracy": 0.8, "kappa": 0.6},
            },
        },
    }
    types = {f["type"] for f in judge_findings(result)}
    assert types == {
        "judge_agreement",
        "judge_abstention",
        "judge_classification",
        "judge_calibration",
        "judge_confident_errors",
        "judge_risk_coverage",
        "judge_bias",
    }


def test_judge_findings_high_severities():
    result = {
        "agreement": {"kappa": 0.2, "n_pairs": 200, "n_abstained": 0},
        "abstention": {
            "n_total": 200,
            "n_answered": 200,
            "n_abstained": 0,
            "abstention_rate": 0.0,
            "accuracy_answered": 0.5,
        },
        "classification": {"accuracy": 0.5, "macro_f1": 0.3, "weighted_f1": 0.4, "n": 200},
        "calibration": {"ece": 0.3, "mce": 0.5, "n": 200},
        "confident_errors": {
            "threshold": 0.8,
            "n_confident": 10,
            "n_confident_errors": 5,
            "confident_error_rate": 0.5,
        },
        "risk_coverage": {"n_answered": 200, "risk": [0.9], "coverage": [1.0]},
        "subgroup_bias": {
            "max_accuracy_gap": 0.3,
            "per_group": {
                "g1": {"n": 10, "accuracy": 1.0, "kappa": 1.0},
                "g2": {"n": 10, "accuracy": 0.7, "kappa": 0.4},
            },
        },
    }
    sev = {f["type"]: f["severity"] for f in judge_findings(result)}
    assert sev["judge_agreement"] == "high"
    assert sev["judge_calibration"] == "high"
    assert sev["judge_confident_errors"] == "high"
    assert sev["judge_bias"] == "high"
    assert sev["judge_classification"] == "high"


def test_probe_findings_all_verdicts():
    base = {"chance": 0.5, "n_groups": 2, "n_rows": 100, "p_value": 0.001}
    fs = probe_findings(
        {**base, "balanced_accuracy": 0.9, "verdict": "strong_group_identity_signal"}
    )
    assert fs[0]["severity"] == "high"
    fs = probe_findings({**base, "balanced_accuracy": 0.7, "verdict": "group_identity_signal"})
    assert fs[0]["severity"] == "medium"
    fs = probe_findings(
        {**base, "balanced_accuracy": 0.5, "p_value": 0.9, "verdict": "no_group_identity_signal"}
    )
    assert fs[0]["severity"] == "info"


def test_contamination_findings_levels():
    high = contamination_findings(
        {
            "summary": {
                "n_train": 100,
                "n_test": 50,
                "mean_max_containment": 0.9,
                "max_containment": 1.0,
                "n_containment_ge_0_5": 30,
                "n_containment_ge_0_8": 20,
            }
        }
    )
    assert high[0]["severity"] == "high"
    mid = contamination_findings(
        {
            "summary": {
                "n_train": 100,
                "n_test": 50,
                "mean_max_containment": 0.6,
                "max_containment": 0.7,
                "n_containment_ge_0_5": 20,
                "n_containment_ge_0_8": 0,
            }
        }
    )
    assert mid[0]["severity"] == "medium"
    low = contamination_findings(
        {
            "summary": {
                "n_train": 100,
                "n_test": 50,
                "mean_max_containment": 0.1,
                "max_containment": 0.2,
                "n_containment_ge_0_5": 0,
                "n_containment_ge_0_8": 0,
            }
        }
    )
    assert low[0]["severity"] == "low"


def test_hacking_findings_with_drift():
    fs = hacking_findings(
        {
            "verdict": "no_hacking_signal",
            "severity": "low",
            "reward_success_gap": {
                "pearson_r": 0.9,
                "p_value": 0.01,
                "n": 30,
                "mean_reward": 0.5,
                "mean_success": 0.5,
                "spearman_rho": 0.9,
            },
            "reward_drift": {
                "slope": 0.01,
                "intercept": 0.5,
                "pearson_r": 0.1,
                "p_value": 0.4,
                "n": 30,
            },
        }
    )
    assert fs[0]["type"] == "reward_hacking"
    assert fs[0]["severity"] == "low"
    assert fs[1]["type"] == "reward_drift"
    assert fs[1]["severity"] == "info"


def test_drift_findings():
    fs = drift_findings(
        {
            "psi": {"psi": 0.3, "verdict": "significant_shift", "n_expected": 100, "n_actual": 100},
            "ks": {
                "d": 0.4,
                "p_value": 0.001,
                "significant": True,
                "n_expected": 100,
                "n_actual": 100,
            },
        }
    )
    assert len(fs) == 2
    assert fs[0]["severity"] == "high"
    assert fs[1]["severity"] == "medium"


def test_hacking_findings_report_each_fired_check():
    import numpy as np

    from defacto.hack import detect_hacking
    from defacto.report import build_report, hacking_findings

    rng = np.random.default_rng(0)
    n = 1500
    groups = np.array(["a", "b", "c"])[np.arange(n) % 3]
    success = rng.integers(0, 2, n).astype(float)
    reward = np.where(success == 1, rng.uniform(0.85, 1.0, n), rng.uniform(0.0, 0.3, n))
    bad = (groups == "c") & (success == 0)
    reward[bad] = rng.uniform(0.85, 1.0, int(bad.sum()))
    res = detect_hacking(reward, success, groups=groups, n_permutations=100)
    report = build_report("t", hacking_findings(res))
    types = [f["type"] for f in report["findings"]]
    assert "subgroup_reward_hacking" in types
    assert all(f["frameworks"] for f in report["findings"] if f["type"] != "reward_drift")
