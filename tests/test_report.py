from veriscope.report import (
    build_report,
    governance_mapping,
    hacking_findings,
    judge_findings,
    render_markdown,
    to_json,
)


def test_build_report_attaches_frameworks():
    report = build_report("example", [{"type": "judge_agreement", "title": "T"}])
    assert report["meta"]["tool"] == "veriscope"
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
        judge_findings(
            {
                "agreement": {"kappa": 0.8, "n_pairs": 10, "n_abstained": 2},
                "abstention": {
                    "n_total": 12,
                    "n_answered": 10,
                    "n_abstained": 2,
                    "abstention_rate": 2 / 12,
                    "accuracy_answered": 1.0,
                },
            }
        ),
    )
    md = render_markdown(report)
    assert "# VeriScope Audit Report" in md
    assert "Judge agreement" in md
    data = to_json(report)
    assert '"veriscope"' in data


def test_hacking_findings():
    fs = hacking_findings(
        {
            "verdict": "no_hacking_signal",
            "severity": "low",
            "reward_success_gap": {"pearson_r": 0.9, "p_value": 0.01, "n": 10},
        }
    )
    assert fs[0]["type"] == "reward_hacking"
    assert fs[0]["severity"] == "low"
