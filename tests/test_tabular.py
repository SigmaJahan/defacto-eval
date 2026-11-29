import pytest

from defacto.report import build_report, findings_table, to_csv


def _report():
    return build_report(
        "demo",
        [
            {
                "type": "judge_agreement",
                "severity": "low",
                "title": "Judge agreement",
                "summary": "kappa summary",
                "metrics": {"kappa": 0.8, "n_pairs": 10},
            }
        ],
    )


def test_findings_table():
    rows = findings_table(_report())
    assert len(rows) == 1
    assert rows[0]["id"] == "judge_agreement"
    assert rows[0]["severity"] == "low"
    assert rows[0]["metric_kappa"] == pytest.approx(0.8)


def test_to_csv(tmp_path):
    out = tmp_path / "report.csv"
    path = to_csv(_report(), str(out))
    assert path == str(out)
    text = out.read_text()
    assert "id" in text
    assert "metric_kappa" in text


def test_to_dataframe():
    pytest.importorskip("pandas")
    from defacto.report import to_dataframe

    df = to_dataframe(_report())
    assert "id" in df.columns
    assert len(df) == 1
