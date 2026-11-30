import json

from defacto.cli import main


def test_cli_drift_csv(tmp_path):
    expected = tmp_path / "expected.json"
    actual = tmp_path / "actual.json"
    expected.write_text(json.dumps([0.0] * 100 + [1.0] * 100))
    actual.write_text(json.dumps([1.0] * 100 + [2.0] * 100))
    out = tmp_path / "report.csv"
    rc = main(
        [
            "drift",
            "--expected",
            str(expected),
            "--actual",
            str(actual),
            "--format",
            "csv",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    text = out.read_text()
    assert "metric_psi" in text
    assert "metric_d" in text


def test_cli_judge_csv(tmp_path):
    records = tmp_path / "records.json"
    records.write_text(json.dumps([{"gold": "a", "judge": "a"}, {"gold": "b", "judge": "b"}]))
    out = tmp_path / "out.csv"
    rc = main(["judge", str(records), "--format", "csv", "--output", str(out)])
    assert rc == 0
    assert "metric_kappa" in out.read_text()


def test_cli_judge_plot(tmp_path):
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps(
            [
                {"gold": "a", "judge": "a", "confidence": 0.9},
                {"gold": "b", "judge": "b", "confidence": 0.8},
            ]
        )
    )
    plot = tmp_path / "dash.png"
    rc = main(["judge", str(records), "--plot", str(plot), "--output", str(tmp_path / "r.md")])
    assert rc == 0
    assert plot.exists()


def test_cli_hack_reads_groups(tmp_path):
    import json

    from defacto.cli import main

    rows = []
    for i in range(300):
        success = i % 2
        group = "c" if i % 3 == 0 else "a"
        reward = 0.95 if (success or group == "c") else 0.1
        rows.append({"reward": reward, "success": success, "group": group})
    src = tmp_path / "r.json"
    src.write_text(json.dumps(rows))
    out = tmp_path / "r.json.out"
    assert (
        main(["hack", str(src), "--n-permutations", "50", "--format", "json", "-o", str(out)]) == 0
    )
    types = [f["type"] for f in json.loads(out.read_text())["findings"]]
    assert "subgroup_reward_hacking" in types
