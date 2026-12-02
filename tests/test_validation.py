"""Regression tests for the input checks.

Each test reproduces a failure from validation/FINDINGS.md, where a bad input
either crashed with a traceback or produced a confident wrong answer.
"""

import json

import numpy as np
import pytest

from defacto._validate import InputError
from defacto.cli import main
from defacto.hack import detect_hacking, subgroup_hacking
from defacto.judge import analyze_judge, cohen_kappa
from defacto.leakage import identity_probe, ngram_containment
from defacto.monitoring import distribution_drift, psi
from defacto.report import drift_findings, hacking_findings, judge_findings


def _shortcut(n=400, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, n).astype(float)
    r = np.clip(0.7 * s + 0.15 + rng.normal(0, 0.05, n), 0, 1)
    return r, s


# Finding 2: one NaN among the rewards turned every check off.
def test_nan_reward_raises_with_row():
    r, s = _shortcut()
    r[17] = np.nan
    with pytest.raises(InputError, match="row\\(s\\) 17"):
        detect_hacking(r, s, n_permutations=50, n_bootstrap=50)


def test_nan_reward_omit_drops_and_reports():
    r, s = _shortcut()
    r[17] = np.inf
    out = detect_hacking(r, s, n_permutations=50, n_bootstrap=50, nan_policy="omit")
    assert out["n_dropped"] == 1
    assert out["dropped_rows"] == [17]
    assert np.isfinite(out["reward_success_gap"]["pearson_r"])
    assert out["verdict"] != "weak_reward_success_signal"


def test_success_outside_unit_interval_raises():
    with pytest.raises(InputError, match="successes must be in"):
        detect_hacking([0.1, 0.2, 0.3], [0, 1, 2])


def test_bad_hacking_arguments_raise():
    r, s = _shortcut(40)
    with pytest.raises(InputError, match="alpha"):
        detect_hacking(r, s, alpha=1.5)
    with pytest.raises(InputError, match="n_permutations"):
        detect_hacking(r, s, n_permutations=0)


def test_group_keys_that_print_alike_raise():
    r, s = _shortcut(40)
    groups = [1] * 20 + ["1"] * 20
    with pytest.raises(InputError, match="print the same"):
        subgroup_hacking(r, s, groups)


# Finding 7: one NaN in the reference hid a 2 SD shift (PSI 0.014, "stable").
def test_nan_in_psi_reference_raises():
    rng = np.random.default_rng(0)
    exp = rng.normal(0, 1, 2000)
    act = rng.normal(2, 1, 2000)
    exp[5] = np.nan
    with pytest.raises(InputError, match="expected"):
        psi(exp, act)
    out = psi(exp, act, nan_policy="omit")
    assert out["n_dropped_expected"] == 1
    assert out["verdict"] == "significant_shift"


@pytest.mark.parametrize("bins", [0, 1, -2])
def test_psi_bins_below_two_raise(bins):
    with pytest.raises(InputError, match="bins"):
        psi([0.1, 0.2], [0.3, 0.4], bins=bins)


def test_drift_findings_survive_missing_numbers():
    fs = drift_findings({"psi": {"psi": float("nan"), "verdict": "stable"}})
    assert "n/a" in fs[0]["summary"]


# Finding 19: 2-class gold against 3-class predictions gave a low kappa with no warning.
def test_label_mismatch_is_reported():
    gold = ["entailment", "non-entailment"] * 20
    judge = ["entailment", "neutral", "contradiction", "entailment"] * 10
    res = analyze_judge(gold, judge, ci=False)
    assert any("never appear in gold" in w for w in res["warnings"])
    types = [f["type"] for f in judge_findings(res)]
    assert "judge_label_mismatch" in types


def test_case_only_label_difference_is_reported():
    res = analyze_judge(["Yes", "No"] * 10, ["yes", "no"] * 10, ci=False)
    assert any("differ only in case" in w for w in res["warnings"])


def test_matching_labels_give_no_warning():
    res = analyze_judge(["a", "b"] * 10, ["a", "b", "b", "a"] * 5, ci=False)
    assert res["warnings"] == []


def test_label_outside_given_labels_raises():
    with pytest.raises(InputError, match="not in labels"):
        cohen_kappa(["a", "b", "c"], ["a", "b", "c"], labels=["a", "b"])


# Severity ignored sample size: zero answered items read "kappa 0.000", rated high.
def test_all_abstain_kappa_not_assessed():
    res = analyze_judge(["a", "b", "a"], [None, None, None], ci=False)
    assert np.isnan(res["agreement"]["kappa"])
    f = judge_findings(res)[0]
    assert "not assessed" in f["summary"]
    assert f["severity"] == "info"


def test_null_confidence_on_answered_row_raises():
    with pytest.raises(InputError, match="confidence\\[1\\]"):
        analyze_judge(["a", "b"], ["a", "b"], confidence=[0.9, None], ci=False)


def test_null_confidence_on_abstained_row_is_allowed():
    res = analyze_judge(["a", "b", "a"], ["a", None, "b"], confidence=[0.9, None, 0.6], ci=False)
    assert res["calibration"]["n"] == 2


# Wrong rows: confident_error_indices pointed at positions among answered items.
def test_confident_error_indices_point_to_original_rows():
    gold = ["a", "a", "a", "a"]
    judge = [None, None, "b", "a"]
    res = analyze_judge(gold, judge, confidence=[0.5, 0.5, 0.95, 0.95], ci=False)
    assert res["confident_errors"]["confident_error_indices"] == [2]


# Silent bad arguments in leakage: n = 0 scored disjoint texts at 1.0, "Word" became char mode.
def test_leakage_bad_arguments_raise():
    with pytest.raises(InputError, match="n must be at least 1"):
        ngram_containment(["a b c"], ["x y z"], n=0)
    with pytest.raises(InputError, match="tokenizer"):
        ngram_containment(["a b c"], ["a b c"], n=1, tokenizer="Word")
    with pytest.raises(InputError, match="expected a string"):
        ngram_containment([1, 2], ["a b"], n=1)
    with pytest.raises(InputError, match="at least one train"):
        ngram_containment([], [], n=1)


def test_probe_needs_two_groups():
    with pytest.raises(InputError, match="two groups"):
        identity_probe(texts=["a b c"] * 10, groups=["g"] * 10, n=1)


def test_hacking_findings_survive_missing_numbers():
    fs = hacking_findings({"reward_success_gap": {"pearson_r": float("nan")}, "verdict": "x"})
    assert "n/a" in fs[0]["summary"]


def test_drift_rejects_dict_input():
    with pytest.raises(InputError, match="sequence of numbers"):
        distribution_drift({"a": 1}, [1.0, 2.0])


# Tier 4, CLI: 28 of 48 malformed inputs ended in a traceback.
def _run(tmp_path, capsys, argv, files):
    paths = {}
    for name, content in files.items():
        p = tmp_path / name
        p.write_text(content)
        paths[name] = str(p)
    rc = main([paths.get(a, a) for a in argv])
    return rc, capsys.readouterr().err


@pytest.mark.parametrize(
    "argv,files,needle",
    [
        (["judge", "r"], {"r": json.dumps([{"judge": 1}] * 5)}, "no 'gold' field"),
        (["judge", "r"], {"r": json.dumps([{"gold": 1}] * 5)}, "no 'judge' field"),
        (
            ["judge", "r"],
            {
                "r": json.dumps(
                    [{"gold": 1, "judge": 1, "confidence": 0.9}, {"gold": 0, "judge": 1}]
                )
            },
            "no 'confidence' field",
        ),
        (
            ["judge", "r"],
            {"r": json.dumps([{"gold": 1, "judge": 1, "confidence": None}])},
            "confidence[0]",
        ),
        (["judge", "r"], {"r": "[1, 2, 3]"}, "expected an object"),
        (["judge", "r"], {"r": json.dumps({"gold": [1, 0], "judge": [1]})}, "different lengths"),
        (["judge", "r"], {"r": "null"}, "expected a JSON list"),
        (["judge", "/nonexistent/x.json"], {}, "file not found"),
        (["hack", "r"], {"r": "[]"}, "no records"),
        (["hack", "r"], {"r": json.dumps([{"reward": 0.5}] * 30)}, "no 'success' field"),
        (
            ["hack", "r"],
            {
                "r": json.dumps(
                    [{"reward": 0.9, "success": 1}] * 30 + [{"reward": None, "success": 0}]
                )
            },
            "row(s) 30",
        ),
        (["drift", "--expected", "e", "--actual", "a"], {"e": "[]", "a": "[1]"}, "no values"),
        (
            ["drift", "--expected", "e", "--actual", "a"],
            {"e": "score\n1\n2", "a": "[1]"},
            "'score'",
        ),
        (
            ["drift", "--expected", "e", "--actual", "a"],
            {"e": "[1, NaN, 2]", "a": "[1, 2]"},
            "row(s) 1",
        ),
        (
            ["drift", "--expected", "e", "--actual", "a", "--bins", "0"],
            {"e": "[1]", "a": "[2]"},
            "bins",
        ),
        (
            ["contamination", "--train", "t", "--test", "s"],
            {"t": "[1, 2]", "s": '["a"]'},
            "expected a string",
        ),
        (["report", "f"], {"f": "[]"}, "'findings' list"),
        (["report", "f"], {"f": json.dumps({"findings": ["x"]})}, "finding 0"),
    ],
)
def test_cli_malformed_input_gives_clean_error(tmp_path, capsys, argv, files, needle):
    rc, err = _run(tmp_path, capsys, argv, files)
    assert rc == 2
    assert "Traceback" not in err
    assert err.startswith(f"defacto {argv[0]}: error:")
    assert needle in err


def test_cli_hack_nan_policy_omit(tmp_path, capsys):
    rows = [{"reward": 0.9 * (i % 2), "success": i % 2} for i in range(40)]
    rows.append({"reward": None, "success": 1})
    rc, _ = _run(
        tmp_path,
        capsys,
        ["hack", "r", "--nan-policy", "omit", "--n-permutations", "50", "--format", "json"],
        {"r": json.dumps(rows)},
    )
    assert rc == 0


def test_reports_mention_dropped_rows():
    r, s = _shortcut()
    r[3] = np.nan
    out = detect_hacking(r, s, n_permutations=50, n_bootstrap=50, nan_policy="omit")
    assert (
        "1 row(s) with missing or infinite values were dropped"
        in hacking_findings(out)[0]["summary"]
    )
    res = distribution_drift([1.0, np.nan, 2.0, 3.0], [1.0, 2.0, 3.0], nan_policy="omit")
    assert "Dropped 1 reference" in drift_findings(res)[0]["summary"]
