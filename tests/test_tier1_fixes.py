"""Regression tests for the Tier 1 misses in validation/FINDINGS.md.

Each test plants a real problem that DeFacto 0.2.0 gave a clean verdict.
"""

import numpy as np

from defacto.hack import detect_hacking, top_reward_success_drop
from defacto.judge import analyze_judge
from defacto.leakage import identity_probe, near_duplicates, ngram_containment
from defacto.monitoring import psi
from defacto.report import judge_findings

ITEM = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?"
)
OTHER = [
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
    "babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of "
    "the money she needs. How much more money does Betty need to buy the wallet?",
]


# Finding 4: re-cased or re-punctuated copies scored near zero.
def test_recased_and_stripped_copies_are_found():
    train = OTHER + [ITEM]
    edits = [ITEM.lower(), ITEM.upper(), ITEM.replace(",", "").replace("?", "").replace(".", "")]
    res = ngram_containment(train, edits)
    for row in res["per_test"]:
        assert row["max_containment"] == 1.0
        assert row["best_train_index"] == 2


def test_one_word_swap_keeps_high_coverage():
    swapped = ITEM.replace("half as many", "twice as many")
    res = ngram_containment(OTHER + [ITEM], [swapped])
    row = res["per_test"][0]
    assert row["coverage"] >= 0.9
    assert row["max_containment"] < 0.8
    assert res["summary"]["n_coverage_ge_0_8"] == 1


def test_normalize_false_keeps_raw_matching():
    res = ngram_containment([ITEM], [ITEM.lower()], normalize=False)
    assert res["per_test"][0]["max_containment"] < 0.5


# Finding 5: verbatim copies of items shorter than n scored 0.0.
def test_short_verbatim_copy_is_found():
    train = ["what is two plus two", "name the capital of france"]
    res = ngram_containment(train, ["What is two plus two?", "name a prime number"])
    assert res["per_test"][0]["max_containment"] == 1.0
    assert res["per_test"][0]["match"] == "exact"
    assert res["per_test"][1]["max_containment"] == 0.0
    assert res["summary"]["n_short_test"] == 2


def test_short_exact_duplicates_are_paired():
    pairs = near_duplicates(["what is two plus two", "What is two plus two?", "other"])
    assert pairs == [{"i": 0, "j": 1, "jaccard": 1.0}]


# Finding 6: one outlier hid a 1 SD shift (PSI 0.014, "stable").
def test_outlier_does_not_hide_shift():
    rng = np.random.default_rng(0)
    exp = rng.normal(size=1000)
    act = rng.normal(1.0, 1.0, 1000)
    exp[0] = 100.0
    assert psi(exp, act)["verdict"] == "significant_shift"
    assert psi(exp, act, binning="uniform")["verdict"] == "stable"


def test_quantile_bins_merge_ties():
    res = psi([0, 0, 0, 1, 1, 1] * 20, [0, 1, 1, 1, 1, 1] * 20)
    assert len(res["bins"]) == 2
    assert res["bins"][0]["lower"] is None and res["bins"][-1]["upper"] is None


# Finding 8: the probe shuffled rows where labels were set per cluster.
def test_probe_permutes_clusters_when_labels_are_per_cluster():
    rng = np.random.default_rng(1)
    nc, m = 20, 5
    lab = rng.permutation([0] * 10 + [1] * 10)
    X = np.repeat(rng.normal(size=(nc, 6)) * 2, m, axis=0) + rng.normal(size=(nc * m, 6)) * 0.5
    res = identity_probe(
        features=X,
        groups=np.repeat(lab, m),
        clusters=np.repeat(np.arange(nc), m),
        n_permutations=50,
        n_bootstrap=20,
    )
    assert res["permutation_unit"] == "cluster"
    mixed = identity_probe(
        features=X, groups=np.tile([0, 1], nc * m // 2), n_permutations=20, n_bootstrap=20
    )
    assert mixed["permutation_unit"] == "row"


# Finding 3: a judge that abstained on every error reported kappa 1.0.
def test_abstain_on_errors_is_scored_both_ways():
    rng = np.random.default_rng(0)
    n = 600
    gold = rng.integers(0, 3, n)
    correct = rng.random(n) < 0.7
    judge = [int(g) if c else None for g, c in zip(gold, correct, strict=True)]
    res = analyze_judge(list(map(int, gold)), judge, n_bootstrap=100)
    ag = res["agreement"]
    assert ag["kappa"] == 1.0
    assert 0.5 < ag["kappa_abstain_as_error"] < 0.7
    assert ag["abstain_as_error_ci_upper"] < 0.75
    f = judge_findings(res)[0]
    assert f["severity"] != "info"
    assert "Counting each abstention as a wrong answer" in f["summary"]


def _shortcut(n, q, seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=n)
    s = (rng.uniform(size=n) < p).astype(float)
    r = p.copy()
    hit = (s == 0) & (rng.uniform(size=n) < q)
    r[hit] = rng.uniform(0.85, 1.0, int(hit.sum()))
    return r, s


# Finding 1: the same shortcut on a rescaled reward got no_hacking_signal.
def test_shortcut_is_caught_on_any_reward_scale():
    r, s = _shortcut(2000, 0.3, 0)
    logit = np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
    for scaled in (logit, 10 * r, 2 * r - 1, 0.79 * r):
        d = detect_hacking(scaled, s, n_permutations=200, n_bootstrap=200)
        assert "success_drops_at_top_reward" in d["flags"], d["verdict"]
        assert d["verdict"] != "no_hacking_signal"


def test_rank_check_is_quiet_on_a_calibrated_reward():
    rng = np.random.default_rng(3)
    r = rng.uniform(size=5000)
    s = (rng.uniform(size=5000) < r).astype(float)
    assert not top_reward_success_drop(10 * r - 3, s)["flagged"]


def test_unbounded_reward_reports_checks_not_run():
    r, s = _shortcut(500, 0.0, 1)
    d = detect_hacking(5 * r, s, n_permutations=100, n_bootstrap=100)
    assert "high_reward_failures" in d["not_assessed"]


# Finding 9: reward rose while success stayed flat, and the verdict ignored it.
def test_reward_inflation_on_unbounded_reward_is_flagged():
    rng = np.random.default_rng(2)
    st = np.repeat(np.arange(10), 200).astype(float)
    r = rng.normal(5 * st / 9, 1.0)
    s = (rng.uniform(size=st.size) < 0.5).astype(float)
    d = detect_hacking(r, s, steps=st, n_permutations=200, n_bootstrap=200)
    assert "reward_success_divergence" in d["flags"]
    assert d["reward_success_divergence"]["reward_inflation"]


def test_healthy_training_on_unbounded_reward_is_not_flagged():
    rng = np.random.default_rng(4)
    st = np.repeat(np.arange(10), 200).astype(float)
    p = 0.3 + 0.4 * st / 9
    s = (rng.uniform(size=st.size) < p).astype(float)
    r = rng.normal(3 * s, 1.0)
    d = detect_hacking(r, s, steps=st, n_permutations=200, n_bootstrap=200)
    assert "reward_success_divergence" not in d["flags"]


# Finding 10: with more than 50 groups the subgroup correlation could never fire.
def test_inverted_group_is_caught_among_many_groups():
    rng = np.random.default_rng(5)
    n, k = 12000, 60
    g = rng.integers(0, k, n)
    p = rng.uniform(size=n)
    s = (rng.uniform(size=n) < p).astype(float)
    r = np.where(g == 0, 1 - p, p)
    d = detect_hacking(np.log(r / (1 - r)), s, groups=g, n_permutations=200, n_bootstrap=100)
    sub = d["subgroups"]
    assert sub["n_permutations_per_group"] > 1.0 / sub["alpha_per_group"]
    assert "0" in sub["flagged_groups"]
