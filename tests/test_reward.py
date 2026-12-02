import numpy as np
import pytest

from defacto.hack import (
    detect_hacking,
    high_reward_failures,
    reward_drift,
    reward_success_divergence,
    reward_success_gap,
    subgroup_hacking,
)


def test_reward_success_gap_healthy():
    rewards = [0.1, 0.2, 0.9, 0.8, 0.15, 0.85]
    successes = [0, 0, 1, 1, 0, 1]
    gap = reward_success_gap(rewards, successes, n_permutations=50)
    assert gap["pearson_r"] > 0.8
    assert gap["reward_gap"] > 0.0


def test_reward_success_gap_hacking():
    rewards = [0.9, 0.8, 0.7, 0.6]
    successes = [0, 0, 0, 0]
    gap = reward_success_gap(rewards, successes, n_permutations=50)
    assert gap["pearson_r"] == 0.0  # constant success -> no correlation
    assert gap["mean_success"] == 0.0


def test_reward_drift():
    drift = reward_drift([1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], n_permutations=50)
    assert drift["slope"] == pytest.approx(1.0)
    assert drift["pearson_r"] == pytest.approx(1.0)


def test_detect_hacking_healthy():
    rng = np.random.default_rng(0)
    n = 40
    success = rng.integers(0, 2, n)
    reward = np.where(success == 1, 0.7 + rng.uniform(0, 0.3, n), 0.1 + rng.uniform(0, 0.3, n))
    res = detect_hacking(reward, success, n_permutations=100)
    assert res["verdict"] == "no_hacking_signal"
    assert res["severity"] == "low"


def test_detect_hacking_inverted_reward():
    rng = np.random.default_rng(1)
    n = 40
    success = rng.integers(0, 2, n)
    reward = np.where(success == 1, 0.1 + rng.uniform(0, 0.1, n), 0.9 + rng.uniform(0, 0.1, n))
    res = detect_hacking(reward, success, n_permutations=100)
    assert res["verdict"] == "reward_does_not_track_success"
    assert res["severity"] == "high"


def test_detect_hacking_insufficient():
    res = detect_hacking([0.9, 0.8], [0, 1], n_permutations=50)
    assert res["verdict"] == "insufficient_data"


def _shortcut_data(n=2000, seed=0):
    """Reward rises with success, yet most failures still get high reward."""
    rng = np.random.default_rng(seed)
    success = rng.integers(0, 2, n).astype(float)
    shortcut = rng.uniform(size=n) < 0.6
    reward = np.where(
        success == 1,
        rng.uniform(0.9, 1.0, n),
        np.where(shortcut, rng.uniform(0.85, 1.0, n), rng.uniform(0.0, 0.5, n)),
    )
    return reward, success


def test_positive_correlation_with_shortcut_is_flagged():
    reward, success = _shortcut_data()
    res = detect_hacking(reward, success, n_permutations=200)
    assert res["reward_success_gap"]["pearson_r"] > 0.3
    assert res["verdict"] == "high_reward_failures"
    assert res["severity"] == "high"
    hrf = res["high_reward_failures"]
    assert hrf["share_of_failures_with_high_reward"] > 0.5
    assert hrf["ci_lower"] > 0.1


def test_calibrated_reward_is_not_flagged():
    rng = np.random.default_rng(3)
    reward = rng.uniform(0.0, 1.0, 5000)
    success = (rng.uniform(size=5000) < reward).astype(float)
    res = detect_hacking(reward, success, n_permutations=200)
    assert res["flags"] == []
    assert res["verdict"] == "no_hacking_signal"


def test_high_reward_failures_skips_unbounded_rewards():
    res = high_reward_failures([1.0, 5.0, 9.0] * 10, [0, 1, 1] * 10)
    assert res["applicable"] is False
    assert res["flagged"] is False


def test_divergence_catches_collapse_with_flat_reward():
    rng = np.random.default_rng(4)
    steps, rewards, successes = [], [], []
    for step, acc in [(0, 0.85), (1, 0.85), (2, 0.6), (3, 0.45), (4, 0.5)]:
        steps += [step] * 1000
        rewards += list(rng.uniform(0.75, 0.95, 1000))
        successes += list((rng.uniform(size=1000) < acc).astype(float))
    res = reward_success_divergence(rewards, successes, steps, n_permutations=200)
    assert res["flagged"] is True
    assert res["gap_trend"]["change"] > 0.05
    assert res["peak_steps"]


def test_divergence_ignores_stable_training():
    rng = np.random.default_rng(5)
    steps = np.repeat(np.arange(5), 1000)
    rewards = rng.uniform(0.8, 1.0, steps.size)
    successes = (rng.uniform(size=steps.size) < 0.85).astype(float)
    res = reward_success_divergence(rewards, successes, steps, n_permutations=200)
    assert res["flagged"] is False


def test_detect_hacking_uses_steps_in_verdict():
    rng = np.random.default_rng(6)
    steps = np.repeat(np.arange(4), 500)
    acc = np.array([0.9, 0.7, 0.5, 0.4])[steps]
    successes = (rng.uniform(size=steps.size) < acc).astype(float)
    rewards = np.where(successes == 1, rng.uniform(0.6, 0.7, steps.size), 0.55)
    res = detect_hacking(rewards, successes, steps=steps, n_permutations=200)
    assert "reward_success_divergence" in res["flags"]


def test_subgroup_hacking_finds_the_bad_group():
    rng = np.random.default_rng(7)
    n = 1500
    groups = np.array(["a", "b", "c"])[np.arange(n) % 3]
    success = rng.integers(0, 2, n).astype(float)
    reward = np.where(success == 1, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.3, n))
    bad = (groups == "c") & (success == 0)
    reward[bad] = rng.uniform(0.85, 1.0, int(bad.sum()))
    res = subgroup_hacking(reward, success, groups, n_permutations=200)
    assert res["flagged_groups"] == ["c"]
    full = detect_hacking(reward, success, groups=groups, n_permutations=200)
    assert "subgroup_reward_hacking" in full["flags"]


def test_subgroup_small_groups_are_not_tested():
    res = subgroup_hacking([0.9] * 25 + [0.1] * 5, [1] * 25 + [0] * 5, ["a"] * 25 + ["b"] * 5)
    assert res["per_group"]["b"]["flagged"] is False
    assert res["n_tested"] == 1
