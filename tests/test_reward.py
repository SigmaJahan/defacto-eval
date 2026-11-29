import numpy as np
import pytest

from defacto.hack import detect_hacking, reward_drift, reward_success_gap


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
