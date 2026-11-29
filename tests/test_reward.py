import pytest

from veriscope.hack import detect_hacking, reward_drift, reward_success_gap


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


def test_detect_hacking_verdicts():
    healthy = detect_hacking([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1], n_permutations=50)
    assert healthy["verdict"] == "no_hacking_signal"
    hacked = detect_hacking([0.9, 0.8, 0.7, 0.6], [0, 0, 0, 0], n_permutations=50)
    assert hacked["verdict"] == "reward_does_not_track_success"
    assert hacked["severity"] == "high"
