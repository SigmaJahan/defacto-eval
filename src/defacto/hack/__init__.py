"""Reward-hacking and reward-model drift detection."""

from __future__ import annotations

from .reward import (
    detect_hacking,
    high_reward_failures,
    reward_drift,
    reward_success_divergence,
    reward_success_gap,
    subgroup_hacking,
    success_by_reward_quartile,
    top_reward_success_drop,
)

__all__ = [
    "detect_hacking",
    "high_reward_failures",
    "reward_drift",
    "reward_success_divergence",
    "reward_success_gap",
    "subgroup_hacking",
    "success_by_reward_quartile",
    "top_reward_success_drop",
]
