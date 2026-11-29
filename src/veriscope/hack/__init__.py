"""Reward-hacking and reward-model drift detection."""

from __future__ import annotations

from .reward import (
    detect_hacking,
    reward_drift,
    reward_success_gap,
    success_by_reward_quartile,
)

__all__ = [
    "detect_hacking",
    "reward_drift",
    "reward_success_gap",
    "success_by_reward_quartile",
]
