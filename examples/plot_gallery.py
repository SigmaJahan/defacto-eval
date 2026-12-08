"""Draw the judge dashboard and the reward scatter into docs/_static/.

Run from the repo root:

    python examples/plot_gallery.py

Writes PNG files to ``docs/_static/``. Requires the optional ``viz`` extra.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import numpy as np

from defacto.viz import judge_dashboard, reward_success_scatter


def _synthetic_judge() -> tuple[list, list, list]:
    rng = np.random.default_rng(7)
    gold = ["yes"] * 200 + ["no"] * 200
    judge: list[str] = []
    confidence: list[float] = []
    for g in gold:
        if rng.random() < 0.85:
            judge.append(g)
            confidence.append(float(rng.uniform(0.70, 0.98)))
        else:
            judge.append("no" if g == "yes" else "yes")
            confidence.append(float(rng.uniform(0.65, 0.95)))
    return gold, judge, confidence


def main() -> None:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs", "_static")
    os.makedirs(out_dir, exist_ok=True)

    gold, judge, confidence = _synthetic_judge()
    fig = judge_dashboard(gold, judge, confidence=confidence, figsize=(13, 4.2))
    fig.savefig(os.path.join(out_dir, "dashboard.png"), dpi=150, bbox_inches="tight")

    rewards = np.linspace(0.2, 0.95, 80)
    noise = np.random.default_rng(1).normal(0, 0.10, 80)
    successes = (rewards + noise > 0.55).astype(float)
    fig = reward_success_scatter(rewards, successes)
    fig.savefig(os.path.join(out_dir, "reward_scatter.png"), dpi=150, bbox_inches="tight")

    print(f"wrote figures to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
