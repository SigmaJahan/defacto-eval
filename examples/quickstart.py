"""DeFacto demo.

Run from the repo root:

    python examples/quickstart.py

Each section builds a small, self-contained example and prints the audit report.
"""

from defacto.hack import detect_hacking
from defacto.judge import analyze_judge
from defacto.leakage import identity_probe, ngram_containment
from defacto.monitoring import distribution_drift
from defacto.report import (
    build_report,
    contamination_findings,
    drift_findings,
    hacking_findings,
    judge_findings,
    probe_findings,
    render_markdown,
)


def demo_judge():
    gold = ["yes"] * 40 + ["no"] * 40
    judge = ["yes"] * 38 + ["no"] * 2 + ["yes"] * 8 + ["no"] * 32
    confidence = [0.9] * 38 + [0.6] * 2 + [0.7] * 8 + [0.9] * 32
    groups = ["group-a"] * 40 + ["group-b"] * 40
    result = analyze_judge(gold, judge, confidence=confidence, groups=groups, seed=0)
    return build_report("demo-judge", judge_findings(result))


def demo_contamination():
    train = [
        "the quick brown fox jumps over the lazy dog",
        "a different sentence about weather and climate",
    ]
    test = [
        "the quick brown fox jumps over the lazy dog",
        "completely unrelated text about cooking pasta",
    ]
    result = ngram_containment(train, test, n=3)
    return build_report("demo-benchmark", contamination_findings(result))


def demo_probe():
    # Two datasets with distinct style; the probe should detect group identity.
    texts = ["alpha beta gamma delta epsilon"] * 30 + ["zeta eta theta iota kappa"] * 30
    groups = ["dataset-a"] * 30 + ["dataset-b"] * 30
    result = identity_probe(texts=texts, groups=groups, n_bootstrap=200, n_permutations=200, seed=0)
    return build_report("demo-datasets", probe_findings(result))


def demo_hack():
    rewards = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
    successes = [0, 0, 0, 0, 0, 0]
    steps = [1, 2, 3, 4, 5, 6]
    result = detect_hacking(rewards, successes, steps=steps, seed=0)
    return build_report("demo-reward-model", hacking_findings(result))


def demo_drift():
    import numpy as np

    reference = np.random.default_rng(0).normal(0, 1, 2000)
    live = np.random.default_rng(1).normal(0.6, 1, 2000)
    result = distribution_drift(reference, live)
    return build_report("demo-score-distribution", drift_findings(result))


if __name__ == "__main__":
    reports = (demo_judge(), demo_contamination(), demo_probe(), demo_hack(), demo_drift())
    for report in reports:
        print(render_markdown(report))
        print()
