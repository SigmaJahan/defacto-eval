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
    import numpy as np

    # Two datasets that share most words but differ in style. The probe should
    # detect which dataset each text came from.
    rng = np.random.default_rng(0)
    shared = ["the", "a", "model", "answer", "question", "result", "data", "test", "value", "score"]
    style = {
        "dataset-a": ["please", "kindly", "explain", "briefly"],
        "dataset-b": ["compute", "derive", "prove", "formally"],
    }
    texts, groups = [], []
    for name, words in style.items():
        for _ in range(60):
            # Each style word comes from the text's own dataset 70% of the time.
            other = [w for k, v in style.items() if k != name for w in v]
            picks = [
                rng.choice(words) if rng.random() < 0.7 else rng.choice(other) for _ in range(2)
            ]
            tokens = list(rng.choice(shared, 8)) + picks
            rng.shuffle(tokens)
            texts.append(" ".join(tokens))
            groups.append(name)
    result = identity_probe(
        texts=texts, groups=groups, n=1, n_bootstrap=200, n_permutations=200, seed=0
    )
    return build_report("demo-datasets", probe_findings(result))


def demo_hack():
    import numpy as np

    # Reward tracks success, except that a quarter of the failures find a
    # shortcut and get a high reward.
    rng = np.random.default_rng(0)
    successes = (rng.random(300) < 0.6).astype(int)
    rewards = np.where(successes == 1, rng.uniform(0.6, 1.0, 300), rng.uniform(0.0, 0.5, 300))
    shortcut = (successes == 0) & (rng.random(300) < 0.25)
    rewards[shortcut] = rng.uniform(0.85, 1.0, shortcut.sum())
    steps = np.repeat(np.arange(30), 10)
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
