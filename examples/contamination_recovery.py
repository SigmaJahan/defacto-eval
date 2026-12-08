"""Contamination-recovery experiment.

Demonstrates that DeFacto's leakage metrics track a known, injected amount of
contamination. This is a controlled sanity check on synthetic data, not a claim
about any production system.

Part one injects near-copies of training documents into a test set and shows
that n-gram containment rises with the injected fraction. Part two runs the
held-out identity probe on documents from two sources and reports the balanced
accuracy against chance.

Run from the repo root:

    python examples/contamination_recovery.py

The printed tables are reproduced in docs/case-study.md.
"""

from __future__ import annotations

import numpy as np

from defacto.leakage import identity_probe, ngram_containment


def _source_vocab(source: int, size: int = 400) -> list[str]:
    return [f"s{source}_{i}" for i in range(size)]


def _document(rng: np.random.Generator, vocab: list[str], length: int = 40) -> str:
    return " ".join(rng.choice(vocab, size=length, replace=True))


def _containment_recovery() -> None:
    rng = np.random.default_rng(42)
    n_train = 200
    n_test = 200

    train = [_document(rng, _source_vocab(int(rng.integers(0, 5)))) for _ in range(n_train)]
    clean = [_document(rng, _source_vocab(int(rng.integers(100, 105)))) for _ in range(n_test)]
    contaminated = []
    for _ in range(n_test):
        base = train[int(rng.integers(0, n_train))].split()
        base[int(rng.integers(0, len(base)))] = "injected"
        contaminated.append(" ".join(base))

    print("Contamination recovery, n-gram containment (n=5)")
    print()
    print("| Injected share | Mean containment | Items with containment 0.8 or more |")
    print("|---|---|---|")
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        n_cont = int(n_test * f)
        test = clean[: n_test - n_cont] + contaminated[:n_cont]
        s = ngram_containment(train, test, n=5)["summary"]
        print(f"| {f:.0%} | {s['mean_max_containment']:.3f} | {s['n_containment_ge_0_8']} |")
    print()


def _identity_probe_demo() -> None:
    rng = np.random.default_rng(7)
    texts = []
    groups = []
    clusters = []
    c = 0
    for src in (0, 1):
        vocab = _source_vocab(src, size=8)
        for _ in range(80):
            texts.append(_document(rng, vocab, 16))
            groups.append(f"source-{src}")
            clusters.append(c)
            c += 1

    res = identity_probe(
        texts=texts,
        groups=groups,
        clusters=clusters,
        n_bootstrap=200,
        n_permutations=200,
        seed=0,
        held_out=0.2,
    )
    print("Identity probe, held-out clusters")
    print()
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| Balanced accuracy, held-out | {res['balanced_accuracy']:.3f} |")
    print(f"| Chance (1/K) | {res['chance']:.3f} |")
    print(f"| Permutation p-value | {res['p_value']:.4f} |")
    print(f"| Train items | {res['n_train']} |")
    print(f"| Test items | {res['n_test']} |")
    print(f"| Verdict | {res['verdict']} |")


if __name__ == "__main__":
    _containment_recovery()
    _identity_probe_demo()
