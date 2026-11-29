"""Train/test overlap check on GSM8K.

Runs three DeFacto leakage checks on the questions in the GSM8K train and test
splits. It needs no GPU and no model.

1. ``ngram_containment``: for each test question, the largest share of its word
   n-grams found in any single train question.
2. ``near_duplicates``: question pairs whose word n-gram Jaccard similarity is
   at or above a threshold, counted within train, within test, and across the
   split.
3. ``identity_probe``: whether a held-out ridge probe on hashed n-gram features
   can tell a train question from a test question better than chance.

The data comes from https://github.com/openai/grade-school-math (MIT license),
pinned to one commit. The script downloads the two JSONL files on first run
into ``--data-dir`` and checks their SHA-256 hashes. Pass ``--no-download`` to
use files you placed there yourself.

Run from the repo root:

    python examples/gsm8k_overlap.py

The printed tables are reproduced in docs/gsm8k-overlap.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

from defacto.leakage import identity_probe, near_duplicates, ngram_containment

COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
BASE_URL = (
    f"https://raw.githubusercontent.com/openai/grade-school-math/{COMMIT}/grade_school_math/data"
)
FILES: dict[str, str | None] = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(data_dir: Path, download: bool) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, expected in FILES.items():
        path = data_dir / name
        if not path.exists():
            if not download:
                raise SystemExit(f"{path} is missing and --no-download is set")
            print(f"Downloading {BASE_URL}/{name}")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", path)
        digest = _sha256(path)
        if expected is not None and digest != expected:
            raise SystemExit(f"{path} has SHA-256 {digest}, expected {expected}")
        paths[name] = path
    return paths


def load_questions(path: Path) -> list[str]:
    questions = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(json.loads(line)["question"])
    return questions


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace. Punctuation stays attached to words."""
    return " ".join(text.lower().split())


def run_containment(train: list[str], test: list[str], ns: tuple[int, ...]) -> dict:
    print("## N-gram containment, test questions against train questions")
    print()
    print(
        "| n | Mean max containment | Max | Test items with any overlap "
        "| Test items at 0.5 or more | Test items at 0.8 or more |"
    )
    print("|---|---|---|---|---|---|")
    results = {}
    for n in ns:
        res = ngram_containment(train, test, n=n)
        s = res["summary"]
        any_overlap = sum(1 for r in res["per_test"] if r["max_containment"] > 0)
        print(
            f"| {n} | {s['mean_max_containment']:.4f} | {s['max_containment']:.3f} "
            f"| {any_overlap} | {s['n_containment_ge_0_5']} | {s['n_containment_ge_0_8']} |"
        )
        results[n] = res
    print()
    return results


def show_top_matches(train: list[str], test: list[str], res: dict, k: int) -> None:
    rows = [r for r in res["per_test"] if r["max_containment"] > 0]
    rows = sorted(rows, key=lambda r: r["max_containment"], reverse=True)[:k]
    print(f"## Test questions with any {res['summary']['n']}-gram overlap (up to {k})")
    print()
    for r in rows:
        print(
            f"- test {r['test_index']} vs train {r['best_train_index']}: "
            f"containment {r['max_containment']:.3f}, Jaccard {r['max_jaccard']:.3f}"
        )
        print(f"  - test:  {test[r['test_index']]}")
        print(f"  - train: {train[r['best_train_index']]}")
    print()


def run_near_duplicates(train: list[str], test: list[str], n: int, threshold: float) -> list:
    texts = train + test
    n_train = len(train)
    pairs = near_duplicates(texts, n=n, threshold=threshold)

    def kind(p: dict) -> str:
        a, b = p["i"] < n_train, p["j"] < n_train
        if a and b:
            return "within train"
        if not a and not b:
            return "within test"
        return "across split"

    counts = Counter(kind(p) for p in pairs)
    exact = Counter(kind(p) for p in pairs if p["jaccard"] >= 1.0)
    print(f"## Near-duplicate pairs (n={n}, Jaccard at or above {threshold})")
    print()
    print(f"Scanned all {len(texts)} questions, train and test together.")
    print()
    print("| Pair type | Pairs | Of which Jaccard = 1.0 |")
    print("|---|---|---|")
    for key in ("within train", "within test", "across split"):
        print(f"| {key} | {counts.get(key, 0)} | {exact.get(key, 0)} |")
    print()

    def label(idx: int) -> tuple[str, str]:
        if idx < n_train:
            return f"train {idx}", train[idx]
        return f"test {idx - n_train}", test[idx - n_train]

    if pairs:
        print("Highest-Jaccard pairs (up to 5):")
        print()
        for p in pairs[:5]:
            (name_a, text_a), (name_b, text_b) = label(p["i"]), label(p["j"])
            print(f"- {name_a} vs {name_b}: Jaccard {p['jaccard']:.3f}")
            print(f"  - {name_a}: {text_a}")
            print(f"  - {name_b}: {text_b}")
        print()
    return pairs


def run_probe(train: list[str], test: list[str], seed: int, n_resamples: int) -> dict:
    rng = random.Random(seed)
    train_sample = rng.sample(train, len(test))
    texts = train_sample + test
    groups = ["train"] * len(train_sample) + ["test"] * len(test)
    res = identity_probe(
        texts=texts,
        groups=groups,
        n_bootstrap=n_resamples,
        n_permutations=n_resamples,
        seed=seed,
        held_out=0.2,
    )
    print("## Identity probe, train vs test")
    print()
    print(
        f"Balanced sample of {len(train_sample)} train and {len(test)} test questions. "
        "Word 3-grams, 256 hashed features, 20% held out."
    )
    print()
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| Balanced accuracy, held-out | {res['balanced_accuracy']:.3f} |")
    print(f"| 95% CI (cluster bootstrap, BCa) | {res['ci_lower']:.3f} to {res['ci_upper']:.3f} |")
    print(f"| Chance (1/K) | {res['chance']:.3f} |")
    print(f"| Permutation null mean | {res['null_mean']:.3f} |")
    print(f"| Permutation p-value | {res['p_value']:.4f} |")
    print(f"| Probe train / test items | {res['n_train']} / {res['n_test']} |")
    print(f"| Verdict | {res['verdict']} |")
    print()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "defacto" / "gsm8k",
        help="where the GSM8K JSONL files live (default: ~/.cache/defacto/gsm8k)",
    )
    parser.add_argument("--no-download", action="store_true", help="never download")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--dup-threshold", type=float, default=0.8)
    args = parser.parse_args()

    paths = fetch(args.data_dir, download=not args.no_download)
    train = [normalize(q) for q in load_questions(paths["train.jsonl"])]
    test = [normalize(q) for q in load_questions(paths["test.jsonl"])]
    print(f"GSM8K @ {COMMIT[:7]}: {len(train)} train questions, {len(test)} test questions")
    print()

    containment = run_containment(train, test, ns=(8, 13))
    show_top_matches(train, test, containment[13], k=5)
    run_near_duplicates(train, test, n=8, threshold=args.dup_threshold)
    run_probe(train, test, seed=args.seed, n_resamples=args.resamples)


if __name__ == "__main__":
    main()
