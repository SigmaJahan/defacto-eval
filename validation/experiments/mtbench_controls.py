"""Real LLM-as-judge controls: GPT-4 pairwise verdicts against human verdicts on MT-Bench.

    PYTHONPATH=src python validation/experiments/mtbench_controls.py [--reps 1000]

Data: lmsys/mt_bench_human_judgments (CC BY 4.0), in the verifier study's
saved data (directory set by DEFACTO_VERIFIER_DIR), under data/mtbench.
Each of the 3,355 human judgments of a pair of
answers to one of 80 questions is joined to GPT-4's verdict on the same pair
and turn. Labels are first model wins, second model wins, or tie, with the
models in alphabetical order. GPT-4's "tie (inconsistent)" (its verdict
changes when the answers swap places) counts as a tie. A question holds 42
judgments on average, so items of one question are correlated.

The full data is the population. Each draw takes K questions with replacement
and all their judgments (a cluster sample), or n judgments with replacement
(an item sample).

kappa
    Coverage of the population kappa by the 95% interval of `agreement` with
    and without `clusters` (question).
subgroup
    The eight MT-Bench categories (ten questions each). Accuracy is GPT-4
    agreeing with the human. Null control: category labels shuffled across
    questions, so the null holds and items stay clustered. The item-level
    permutation test ignores the clusters. The cluster-level test, the
    library's scheme when `clusters` is given, permutes labels across questions. Real control: the true categories.

Writes validation/results/study/mtbench_controls.json.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_PROC, VERIFIER, meta, rate_cell, write_json  # noqa: E402

from defacto.judge import _subgroup_bias, agreement  # noqa: E402

DATA = os.path.join(VERIFIER, "data", "mtbench")
CATEGORIES = (
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
)
KS = (5, 10, 20, 40)
NS = (30, 100, 300, 1000)
_D: dict = {}


def load() -> dict:
    if _D:
        return _D
    files = sorted(os.listdir(DATA))
    h = pd.read_parquet(os.path.join(DATA, next(f for f in files if f.startswith("human"))))
    g = pd.read_parquet(os.path.join(DATA, next(f for f in files if f.startswith("gpt4_pair"))))
    for df in (h, g):
        w = df.winner.str.replace(" (inconsistent)", "", regex=False)
        df["win"] = np.where(
            w == "model_a", df.model_a, np.where(w == "model_b", df.model_b, "tie")
        )
        df["pair"] = [tuple(sorted(x)) for x in zip(df.model_a, df.model_b, strict=True)]
    m = h.merge(
        g[["question_id", "pair", "turn", "win"]],
        on=["question_id", "pair", "turn"],
        suffixes=("_h", "_g"),
    )
    first = np.array([p[0] for p in m.pair])

    def lab(c):
        return np.where(m[c] == "tie", 2, np.where(m[c] == first, 0, 1))

    _D["human"] = lab("win_h")
    _D["gpt4"] = lab("win_g")
    _D["q"] = m.question_id.to_numpy()
    _D["cat"] = (_D["q"] - 81) // 10
    _D["qs"] = np.unique(_D["q"])
    _D["rows_of"] = {q: np.nonzero(_D["q"] == q)[0] for q in _D["qs"]}
    return _D


def pop_kappa() -> float:
    d = load()
    return float(agreement(d["human"].tolist(), d["gpt4"].tolist(), ci=False)["kappa"])


def _cluster_draw(rng, K):
    d = load()
    qs = rng.choice(d["qs"], K, replace=True)
    idx = np.concatenate([d["rows_of"][q] for q in qs])
    # A question drawn twice is two clusters.
    cl = np.concatenate([[i] * d["rows_of"][q].size for i, q in enumerate(qs)])
    return idx, cl


def kappa_cell(args):
    design, size, reps = args
    d = load()
    truth = pop_kappa()
    out: dict = {"iid": [], "cluster": [], "width_iid": [], "width_cluster": []}
    for r in range(reps):
        rng = np.random.default_rng(zlib.crc32(f"kappa-{design}-{size}-{r}".encode()))
        if design == "questions":
            idx, cl = _cluster_draw(rng, size)
        else:
            idx = rng.integers(0, d["q"].size, size)
            cl = None
        h = d["human"][idx].tolist()
        g = d["gpt4"][idx].tolist()
        s = int(rng.integers(2**31))
        a = agreement(h, g, n_bootstrap=1000, seed=s)
        out["iid"].append(a["ci_lower"] <= truth <= a["ci_upper"])
        out["width_iid"].append(a["ci_upper"] - a["ci_lower"])
        if cl is not None:
            c = agreement(h, g, clusters=cl.tolist(), n_bootstrap=1000, seed=s)
            out["cluster"].append(c["ci_lower"] <= truth <= c["ci_upper"])
            out["width_cluster"].append(c["ci_upper"] - c["ci_lower"])
    res = {k: rate_cell(v) for k, v in out.items() if v and not k.startswith("width")}
    res.update({k: float(np.mean(v)) for k, v in out.items() if v and k.startswith("width")})
    return "kappa", design, size, res


def subgroup_cell(args):
    scenario, K, reps = args
    d = load()
    out: dict = {"item_perm": [], "cluster_perm": []}
    for r in range(reps):
        rng = np.random.default_rng(zlib.crc32(f"sub-{scenario}-{K}-{r}".encode()))
        idx, cl = _cluster_draw(rng, K)
        cat = d["cat"][idx].copy()
        if scenario == "shuffled":
            # One category per drawn cluster, assigned at random: the null holds.
            cat = rng.integers(0, 8, K)[cl]
        correct = (d["human"][idx] == d["gpt4"][idx]).astype(float)
        if np.unique(cat).size < 2:
            out["item_perm"].append(False)
            out["cluster_perm"].append(False)
            continue
        s = int(rng.integers(2**31))
        judge = correct.astype(int).tolist()
        res = _subgroup_bias([1] * idx.size, judge, cat.tolist(), seed=s)
        out["item_perm"].append(res["p_value"] <= 0.05)
        res = _subgroup_bias([1] * idx.size, judge, cat.tolist(), seed=s, clusters=cl.tolist())
        out["cluster_perm"].append(res["p_value"] <= 0.05)
    return "subgroup", scenario, K, {k: rate_cell(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    d = load()
    correct = d["human"] == d["gpt4"]
    full = {
        "n_items": int(d["q"].size),
        "n_questions": int(d["qs"].size),
        "kappa": pop_kappa(),
        "agreement_by_category": {
            CATEGORIES[c]: float(correct[d["cat"] == c].mean()) for c in range(8)
        },
    }
    print(full, flush=True)
    jobs = [("questions", K, args.reps) for K in KS] + [("items", n, args.reps) for n in NS]
    sjobs = [(s, K, args.reps) for s in ("shuffled", "categories") for K in (8, 16, 40, 80)]
    out: dict = {"full": full, "kappa": {}, "subgroup": {}}
    with Pool(N_PROC) as pool:
        for kind, a, b, res in pool.imap(kappa_cell, jobs):
            out["kappa"].setdefault(a, {})[str(b)] = res
            print(
                kind,
                a,
                b,
                {k: (v["rate"] if isinstance(v, dict) else round(v, 3)) for k, v in res.items()},
                flush=True,
            )
        for kind, a, b, res in pool.imap(subgroup_cell, sjobs):
            out["subgroup"].setdefault(a, {})[str(b)] = res
            print(kind, a, b, {k: v["rate"] for k, v in res.items()}, flush=True)
    out["meta"] = meta({"reps": args.reps, "seconds": time.time() - t0})
    print(write_json("mtbench_controls.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
