"""GSM8K contamination: the 13-gram rule against DeFacto, with and without the boilerplate filter.

    PYTHONPATH=src python validation/experiments/gsm8k_contamination.py [--draws 500]

Data: GSM8K questions in ~/.cache/defacto/gsm8k (run examples/gsm8k_overlap.py
once to download and hash-verify them). Writes
validation/results/study/gsm8k_contamination.json.

Design. Test sets of n_test items mix real GSM8K test questions (clean) with
edited copies of train questions (planted contamination) at a true rate rho.
Two formats: raw questions, and every train and test question wrapped in the
same 32-word prompt template, as in instruction-tuning and eval prompt data.
Per-item scores are computed once per method and format, then each draw
resamples items, so draws differ only in which items enter the set.

Methods:
    ngram13_any      GPT-3 style. Lowercase, 13-gram, an item is dirty if it
                     shares any 13-gram with train. No boilerplate filter.
    defacto_nofilter DeFacto defaults with the boilerplate filter off.
    defacto_noalign  DeFacto with aligned coverage off (n-gram coverage only,
                     without aligned coverage).
    defacto          DeFacto defaults (filter and aligned coverage on).

An item counts as contaminated for DeFacto when its match score (the larger
of n-gram coverage and aligned coverage) is at least COPY_LEVEL (0.6).
defacto_level08 is the same rule at a copy level of 0.8, for comparison with the 0.6 default.

Per draw we record the estimated contamination rate (share of items called
contaminated) and the dataset verdict. For ngram13_any the verdict is
"contaminated" when the estimated rate is at least 1%. For DeFacto it is a
report severity of medium or high.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import meta, rate_cell, write_json  # noqa: E402

from defacto.leakage import ngram_containment  # noqa: E402
from defacto.leakage.text import COPY_LEVEL  # noqa: E402
from defacto.report import contamination_findings  # noqa: E402

GSM_DIR = Path.home() / ".cache" / "defacto" / "gsm8k"
PREFIX = (
    "The following is a grade school math word problem. Read the problem carefully, "
    "reason step by step, and give the final numeric answer on the last line."
)
SUFFIX = "Show your work. Final answer:"
NS = (100, 300, 1319)
RHOS = (0.0, 0.01, 0.05)
EDITS = (
    "verbatim",
    "strip_punct",
    "synonym_5pct",
    "synonym_10pct",
    "synonym_20pct",
    "synonym_30pct",
    "number_change",
    "sentence_reorder",
)
POOL = 600
# GSM8K test items (0-based) that reuse a train problem with new names and
# numbers, found by reading every clean item with a match score of 0.5 or
# more in either format. The none_excl_reused cells draw clean sets without them.
REUSED = (448, 579, 602, 632, 824)
BASE_SEED = 20261206


def load(split: str) -> list[str]:
    with (GSM_DIR / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(x)["question"] for x in fh if x.strip()]


def edit(name: str, text: str, rng) -> str:
    import re

    if name == "verbatim":
        return text
    if name == "strip_punct":
        return re.sub(r"[^\w\s]", "", text)
    if name == "number_change":
        return re.sub(r"\d+", lambda m: str(int(m.group()) + int(rng.integers(1, 9))), text)
    if name == "sentence_reorder":
        sents = re.split(r"(?<=[.?!])\s+", text.strip())
        if len(sents) < 2:
            return text
        order = rng.permutation(len(sents))
        while len(sents) > 1 and np.array_equal(order, np.arange(len(sents))):
            order = rng.permutation(len(sents))
        return " ".join(sents[i] for i in order)
    frac = int(name.removeprefix("synonym_").removesuffix("pct")) / 100
    words = text.split()
    k = max(1, round(frac * len(words)))
    for i in rng.choice(len(words), size=min(k, len(words)), replace=False):
        words[i] = words[i] + "_syn"
    return " ".join(words)


def score(train: list[str], items: list[str], method: str) -> dict:
    """Per-item contamination call for one method. Returns arrays."""
    if method == "ngram13_any":
        tr = [" ".join(t.lower().split()) for t in train]
        it = [" ".join(t.lower().split()) for t in items]
        r = ngram_containment(tr, it, n=13, normalize=False, max_train_freq=len(tr), align=False)
        mc = np.array([x["max_containment"] for x in r["per_test"]])
        return {"dirty": mc > 0, "max_containment": mc}
    kw: dict = {}
    if method == "defacto_nofilter":
        kw["max_train_freq"] = len(train)
    if method == "defacto_noalign":
        kw["align"] = False
    r = ngram_containment(train, items, n=13, **kw)
    cov = np.nan_to_num(np.array([x["coverage"] for x in r["per_test"]], dtype=float))
    ms = np.array([x["match_score"] for x in r["per_test"]])
    mc = np.array([x["max_containment"] for x in r["per_test"]])
    level = 0.8 if method == "defacto_level08" else COPY_LEVEL
    return {
        "dirty": ms >= level,
        "coverage": cov,
        "match": ms,
        "max_containment": mc,
        "level": level,
    }


def verdict(method: str, s: dict, idx: np.ndarray) -> tuple[bool, float]:
    dirty = s["dirty"][idx]
    est = float(dirty.mean())
    if method == "ngram13_any":
        return est >= 0.01, est
    cov, ms, mc = s["coverage"][idx], s["match"][idx], s["max_containment"][idx]
    summ = {
        "n_test": int(idx.size),
        "n": 13,
        "mean_max_containment": float(mc.mean()),
        "max_containment": float(mc.max()),
        "n_coverage_ge_0_5": int(np.sum(cov >= 0.5)),
        "n_coverage_ge_0_8": int(np.sum(cov >= 0.8)),
        "n_match_ge_0_8": int(np.sum(ms >= 0.8)),
        "copy_level": s["level"],
        "n_match_ge_copy_level": int(np.sum(ms >= s["level"])),
    }
    sev = contamination_findings({"summary": summ})[0]["severity"]
    return sev in ("medium", "high"), est


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=500)
    args = ap.parse_args()
    t0 = time.time()
    train, test = load("train"), load("test")
    rng = np.random.default_rng(BASE_SEED)
    src = rng.choice(len(train), size=POOL, replace=False)
    planted = {
        e: [edit(e, train[j], np.random.default_rng(zlib.crc32(f"{e}{j}".encode()))) for j in src]
        for e in EDITS
    }
    items = list(test) + [t for e in EDITS for t in planted[e]]
    tags = np.array(["clean"] * len(test) + [e for e in EDITS for _ in range(POOL)])

    out: dict = {"cells": {}, "per_item_summary": {}}
    for fmt in ("raw", "template"):
        tr = train if fmt == "raw" else [f"{PREFIX} {q} {SUFFIX}" for q in train]
        it = items if fmt == "raw" else [f"{PREFIX} {q} {SUFFIX}" for q in items]
        for method in (
            "ngram13_any",
            "defacto_nofilter",
            "defacto_noalign",
            "defacto_level08",
            "defacto",
        ):
            s = score(tr, it, method)
            clean_idx = np.flatnonzero(tags == "clean")
            out["per_item_summary"][f"{fmt}/{method}"] = {
                "clean_items_called_dirty": float(s["dirty"][clean_idx].mean()),
                **{f"recall_{e}": float(s["dirty"][tags == e].mean()) for e in EDITS},
            }
            print(fmt, method, out["per_item_summary"][f"{fmt}/{method}"], flush=True)
            for n in NS:
                for rho in RHOS:
                    for e in EDITS if rho > 0 else ("none", "none_excl_reused"):
                        k = int(round(rho * n))
                        pidx = np.flatnonzero(tags == e) if k else np.array([], dtype=int)
                        pool_idx = (
                            np.setdiff1d(clean_idx, REUSED)
                            if e == "none_excl_reused"
                            else clean_idx
                        )
                        if pool_idx.size < n - k:
                            continue  # the full test set has no draw without the reused item
                        drng = np.random.default_rng(
                            [BASE_SEED, n, int(rho * 1000), zlib.crc32(e.encode())]
                        )
                        flags, ests = [], []
                        for _ in range(args.draws):
                            c = drng.choice(pool_idx, size=n - k, replace=False)
                            p = drng.choice(pidx, size=k, replace=False) if k else pidx
                            f, est = verdict(method, s, np.concatenate([c, p]))
                            flags.append(f)
                            ests.append(est)
                        key = f"{fmt}/{method}/n{n}/rho{rho}/{e}"
                        out["cells"][key] = {
                            "flag": rate_cell(flags),
                            "est_rate_mean": float(np.mean(ests)),
                            "est_rate_sd": float(np.std(ests)),
                            "true_rate": k / n,
                        }
    out["meta"] = meta(
        {"draws": args.draws, "pool": POOL, "base_seed": BASE_SEED, "seconds": time.time() - t0}
    )
    out["design"] = {"ns": NS, "rhos": RHOS, "edits": EDITS, "prefix": PREFIX, "suffix": SUFFIX}
    print(write_json("gsm8k_contamination.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
