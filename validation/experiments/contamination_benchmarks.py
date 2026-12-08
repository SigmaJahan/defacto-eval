"""Contamination detection on GSM8K and MATH, with a sentence-embedding baseline.

    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/contamination_benchmarks.py [--draws 500]

Data: GSM8K questions in ~/.cache/defacto/gsm8k (see gsm8k_contamination.py)
and MATH problems (Hendrycks et al. 2021, MIT license, 7,500 train and 5,000
test, from EleutherAI/hendrycks_math) in ~/.cache/defacto/math. Edited
copies of 600 train items are planted as in gsm8k_contamination.py, with the
same edits.

Methods:
    ngram13_any   GPT-3 style 13-gram rule, an item is dirty with any shared 13-gram.
    defacto_noalign  DeFacto n-gram coverage only.
    defacto       DeFacto defaults: match score at or above COPY_LEVEL (0.6).
    embed         cosine similarity of all-MiniLM-L6-v2 sentence embeddings
                  (mean pooling) to the nearest train item, the retrieval step
                  of embedding decontamination (Yang et al. 2023). Reported at
                  0.9 and 0.95, and at the level whose clean flag rate equals
                  DeFacto's on the same benchmark ("embed_matched").

Item level: share of clean test items called dirty and share of planted
copies found, per edit. Set level: test sets of 100 items, clean or with 1%
planted copies, 500 draws. A set is flagged when DeFacto rates it medium or
high, and for the other methods when at least 1% of items are dirty.
Clean MATH items at DeFacto's level are listed for reading by hand.
Writes validation/results/study/contamination_benchmarks.json.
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
from gsm8k_contamination import EDITS, POOL, edit, score, verdict  # noqa: E402
from gsm8k_contamination import load as load_gsm8k  # noqa: E402

MATH_DIR = Path.home() / ".cache" / "defacto" / "math"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
N = 100
BASE_SEED = 20261208


def load_math(split: str) -> list[str]:
    with (MATH_DIR / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(x)["problem"] for x in fh if x.strip()]


def embed(texts: list[str]) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            b = tok(
                texts[i : i + 256],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)


def max_cosine(train_e: np.ndarray, item_e: np.ndarray) -> np.ndarray:
    best = np.full(item_e.shape[0], -1.0)
    for i in range(0, train_e.shape[0], 2000):
        best = np.maximum(best, (item_e @ train_e[i : i + 2000].T).max(axis=1))
    return best


def run(bench: str, draws: int) -> dict:
    if bench == "gsm8k":
        train, test = load_gsm8k("train"), load_gsm8k("test")
    else:
        train, test = load_math("train"), load_math("test")
    rng = np.random.default_rng(zlib.crc32(bench.encode()) + BASE_SEED)
    src = rng.choice(len(train), size=POOL, replace=False)
    planted = {
        e: [edit(e, train[j], np.random.default_rng(zlib.crc32(f"{e}{j}".encode()))) for j in src]
        for e in EDITS
    }
    items = list(test) + [t for e in EDITS for t in planted[e]]
    tags = np.array(["clean"] * len(test) + [e for e in EDITS for _ in range(POOL)])
    clean_idx = np.flatnonzero(tags == "clean")

    scores = {m: score(train, items, m) for m in ("ngram13_any", "defacto_noalign", "defacto")}
    cos = max_cosine(embed(train), embed(items))
    clean_rate = float(scores["defacto"]["dirty"][clean_idx].mean())
    # The cosine level that flags the same share of clean items as DeFacto.
    matched = (
        float(np.quantile(cos[clean_idx], 1 - clean_rate))
        if clean_rate > 0
        else float(cos[clean_idx].max())
    )
    for name, level in (("embed_0.9", 0.9), ("embed_0.95", 0.95), ("embed_matched", matched)):
        scores[name] = {"dirty": cos >= level, "cos": cos, "level": level}

    out: dict = {
        "n_train": len(train),
        "n_test": len(test),
        "embed_matched_level": matched,
        "items": {},
        "sets": {},
    }
    for m, s in scores.items():
        out["items"][m] = {
            "clean_called_dirty": float(s["dirty"][clean_idx].mean()),
            **{f"recall_{e}": float(s["dirty"][tags == e].mean()) for e in EDITS},
        }
        print(bench, m, {k: round(100 * v, 1) for k, v in out["items"][m].items()}, flush=True)
        for e in ("none", *EDITS):
            k = 0 if e == "none" else int(round(0.01 * N))
            pidx = np.flatnonzero(tags == e) if k else np.array([], dtype=int)
            drng = np.random.default_rng([BASE_SEED, zlib.crc32(f"{bench}{e}".encode())])
            flags = []
            for _ in range(draws):
                c = drng.choice(clean_idx, size=N - k, replace=False)
                p = drng.choice(pidx, size=k, replace=False) if k else pidx
                idx = np.concatenate([c, p])
                if m in ("defacto", "defacto_noalign"):
                    f, _ = verdict(m, s, idx)
                else:
                    f = float(s["dirty"][idx].mean()) >= 0.01
                flags.append(f)
            out["sets"][f"{m}/{e}"] = rate_cell(flags)
    ms = scores["defacto"]["match"]
    hits = [int(i) for i in clean_idx if ms[i] >= scores["defacto"]["level"]]
    out["clean_at_level"] = [
        {"test_index": i, "match": float(ms[i]), "cos": float(cos[i]), "text": test[i][:300]}
        for i in hits
    ]
    out["clean_cos_ge_0_95"] = int(np.sum(cos[clean_idx] >= 0.95))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=500)
    args = ap.parse_args()
    t0 = time.time()
    out = {b: run(b, args.draws) for b in ("gsm8k", "math")}
    out["meta"] = meta(
        {"draws": args.draws, "pool": POOL, "n": N, "model": MODEL, "seconds": time.time() - t0}
    )
    print(write_json("contamination_benchmarks.json", out), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
