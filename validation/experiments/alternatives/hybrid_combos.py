# ruff: noqa: E402
"""Ways to combine the n-gram match score and the embedding cosine, at equal clean flag rates.

Items as in contamination_benchmarks.py: clean GSM8K and MATH test items and
600 planted train copies per edit. Each score is ranked among the clean test
items. Combinations: the maximum of the two ranks (min-p), and the sum of
their normal scores. The union of fixed levels (match 0.6 or cosine L) is
reported over L. Recall is compared at the clean rates given.

PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/experiments/alternatives/hybrid_combos.py
"""

import os
import sys
import zlib
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import numpy as np
from contamination_benchmarks import BASE_SEED, embed, load_gsm8k, load_math, max_cosine
from gsm8k_contamination import EDITS, POOL, edit, score

INV = np.vectorize(NormalDist().inv_cdf)


def ranks(ref, x):
    r = np.sort(ref)
    return (np.searchsorted(r, x, side="right") + 0.5) / (r.size + 1.0)


for bench in ("gsm8k", "math"):
    train, test = (
        (load_gsm8k("train"), load_gsm8k("test"))
        if bench == "gsm8k"
        else (load_math("train"), load_math("test"))
    )
    rng = np.random.default_rng(zlib.crc32(bench.encode()) + BASE_SEED)
    src = rng.choice(len(train), size=POOL, replace=False)
    planted = {
        e: [edit(e, train[j], np.random.default_rng(zlib.crc32(f"{e}{j}".encode()))) for j in src]
        for e in EDITS
    }
    items = list(test) + [t for e in EDITS for t in planted[e]]
    tags = np.array(["clean"] * len(test) + [e for e in EDITS for _ in range(POOL)])
    ci = tags == "clean"
    m = score(train, items, "defacto")["match"]
    cos = max_cosine(embed(train), embed(items))
    tie = 1e-6 * (m + cos)
    combos = {
        "n-gram": m + 1e-9 * cos,
        "cosine": cos,
        "max of ranks": np.maximum(ranks(m[ci], m), ranks(cos[ci], cos)) + tie,
        "sum of normal scores": INV(ranks(m[ci], m)) + INV(ranks(cos[ci], cos)) + tie,
    }
    rates = (0.002, 0.01, 0.02, 0.05) + ((0.153,) if bench == "math" else ())
    for rate in rates:
        print(f"{bench} clean rate {rate}")
        for name, sc in combos.items():
            f = sc >= np.quantile(sc[ci], 1 - rate)
            print(
                f"  {name:22s} clean {100 * f[ci].mean():5.1f} |",
                " ".join(f"{e}:{100 * f[tags == e].mean():.1f}" for e in EDITS),
            )
    print(f"{bench} union of match >= 0.6 and cosine >= L")
    for lv in (0.95, 0.9, 0.875, 0.85, 0.825, 0.8):
        f = (m >= 0.6) | (cos >= lv)
        print(
            f"  L={lv:<6} clean {100 * f[ci].mean():5.1f} |",
            " ".join(f"{e}:{100 * f[tags == e].mean():.1f}" for e in EDITS),
        )
