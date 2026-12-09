"""Audit of the claim verifier on SciFact (scientific claims), old and fixed DeFacto.

    PYTHONPATH=src python validation/experiments/scifact_audit.py --tag fixed
    python validation/experiments/scifact_audit.py --tag v020

Reads runs/preds/seed*/<model>__scifact.jsonl in the verifier study's saved
predictions (directory set by DEFACTO_VERIFIER_DIR), with 339 claim-abstract
pairs from SciFact (Wadden et al. 2020), built in the verifier study. For each
model and seed: the judge audit with every finding's severity, the raw ECE
next to the threshold rules, and confidence drift from MNLI matched to
SciFact. Writes validation/results/study/scifact_audit_<tag>.json.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import meta, write_json  # noqa: E402
from verifier_audit import MODELS, audit, conf_of, drift, load  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out: dict = {"meta": meta({"tag": args.tag}), "cells": {}}
    for seed in (0, 1, 2):
        for model in MODELS:
            rows = load(seed, model, "scifact")
            res = {"judge": audit(rows)}
            nums = next(f for f in res["judge"] if f["type"] == "_numbers")
            ece = nums["ece"]
            res["ece_threshold_0.05"] = ece is not None and ece >= 0.05
            res["ece_threshold_0.10"] = ece is not None and ece >= 0.10
            res["accuracy"] = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
            res["drift_from_mnli_matched"] = drift(
                conf_of(load(seed, model, "mnli_matched")), conf_of(rows)
            )
            out["cells"][f"seed{seed}/{model}"] = res
    print(write_json(f"scifact_audit_{args.tag}.json", out))


if __name__ == "__main__":
    main()
