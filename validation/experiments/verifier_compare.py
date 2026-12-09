"""Old (0.2.0) against fixed DeFacto verdicts on the verifier.

    python validation/experiments/verifier_compare.py

Reads verifier_audit_v020.json and verifier_audit_fixed.json, writes
verifier_compare.json and prints the tables. A finding "fires" when its severity is medium or high.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, git_rev, rate_cell, write_json  # noqa: E402

FIRE = {"medium", "high"}


def sev_map(findings: list[dict]) -> dict:
    out = {}
    for f in findings:
        if f["type"].startswith("_"):
            continue
        key = (
            f["type"]
            if f["type"] != "distribution_drift"
            else "drift_" + f["title"].split()[0].lower()
        )
        out[key] = f["severity"]
    return out


def main() -> None:
    with open(os.path.join(RESULTS, "verifier_audit_v020.json")) as fh:
        old = json.load(fh)
    with open(os.path.join(RESULTS, "verifier_audit_fixed.json")) as fh:
        new = json.load(fh)
    out: dict = {
        "meta": {
            "scripts_git": git_rev(),
            "inputs": {"v020": old.get("meta"), "fixed": new.get("meta")},
        },
        "full_changes": [],
        "full_change_counts": {},
        "sub_judge": {},
        "sub_drift": {},
    }

    # Part A. Full sets.
    counts: Counter = Counter()
    total: Counter = Counter()
    for key in new["full"]:
        for part in ("judge", "drift_from_mnli_matched"):
            if part not in new["full"][key]:
                continue
            a, b = sev_map(old["full"][key][part]), sev_map(new["full"][key][part])
            for t in sorted(set(a) | set(b)):
                total[t] += 1
                if a.get(t) != b.get(t):
                    counts[t] += 1
                    out["full_changes"].append(
                        {"cell": key, "finding": t, "v020": a.get(t), "fixed": b.get(t)}
                    )
    out["full_change_counts"] = {t: {"changed": counts[t], "of": total[t]} for t in total}
    print("Part A, full sets: findings whose severity changed")
    for t, c in out["full_change_counts"].items():
        print(f"  {t:28s} {c['changed']:3d} of {c['of']}")
    trans = Counter((c["finding"], c["v020"], c["fixed"]) for c in out["full_changes"])
    for (t, a, b), k in trans.most_common():
        print(f"    {t:26s} {a} -> {b}: {k}")

    # Part B. Subsamples against the fixed full-set verdict (seed 0).
    print(
        "\nPart B, subsamples: share of draws where a finding fires (v020 / fixed), full-set verdict"
    )
    for cell, reps_new in new["sub_judge"].items():
        model, s, n = cell.split("/")
        ref = sev_map(new["full"][f"seed0/{model}/{s}"]["judge"])
        reps_old = old["sub_judge"][cell]
        row = {}
        for t in ("judge_calibration", "judge_bias", "judge_agreement", "judge_confident_errors"):
            if t not in ref:
                continue
            fo = [sev_map(r).get(t) in FIRE for r in reps_old]
            fn = [sev_map(r).get(t) in FIRE for r in reps_new]
            truth = ref[t] in FIRE
            row[t] = {
                "full_set_fires": truth,
                "v020": rate_cell(fo),
                "fixed": rate_cell(fn),
                "v020_agrees_with_full": rate_cell([f == truth for f in fo]),
                "fixed_agrees_with_full": rate_cell([f == truth for f in fn]),
            }
        out["sub_judge"][cell] = row
    by: dict = defaultdict(list)
    for cell, row in out["sub_judge"].items():
        model, s, n = cell.split("/")
        for t, v in row.items():
            by[(t, s, n)].append(v)
    for (t, s, n), vs in sorted(by.items()):
        desc = " ".join(
            f"[{'F' if v['full_set_fires'] else '-'} {v['v020']['rate']:.2f}/{v['fixed']['rate']:.2f}]"
            for v in vs
        )
        print(f"  {t:24s} {s:13s} {n:6s} {desc}")

    print("\nPart B, drift: share of draws where the finding fires (v020 / fixed)")
    for cell in new["sub_drift"]:
        row = {}
        for t in ("drift_population", "drift_two-sample"):
            fo = [sev_map(r).get(t) in FIRE for r in old["sub_drift"][cell]]
            fn = [sev_map(r).get(t) in FIRE for r in new["sub_drift"][cell]]
            row[t] = {"v020": rate_cell(fo), "fixed": rate_cell(fn)}
        out["sub_drift"][cell] = row
        print(
            f"  {cell:28s} "
            + "  ".join(
                f"{t}: {v['v020']['rate']:.2f}/{v['fixed']['rate']:.2f}" for t, v in row.items()
            )
        )
    print(write_json("verifier_compare.json", out))


if __name__ == "__main__":
    main()
