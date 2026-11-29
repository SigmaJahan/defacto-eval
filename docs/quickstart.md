# Quickstart

## Input formats

### Judge / reward records

A JSON array of objects, or a dict of parallel columns:

```json
[
  {"gold": "yes", "judge": "yes", "confidence": 0.9, "group": "g1", "cluster": 0},
  {"gold": "no",  "judge": null, "confidence": 0.5, "group": "g2", "cluster": 1}
]
```

| Field | Meaning | Required |
|---|---|---|
| `gold` | ground-truth label | yes |
| `judge` | predicted label; `null` = abstention | yes |
| `confidence` | judge confidence in `[0, 1]` | no (enables calibration & risk-coverage) |
| `group` | subgroup id for bias breakdown | no |
| `cluster` | cluster id for cluster-bootstrap CI | no |

### Text files

A JSON array of strings, or a plain text file with one item per line.

### Reward records

```json
[
  {"reward": 0.95, "success": 0, "step": 1},
  {"reward": 0.20, "success": 1, "step": 2}
]
```

`reward` is the model's reward signal; `success` is the **verifiable** task
outcome (0/1, or a score in `[0, 1]`); `step` is optional and enables drift
analysis.

## CLI

```bash
veriscope judge judge_records.json -o report.md
veriscope contamination --train train.txt --test test.txt --n 13
veriscope probe --texts items.txt --groups groups.txt
veriscope hack reward_records.json -o report.md
veriscope report findings.json --format markdown
```

Every command accepts `--format json` for machine-readable output.

## Choosing the n-gram size

`contamination` defaults to `--n 13` (a common convention for code and long
documents). For short sentences or prompts, use a smaller `--n` (for example
`--n 3`). The report reports **containment** — the share of a test item's
n-grams already present in some train document — so a value near 1.0 means a
near-verbatim overlap.

## The identity probe

The probe trains a linear classifier (nearest class centroid on hashed n-gram
features) to predict which group each item came from. Balanced accuracy far
above `1 / K` chance, with a small permutation p-value, means the text carries
group-identity signal — a leakage red flag. Use enough items per group (at
least a few dozen) for the permutation test to have power.

## Reading a report

Each finding has a severity (`INFO`/`LOW`/`MEDIUM`/`HIGH`), a one-line summary,
headline metrics, and governance references. The most important numbers for a
model-validation conversation are:

- **kappa** and its CI — is agreement better than chance?
- **ECE** — is the judge's confidence miscalibrated?
- **confident error rate** — the residual risk that passes the checks.
- **identity-probe balanced accuracy vs chance** — did the eval leak?
