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
| `judge` | predicted label, or `null` for an abstention | yes |
| `confidence` | judge confidence in `[0, 1]` | no, enables calibration and risk-coverage |
| `group` | subgroup id for the bias breakdown | no |
| `cluster` | cluster id for the cluster-bootstrap CI | no |

### Text files

A JSON array of strings, or a plain text file with one item per line.

### Reward records

```json
[
  {"reward": 0.95, "success": 0, "step": 1},
  {"reward": 0.20, "success": 1, "step": 2}
]
```

`reward` is the model's reward signal. `success` is the verifiable task outcome,
0 or 1, or a score in `[0, 1]`. `step` is optional and enables the
over-training tests (reward drift, reward-success divergence and the
change-point test). `group` is optional and enables per-subgroup tests.

### Score files for drift

A JSON array of numbers, or one number per line.

## Command line

```bash
defacto judge judge_records.json -o report.md --plot dashboard.png
defacto contamination --train train.txt --test test.txt --n 13
defacto probe --texts items.txt --groups groups.txt
defacto hack reward_records.json -o report.md
defacto drift --expected reference.json --actual live.json
defacto report findings.json --format markdown
```

Every command accepts `--format markdown`, `--format json`, or `--format csv`.
The `--plot` flag on `judge`, `hack`, and `contamination` writes a figure.

## Choosing the n-gram size

`contamination` defaults to `--n 13`, the length used in the GPT-3
contamination analysis. For short sentences or prompts, use a smaller `--n`,
such as `--n 3`. The report counts test items whose match score (the larger of
n-gram token coverage and aligned coverage) reaches 0.6. A value near 1.0 means
a near-verbatim overlap.

## The identity probe

The probe splits the items by cluster into a probe-train and a probe-test set.
A ridge classifier on hashed n-gram features learns, on probe-train, which group
each item came from, and is scored on probe-test. Balanced accuracy far
above `1 / K` chance, with a small permutation p-value, means the text predicts
its group. The groups then differ in a way a model can learn, and a
score computed across them can reward that difference instead of the task. Use
a few dozen items per group so the permutation test has power.

The probe does not detect test items copied into training. On injected verbatim
contamination of 20% to 100%, it stayed at chance. Use `contamination` for
copied items.

## Distribution drift

`drift` reports two measures. Population Stability Index (PSI) summarizes how a
score distribution moved between the reference and monitoring windows. Values
below 0.10 are stable, 0.10 to 0.25 warrant review, and 0.25 or above are a
significant shift. When sampling variability alone could give a PSI that
large, the verdict reads `not_significant` and the finding is rated info. The two-sample Kolmogorov-Smirnov statistic tests whether the
two samples could come from the same distribution.

## Reading a report

Each finding has a severity (`INFO`, `LOW`, `MEDIUM`, `HIGH`), a one-line
summary, headline metrics, and governance references. The numbers that matter
most for a model-validation conversation:

- kappa and its CI, to judge whether agreement beats chance
- expected calibration error, to measure overconfidence
- high-confidence error rate, the share of confident answers that are wrong
- identity-probe balanced accuracy against chance, to test whether text predicts its group
