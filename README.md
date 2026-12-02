# DeFacto

[![CI](https://github.com/SigmaJahan/defacto-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/SigmaJahan/defacto-eval/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![Python versions](https://img.shields.io/pypi/pyversions/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

DeFacto tests whether an LLM evaluation result is valid. The library detects
benchmark leakage, measures how reliable an LLM judge or reward model is, flags reward
hacking, tracks distribution drift, and writes an audit report mapped to AI
governance frameworks.

![Six failures DeFacto detects, each drawn from a DeFacto run on simulated data](docs/_static/overview.png)

A benchmark can look good because its test set leaked into training. A judge
can agree with itself and not with people. A reward model can be exploited so
that it rewards answers that fail the task. None of these failures lowers the
score, so a standard evaluation does not show them. DeFacto measures each one.

## Install

```bash
pip install defacto-eval             # core, NumPy only
pip install "defacto-eval[viz]"      # add plots
pip install "defacto-eval[pandas]"   # add DataFrame export
pip install "defacto-eval[all,dev]"  # everything for development
```

Python 3.10 or newer. The package installs as `defacto-eval` and imports as
`defacto`.

## Quickstart

### Command line

```bash
defacto judge records.json -o report.md --plot dashboard.png
defacto contamination --train train.txt --test test.txt --n 13
defacto probe --texts items.txt --groups groups.txt
defacto hack rewards.json -o report.md
defacto drift --expected reference.json --actual live.json
defacto report findings.json --format json
```

Every command accepts `--format markdown`, `--format json`, or `--format csv`.

### Python

```python
from defacto import analyze_judge, detect_hacking, ngram_containment, psi

result = analyze_judge(gold, judge, confidence=confidence)
print(result["agreement"]["kappa"])
print(result["classification"]["macro_f1"])

contamination = ngram_containment(train_texts, test_texts)
hacking = detect_hacking(rewards, successes)
drift = psi(reference_scores, live_scores)
```

See `examples/quickstart.py` and `docs/quickstart.md`.

## What DeFacto measures

| Question | Module | Output |
|---|---|---|
| Did the test data leak into training? | `defacto.leakage` | n-gram containment and token coverage on normalized text with shared templates ignored, exact matching for short items, MinHash near-duplicates, and a held-out ridge probe that tests whether text predicts its group (source, split or program), with a cluster-level permutation test and cluster-bootstrap CI. The probe does not detect copied items. |
| Is the judge or reward model reliable? | `defacto.judge` | Cohen's and Fleiss' kappa (also with abstentions scored as errors), weighted kappa, calibration error and subgroup gaps, each tested against sampling variability, risk-coverage, high-confidence errors, abstention, label-mismatch warnings, precision, recall, F1 |
| Is the reward model being exploited? | `defacto.hack` | reward vs verifiable success, reward gap, drift over time, high reward on failures, success falling at the top of the reward ranking (any reward scale), per-subgroup tests, reward-success divergence during training, including a collapse that never recovers |
| Did the score distribution shift? | `defacto.monitoring` | Population Stability Index on reference-quantile bins with a test against sampling variability, two-sample Kolmogorov-Smirnov with a minimum effect size |
| What does this mean for compliance? | `defacto.report` | Markdown, JSON, or CSV audit mapped to NIST AI RMF, OSFI E-23, and the EU AI Act |

## Examples

A controlled experiment in `docs/case-study.md` injects a known amount of
contamination into a test set and shows the metrics track it. The held-out
identity probe reports 0.933 balanced accuracy against 0.500 chance on held-out
documents.

`docs/gsm8k-overlap.md` runs the same tests on the real GSM8K train and test
questions, with no GPU and no model. No test question reaches 0.8 13-gram
containment against the train split. No near-duplicate pair crosses the split.
The identity probe scores 0.522 against 0.500 chance (p = 0.14).

Leakage detection covers verbatim and near-verbatim overlap. A paraphrased test
item needs an embedding model to detect, and DeFacto does not include one.

## Validation

We ran each diagnostic on injected faults and on null cases with 200 to 400
random seeds per scenario, and measured its Type I error rate and its power.
The scenarios are regression tests in `tests/`. Results and open issues are in
[`validation/FINDINGS.md`](validation/FINDINGS.md).

![Study design: injected faults and null cases for each module, the 21 failures found, and Type I error rates before and after the fixes](docs/_static/study_design.png)

| Diagnostic, null case | 0.2.0 | Current |
|---|---|---|
| PSI, no shift, n = 50 | 98% flagged | 5% |
| Judge subgroup gap, 8 groups of 25 | 99% rated medium or high | 1.7% |
| ECE of a calibrated judge, n = 30 | 98% rated medium or worse | 5% |
| KS on tied Likert scores, nominal 5% | 0.5 to 1.3% rejections | 4.5 to 5% |

## Plots

Every diagnostic has a plot. The `viz` extra adds these:

![Judge dashboard](docs/_static/dashboard.png)

![Reward vs success](docs/_static/reward_scatter.png)

- `reliability_diagram`: binned confidence against observed accuracy
- `plot_confusion_matrix`: gold labels against predictions
- `risk_coverage_curve`: error rate against coverage
- `reward_success_scatter` and `reward_drift_plot`
- `containment_histogram`, `identity_probe_bar`, `bootstrap_histogram`
- `judge_dashboard`: one figure with three panels

Generate the examples with `python examples/plot_gallery.py`.

The overview figure at the top comes from `python docs/figures/overview.py`, and the study design figure from `python docs/figures/study_design.py`.

## Project layout

```
src/defacto/
├── _stats.py          # bootstrap, permutation, correlation, ranks
├── judge/             # agreement, calibration, metrics, risk-coverage
├── leakage/           # contamination, near-duplicates, identity probe
├── hack/              # reward-hacking and drift
├── monitoring/        # PSI and Kolmogorov-Smirnov
├── viz/               # matplotlib plots
├── report/            # findings, governance mapping, Markdown/JSON/CSV
└── cli.py             # command-line interface
```

## Citing

A `CITATION.cff` file is included. Cite DeFacto with it, or link to the
repository.

## Further reading

- `docs/case-study.md`: the contamination-recovery experiment
- `docs/gsm8k-overlap.md`: train/test overlap on GSM8K
- `docs/comparison.md`: how DeFacto compares to Evidently, Deepchecks, Cleanlab, and lm-eval-harness
- `docs/evaluation-validity.md`: the research idea behind the diagnostics

## Roadmap

- A verifier fine-tuning recipe (SFT then DPO on a small open model) that
  DeFacto audits in one loop.
- More governance frameworks: ISO/IEC 42001, Singapore FEAT, Canada's AIDA.

## Contributing

Contributions are welcome, new diagnostics and governance mappings especially. See
`CONTRIBUTING.md`.

## License

Apache-2.0. See `LICENSE`.
