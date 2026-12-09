# DeFacto

[![PyPI version](https://img.shields.io/pypi/v/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![Python versions](https://img.shields.io/pypi/pyversions/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

DeFacto tests whether an LLM evaluation result is valid. The library detects
benchmark leakage, measures how reliable an LLM judge or reward model is, flags reward
hacking, tracks distribution drift, and writes an audit report mapped to AI
governance frameworks.

![Where each failure DeFacto detects enters a model's life, from training data to deployment](docs/_static/lifecycle.png)

A benchmark can look good because its test set leaked into training. A judge
can agree with itself and not with people. A reward model can be exploited so
that it rewards answers that fail the task. None of these failures lowers the
score, so a standard evaluation does not show them. DeFacto measures each one.

## Install

```bash
pip install defacto-eval             # core, NumPy only
pip install "defacto-eval[viz]"      # add plots
pip install "defacto-eval[pandas]"   # add DataFrame export
pip install -e ".[all,dev]"           # from a clone, for development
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

| Question | Module | Output | Plots (`viz` extra) |
|---|---|---|---|
| Did the test data leak into training? | `defacto.leakage` | n-gram containment and token coverage on normalized text with shared templates ignored, exact matching for short items, MinHash near-duplicates, and a held-out ridge probe that tests whether text predicts its group (source, split or program), with a cluster-level permutation test and cluster-bootstrap CI (the interval undercovers, so decide from the p-value). The probe does not detect copied items. `contamination_test` flags test items closer to train than held-out train items are to the rest of train, optionally with sentence embeddings you supply. | `containment_histogram`, `identity_probe_bar` |
| Is the judge or reward model reliable? | `defacto.judge` | Cohen's and Fleiss' kappa (also with abstentions scored as errors), weighted kappa, calibration error and subgroup gaps, each tested against sampling variability, risk-coverage, high-confidence errors, abstention, label-mismatch warnings, precision, recall, F1 | `judge_dashboard`, `reliability_diagram`, `plot_confusion_matrix`, `risk_coverage_curve`, `bootstrap_histogram` |
| Is the reward model being exploited? | `defacto.hack` | reward vs verifiable success, reward gap, drift over time, high reward on failures, success falling at the top of the reward ranking (any reward scale), per-subgroup tests, reward-success divergence during training, including a collapse that never recovers | `reward_success_scatter`, `reward_drift_plot` |
| Did the score distribution shift? | `defacto.monitoring` | Population Stability Index on reference-quantile bins with a test against sampling variability, two-sample Kolmogorov-Smirnov with a minimum effect size | |
| What does this mean for compliance? | `defacto.report` | Markdown, JSON, or CSV audit mapped to NIST AI RMF, OSFI E-23, and the EU AI Act. `build_report(family_alpha=0.05)` adjusts the tested findings with Holm's procedure. | |

<p>
  <img src="docs/_static/contamination.png" alt="Token coverage of a disjoint, a boilerplate and a near-duplicate test item" width="60%">
  <img src="docs/_static/reliability.png" alt="Reliability diagram of a calibrated and an overconfident judge" width="38%">
</p>
<p>
  <img src="docs/_static/reward_shortcut.png" alt="Mean reward and verified success by reward decile" width="41%">
  <img src="docs/_static/collapse.png" alt="Success collapses at a change point while reward rises" width="57%">
</p>
<p>
  <img src="docs/_static/ece_test.png" alt="ECE of an overconfident judge against its null distribution" width="52%">
  <img src="docs/_static/drift.png" alt="Reference and live score distributions with PSI" width="46%">
</p>

The ECE, collapse and drift plots are DeFacto runs on simulated data. The other plots are schematics drawn from simulated data.

## Examples

A controlled experiment in `docs/case-study.md` injects a known amount of
contamination into a test set and shows the metrics track it. On two synthetic
sources with disjoint vocabularies, the held-out identity probe reaches 0.933
balanced accuracy against 0.500 chance.

`docs/gsm8k-overlap.md` runs the same tests on the real GSM8K train and test
questions, with no GPU and no model. At the default copy level of 0.6, the
match score flags 3 of 1,319 test questions, and all three reuse a train
problem with new names and numbers. No near-duplicate pair crosses the split.
The identity probe scores 0.522 against 0.500 chance (p = 0.14).

The n-gram tests find verbatim and near-verbatim overlap. For paraphrases,
`contamination_test` accepts sentence embeddings from any encoder you supply.
DeFacto does not ship an encoder.

## Validation

We ran each diagnostic on injected faults and on null cases with 200 to 400
random seeds for most scenarios (`validation/FINDINGS.md` gives the count for each), and measured its Type I error rate and its power.
The scenarios are regression tests in `tests/`. Results and open issues are in
[`validation/FINDINGS.md`](validation/FINDINGS.md).

![Injected faults for each module, one chart per fault](docs/_static/injected_faults.png)

![Study design: each seed draws a null case and an injected fault, the diagnostic flags each at p at most 0.05, and the share of seeds flagged gives the Type I error rate and the power](docs/_static/simulation_flow.png)

| Diagnostic, null case | 0.2.0 | This branch |
|---|---|---|
| PSI, no shift, n = 50 | 98% flagged | 5% |
| Judge subgroup gap, 8 groups of 25 | 99% rated medium or high | 1.7% |
| ECE of a calibrated judge, n = 30 | 98% rated medium or worse | 5% |
| KS on tied Likert scores, nominal 5% | 0.5 to 1.3% rejections | 2.2 to 5% |

## Project layout

```
src/defacto/
├── _stats.py          # bootstrap, permutation, correlation, ranks
├── _validate.py       # input validation
├── judge/             # agreement, calibration, metrics, risk-coverage
├── leakage/           # contamination, contamination test, near-duplicates, identity probe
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

- More governance frameworks, such as ISO/IEC 42001 and NIST AI 600-1.

## Contributing

Contributions are welcome, new diagnostics and governance mappings especially. See
`CONTRIBUTING.md`.

## License

Apache-2.0. See `LICENSE`.
