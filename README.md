# DeFacto

[![PyPI version](https://img.shields.io/pypi/v/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![Python versions](https://img.shields.io/pypi/pyversions/defacto-eval.svg)](https://pypi.org/project/defacto-eval/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

DeFacto tests whether an LLM evaluation result holds at the sample size you have.
It replaces fixed thresholds, such as ECE ≥ 0.05 or PSI ≥ 0.1, with statistical
tests whose null distribution is simulated at the observed sample size. Each test
returns a p-value, a decision at α = 0.05, and the minimum detectable effect (MDE)
for that sample size.

![Where each failure DeFacto detects enters a model's life, from training data to deployment](docs/_static/lifecycle.png)

A benchmark can look good because its test items leaked into training. A judge
can agree with itself and not with people. A reward model can reward answers
that fail the task. None of these failures lowers the score, so a standard
evaluation does not show them. DeFacto tests for each one.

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

## What DeFacto tests

| Question | Module | Tests and outputs |
|---|---|---|
| Did test items leak into training? | `defacto.leakage` | A match score per test item, the larger of 13-gram coverage and aligned coverage, with shared templates ignored. `contamination_test` flags test items closer to train than held-out train items are to the rest of train, optionally with sentence embeddings you supply. Also MinHash near-duplicates and a held-out identity probe with a cluster permutation test. |
| Is the judge or reward model reliable? | `defacto.judge` | Kappa with intervals that resample the sampling unit (Dirichlet posterior for independent items, cluster bootstrap for clustered items), a calibration test (ECE with Spiegelhalter's Z), and a max-gap test for subgroup gaps. Also risk-coverage, abstention, precision, recall and F1. |
| Is the reward model being exploited? | `defacto.hack` | Reward against verified success, success falling at the top of the reward ranking, per-subgroup tests, and a change-point test for reward-success divergence during training. |
| Did the score distribution drift? | `defacto.monitoring` | A PSI test and a permutation KS test, each with a minimum effect size. |
| What does a full audit conclude? | `defacto.report` | A Markdown, JSON or CSV report mapped to NIST AI RMF, OSFI E-23 and the EU AI Act. `build_report(family_alpha=0.05)` applies Holm correction to control the family-wise error rate. |

<p>
  <img src="docs/_static/reliability.png" alt="Reliability diagram of a calibrated and an overconfident judge" width="33.5%">
  <img src="docs/_static/ece_test.png" alt="ECE of an overconfident judge against its null distribution at n = 30" width="33.7%">
  <img src="docs/_static/drift.png" alt="Reference and live score distributions with the PSI test" width="29.8%">
</p>
<p>
  <img src="docs/_static/contamination.png" alt="Token coverage of a disjoint, a template and a near-duplicate test item" width="51.2%">
  <img src="docs/_static/collapse.png" alt="Verified success drops at a change point while reward rises" width="46.8%">
</p>

The calibration test, drift and change-point plots are DeFacto runs on simulated
data. The reliability and contamination plots are schematics.

## Results

Under the null hypothesis, the threshold rules ECE ≥ 0.05, PSI ≥ 0.1 and an
accuracy gap ≥ 0.05 flag 86% to 100% of runs at n ≤ 100. DeFacto's calibration,
KS and max-gap tests reject in 2.9% to 5.9% of runs at every n from 30 to 1,000.
At n = 1,000, ECE ≥ 0.10 detects a 0.05 overconfidence gap in 0% of runs, and the
DeFacto calibration test detects it in 98.7%.

The studies cover simulated data, null and effect controls on real NLI verifier
predictions, kappa coverage on MT-Bench, and contamination on GSM8K and MATH.
Their scripts are in `validation/experiments/` and their outputs in
`validation/results/study/`. Open issues are in
[`validation/FINDINGS.md`](validation/FINDINGS.md).

| Setting, under the null hypothesis | 0.2.0 | Current |
|---|---|---|
| PSI, no shift, n = 50 | 98% flagged | 5% |
| Subgroup gap, 8 groups of 25 | 99% rated medium or high | 1.7% |
| ECE of a calibrated judge, n = 30 | 98% rated medium or worse | 5% |
| KS on tied 5-point scores, nominal 5% | 0.5% to 1.3% rejected | 2.2% to 5% |

## Examples

`docs/case-study.md` inserts a known amount of contamination into a test set and
shows that the match score tracks it. On two synthetic sources with disjoint
vocabularies, the held-out identity probe reaches 0.933 balanced accuracy against
0.500 chance.

`docs/gsm8k-overlap.md` runs the same tests on the GSM8K train and test
questions, with no GPU and no model. At the default match threshold of 0.6, the
match score flags 3 of 1,319 test questions, and all three reuse a training
problem with new names and numbers. No near-duplicate pair crosses the split.
The identity probe scores 0.522 against 0.500 chance (p = 0.14).

The n-gram tests find verbatim and near-verbatim overlap. For paraphrases,
`contamination_test` accepts sentence embeddings from any encoder you supply.
DeFacto does not ship an encoder.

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

- `docs/case-study.md`, the contamination-recovery experiment
- `docs/gsm8k-overlap.md`, train and test overlap on GSM8K
- `docs/comparison.md`, how DeFacto compares to Evidently, Deepchecks, Cleanlab, and lm-eval-harness
- `docs/evaluation-validity.md`, the research idea behind the tests

## Roadmap

- More governance frameworks, such as ISO/IEC 42001 and NIST AI 600-1.

## Contributing

Contributions are welcome, new diagnostics and governance mappings especially. See
`CONTRIBUTING.md`.

## License

Apache-2.0. See `LICENSE`.
