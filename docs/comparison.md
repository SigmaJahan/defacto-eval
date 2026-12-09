# How DeFacto compares

DeFacto overlaps with a few established tools. This page states where the
overlap is and where DeFacto differs. The descriptions of other tools are at the capability level and may
change as those projects evolve.

| Capability | DeFacto | Evidently | Deepchecks | Cleanlab | lm-eval-harness |
|---|---|---|---|---|---|
| Benchmark leakage and contamination | Yes | No | Partial | No | Partial |
| Group-identity leak probe | Yes | No | No | No | No |
| Judge agreement, kappa, calibration | Yes | No | Partial | No | No |
| Reward-hacking detection | Yes | No | No | No | No |
| Distribution drift, PSI, KS | Yes | Yes | Partial | No | No |
| Governance-mapped audit report | Yes | No | No | No | No |
| Runs on NumPy alone | Yes | No | No | No | No |

## What each tool is for

- **Evidently** is ML monitoring. Evidently tracks data drift, data quality,
  and model performance over time, with dashboards and reports. Evidently does
  not audit an LLM judge against ground truth or detect benchmark leakage.
- **Deepchecks** validates data and models, with some LLM property tests.
  Deepchecks focuses on data quality and distribution tests.
- **Cleanlab** finds and fixes label errors in datasets using confident
  learning. Cleanlab does not test whether a judge, reward model, or benchmark
  is trustworthy.
- **lm-eval-harness** runs benchmarks like MMLU and reports scores.
  lm-eval-harness does not test whether the evaluation itself leaked.

## Where DeFacto is distinct

DeFacto is the only tool in this table that treats the evaluation itself as the
object of study. DeFacto asks whether a benchmark leaked, whether a judge agrees with
people, whether a reward model can be exploited, and whether the score distribution
shifted. Then it writes the answer as an audit mapped to AI governance
frameworks.

The overlap with Evidently on drift is real. If drift monitoring is all you
need, Evidently has more dashboards and integrations. If you need one small,
auditable tool that covers leakage, judge reliability, reward hacking, and drift
with a governance-mapped report, DeFacto covers all four in one package.

## Gaps

DeFacto does not have Evidently's dashboards or integrations, does not run
benchmarks like lm-eval-harness, and does not fix labels like Cleanlab.
DeFacto's n-gram tests cover verbatim and near-verbatim overlap. For
paraphrases, `contamination_test` takes sentence embeddings from an encoder the
user supplies. DeFacto does not ship an encoder.
