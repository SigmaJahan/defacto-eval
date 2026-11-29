# How DeFacto compares

DeFacto overlaps with a few established tools. This page states where the
overlap is and where DeFacto sits instead of pretending the overlap does not
exist. The descriptions of other tools are at the capability level and may
change as those projects evolve.

| Capability | DeFacto | Evidently | Deepchecks | Cleanlab | lm-eval-harness |
|---|---|---|---|---|---|
| Benchmark leakage and contamination | Yes | No | Partial | No | No |
| Group-identity leak probe | Yes | No | No | No | No |
| Judge agreement, kappa, calibration | Yes | No | Partial | No | No |
| Reward-hacking detection | Yes | No | No | No | No |
| Distribution drift, PSI, KS | Yes | Yes | Partial | No | No |
| Governance-mapped audit report | Yes | No | No | No | No |
| Runs on NumPy alone | Yes | No | No | No | No |
| Command-line interface | Yes | Yes | Yes | Yes | Yes |

## What each tool is for

- **Evidently** is ML monitoring. It tracks data drift, data quality, and model
  performance over time, with dashboards and reports. It does not audit an LLM
  judge against ground truth, and it does not detect benchmark leakage.
- **Deepchecks** validates data and models, with some LLM property checks. Its
  focus is data quality and distribution checks, not evaluation integrity.
- **Cleanlab** finds label errors in datasets using confident learning. It is
  about fixing the labels, not about whether a judge, reward model, or
  benchmark is trustworthy.
- **lm-eval-harness** runs benchmarks like MMLU and reports scores. It executes
  the evaluation; it does not check whether the evaluation itself leaked.

## Where DeFacto is distinct

DeFacto is the only tool in this table that treats the evaluation itself as the
object of study. It asks whether a benchmark leaked, whether a judge agrees with
people, whether a reward model can be gamed, and whether the score distribution
shifted. Then it writes the answer as an audit mapped to AI governance
frameworks.

The overlap with Evidently on drift is real. If drift monitoring is all you
need, Evidently has more dashboards and integrations. If you need one small,
auditable tool that covers leakage, judge reliability, reward hacking, and drift
with a governance-mapped report, DeFacto is the narrower fit.

## Honest gaps

DeFacto does not have Evidently's dashboards or integrations. It does not run
benchmarks like lm-eval-harness. It does not fix labels like Cleanlab. Its
leakage detection is verbatim n-gram overlap, not semantic paraphrase detection,
which would need an embedding model.
