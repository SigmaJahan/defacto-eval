# Evaluation validity as tooling

This note records the research idea behind DeFacto and the path to a workshop
submission. It is a working document, not a paper.

## The problem

A model can look better than it is for reasons that have nothing to do with the
model. The benchmark leaked into training. The judge agrees with itself but not
with people. The reward model can be gamed. The score distribution shifted since
the reference window.

These are silent failures. They are fluent, well-scored, and wrong. A standard
evaluation reports the score and hides the failure. The work behind DeFacto
treats the evaluation as the object of study.

## The methods

DeFacto packages four checks, each grounded in prior work.

The group-identity probe generalizes a finding from the ICSME 2026 evaluation
gap study. There, a classifier predicting program identity from within-program
evaluation features reached 0.62 accuracy against a 0.026 chance baseline,
showing that the evaluation leaked program identity. DeFacto turns that
diagnostic into a reusable held-out ridge probe with a permutation test and a
cluster-bootstrap interval.

The judge reliability checks draw on the annotation practice behind the ICSE
2026 attention-fault taxonomy, where two coders reached Cohen's kappa up to
0.928. DeFacto measures a judge against ground truth with kappa, calibration
error, risk-coverage, and confident errors, the answers a judge gets wrong while
sure it is right.

The reward-hacking check treats reward inflation without task success as a
silent failure. It tests whether reward correlates with verifiable success and
flags the cases where it does not.

The drift checks, Population Stability Index and Kolmogorov-Smirnov, come from
model risk management practice. They answer whether the monitored distribution
is still the one the model was validated on.

The audit report maps each finding to NIST AI RMF, OSFI E-23, and the EU AI Act.

## What is new and what is not

No single statistic here is new. Kappa, calibration error, PSI, and KS are
standard. The contribution is the assembly: one small tool, with one dependency,
that asks whether an evaluation is true and maps the answer to the frameworks a
validation team must answer to.

## Workshop submission outline

A fit is an evaluation or reliability workshop at NeurIPS, ICLR, or ACL.

- Title: a framing like "Detecting silent failures in LLM evaluation with
  leakage probes and judge audits".
- Problem statement: benchmark leakage, judge miscalibration, and reward
  hacking are evaluation failures, not model failures, and they need tooling.
- Method: the four checks, with the held-out ridge probe as the main technical
  contribution.
- Evidence: the contamination-recovery results in this repository, plus any
  real benchmark runs added later.
- Limitation: verbatim leakage only, no paraphrase detection, single author.

## Status

The tooling exists and is tested. What a submission still needs is one run on a
real public benchmark with results, which is the next work item.
