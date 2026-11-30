# Evaluation validity as tooling

This note records the research idea behind DeFacto.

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

A positive correlation does not clear a reward on its own. A verifier can give
higher scores to true claims on average and still give a score above 0.8 to
most false claims that share words with the evidence. DeFacto therefore also
measures how far reward overstates success among high-reward items, runs the
same checks inside each subgroup, and tests whether reward pulls away from
success across training checkpoints. In the defacto-verifier audit, these checks
flagged the HANS word-overlap shortcut and the DPO collapse on all three seeds.
The earlier correlation-only check had passed both.

The drift checks, Population Stability Index and Kolmogorov-Smirnov, come from
model risk management practice. They answer whether the monitored distribution
is still the one the model was validated on.

The audit report maps each finding to NIST AI RMF, OSFI E-23, and the EU AI Act.

## What is new and what is not

No single statistic here is new. Kappa, calibration error, PSI, and KS are
standard. The contribution is the assembly. DeFacto is one small tool, with one
dependency, that asks whether an evaluation is true and maps the answer to the frameworks a
validation team must answer to.
