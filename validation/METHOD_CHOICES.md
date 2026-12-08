# Method choices and the evidence behind each

Every test, interval, threshold and evaluation design in the validation study, with the reason it is the one we use. A reason is one of three kinds:

- **Theory.** The method is exact or optimal under assumptions that hold for this data.
- **Nature of the data.** The method fits a property of the data, such as ties, clusters or bounded scores.
- **Empirical.** We ran the alternatives on the same draws and kept the best, or kept the one tied for best that is conventional or easier to read.

The decision rule for empirical choices is fixed in advance. Real verifier data decides before simulation, since real data is what users audit. When alternatives are within about 2 of each other on real data, we keep the conventional or more interpretable one.

Scripts for the comparisons are in `validation/experiments/alternatives/`, with outputs in `validation/results/study/alternatives/`.

## Audit tests

| Component | Choice | Alternatives tested | Basis | Evidence | Decision |
|---|---|---|---|---|---|
| Drift test, p-value | KS with a permutation p for ties or n < 1,000 | scipy KS (exact and asymptotic), scipy Anderson-Darling | Theory and nature of the data | The asymptotic and exact KS formulas assume continuous data. On 5-point scores scipy's KS rejects in 0.2% to 0.6% at nominal 5%, and scipy's AD in 8.1% to 8.7%. The permutation p rejects in 2.9% to 4.8% | Keep |
| Drift test, statistic | KS | Anderson-Darling and Mann-Whitney, both with exact or permutation p | Empirical | On a synthetic 0.2 SD location shift at n = 300, AD detects 65.5% and Mann-Whitney 65.4%, against 53.8% for KS. On the real MNLI to ANLI R1 shift, AD detects 79.5%, 85.0% and 97.2% at n = 30, 100 and 300, against 77.3%, 83.0% and 94.3% for KS. Mann-Whitney detects location shifts only | Keep KS. AD gains 2 to 3 on real data, and KS gives D, the effect size used by the effect floor |
| Drift effect floor | KS flags only when D ≥ 0.1 | none | Nature of the data | On real data, MNLI matched against mismatched moves confidence by D 0.01 to 0.04, and KS without the floor is significant in 12.5% at n = 1,000. With the floor, 0.1%. The real ANLI shifts have D 0.088 to 0.51, so one of 12 runs (D 0.088) sits below the floor | Keep, and state that 0.1 is a practical threshold. Any value between 0.041 and 0.088 separates these two real cases |
| PSI | 10 reference-quantile bins, bands 0.1 and 0.25, null from Dirichlet(counts + 1/bins) | PSI with fixed bands only | Theory and empirical | The bands are the credit-risk convention, kept so values compare with practice. The fixed band fires on 85% of real same-source halves at n = 100. The simulated null holds 3.9% to 5.6% on simulation and 4.1% to 5.2% on real data | Keep. PSI is descriptive next to KS (see family-wise control) |
| Calibration statistic | 15-bin equal-width ECE | equal-mass bins, 5, 10 and 20 bins, signed mean gap, min-p of ECE and mean gap | Empirical | On real verifiers, 5 to 20 bins land within 3.5 of each other in every cell (91.6% to 93.2% at n = 300, 54.5% to 58.0% at n = 30). Equal-mass bins detect 85.1% against 92.5% at n = 1,000 on simulation. The mean gap detects uniform overconfidence better on simulation (62.0% against 45.0% at n = 300) but misses miscalibration that leaves the mean unchanged (4.1% to 5.4%). The exact min-p combination of the two sits between them (57.0% and 25.0% against ECE's 45.0% and 32.2%). On real verifiers ECE is as good or better than the combination (56.8% against 54.6% at n = 30 on MNLI) | Keep 15-bin ECE, the setting of Guo et al. (2017), so values compare with published ones |
| Calibration p-value | Consistency resampling, outcomes drawn from the observed confidences | none needed | Theory | Exact by construction. Rejects in 4.90% and 4.96% of 20,000 draws on real MNLI confidences, with uniform p-values (KS p = 0.20 and 0.36) | Keep |
| Calibration severity | Graded on ECE above a calibrated judge's mean ECE | raw ECE | Theory and empirical | Small samples inflate ECE (0.18 on average at n = 30 for a calibrated judge). Grading the excess cut medium-or-high ratings of a mildly miscalibrated real model from 60% to 9.7% of subsets at n = 30 | Keep |
| Subgroup test | Permutation test of the max accuracy gap | uncorrected pairwise z, chi-square of homogeneity with permutation p | Theory and empirical | Pairwise z ignores multiplicity (16% to 28% false alarms). Chi-square detects 1 to 6 more on simulation, and 0 to 2 more on the real HANS and genre gaps (18.0% against 15.7% at n = 30 on HANS) | Keep max gap. Gains on real data are within 2, and the max gap is the reported effect |
| Family-wise control | Holm over one hypothesis per drift comparison (KS), with PSI following its KS | Holm over every test (PSI and KS counted separately), PSI and KS combined as 2 × min p | Theory and empirical | PSI and KS test the same hypothesis on the same samples, so counting both spends alpha twice. With one per column, drift detection at n = 100 rises from 52.5% to 58.2% and calibration from 26.0% to 34.6%, and the report raises a false alarm in 0.8% to 4.8% of clean audits (audit_familywise.json) | **Changed.** `build_report` now pairs them |
| Holm, not Bonferroni or Hochberg | Holm | none needed | Theory | Holm controls family-wise error under any dependence and rejects everything Bonferroni does. Hochberg needs positive dependence that a mixed audit does not guarantee | Keep |

## Intervals

| Component | Choice | Alternatives tested | Basis | Evidence | Decision |
|---|---|---|---|---|---|
| Kappa interval, unclustered | BCa bootstrap | percentile bootstrap, jackknife-t | Empirical | BCa covers 94.0% to 97.2% at n ≥ 100 and 88% to 99% at n = 30. Jackknife-t covers 78.5% to 78.8% at n = 30 in the binary cases | Keep BCa |
| Kappa interval, perfect agreement | Exact binomial bound on agreement | bootstrap alone | Theory | The bootstrap gives [1, 1] when every item agrees. Coverage at kappa 0.9 and n = 30 rose from 78% to 99% | **Changed** earlier |
| Kappa interval, clustered | Cluster BCa, widened to the cluster jackknife-t interval below 30 clusters | iid BCa, cluster BCa alone | Nature of the data and empirical | Ignoring clusters covers 69% to 73% at any number of clusters. Cluster BCa covers 84.3% at 5 clusters and 91.3% at 10. Jackknife-t with K - 1 degrees of freedom covers 91.0% and 93.6%. The wider of the two covers 91.4% and 94.4% here, and 90.4% and 93.3% in the full coverage study | **Changed.** The wider of the two below 30 clusters |
| Kappa interval at prevalence 0.1, n = 30 | BCa, 89% coverage | jackknife-t (79%) | Empirical | With about 3 positive items in 30, both methods we tried under-cover, and kappa itself is unstable at that size. Coverage is 98% at n = 100 | Keep BCa and the warning below 100 items |
| Rates in every table | Wilson score interval | Wald | Theory | Wald fails near 0 and 1, where most false alarm rates sit | Keep |

## Contamination

| Component | Choice | Alternatives tested | Basis | Evidence | Decision |
|---|---|---|---|---|---|
| n-gram size | 13 | 8, 10, 16 | Empirical | Identical results at every level. The match score comes from aligned coverage, whose block length is 5 | Keep 13, the GPT-3 convention |
| Boilerplate filter | Drop n-grams found in many train items | no filter | Empirical | Without it, a shared prompt template makes every clean GSM8K set look contaminated | Keep |
| Copy level | Match score ≥ 0.6 | 0.4, 0.5, 0.8 | Empirical | At 0.8, recall is 2.2% for copies with 20% of words replaced. At 0.6, it is 95%, 99.8% for changed numbers and 14% at 30% replaced. The clean items at 0.6 or more are train problems reused with new names and numbers, confirmed by reading them (test items 602, 632 and 824, and 579 with a prompt template). Between 0.5 and 0.6, read by hand, 2 more clean items reuse a train problem whole (448 and 579 on raw questions), 3 keep its structure with a new question (918, 974, 979), 1 adds a step (1114) and 2 are different problems (595, 1177). The 0.6 level calls only items that keep a train problem whole | **Changed** from 0.8 |

## Evaluation design

| Component | Choice | Basis | Evidence |
|---|---|---|---|
| Error rates on simulation | 1,000 seeds per cell, deterministic seeds per cell | Theory | Monte Carlo standard error at most 1.6 on a rate |
| Minimum detectable effect | Bisection to 80% power, 400 replicates per step | Theory | Power rises with effect size for every test, so bisection converges |
| Real-data nulls | Random halves, shuffled group labels, outcomes drawn from real confidences | Theory | Each is a null by construction on real inputs |
| Real-data calibration near-null | Isotonic recalibration refitted outside each draw | Empirical | Temperature scaling left 9 of 12 runs miscalibrated. Drawing from one fixed held-out pool distorts the p-values (KS p = 9e-28), and refitting per draw removes that |
| Small-n audits of the verifier | Random subsets compared with the full-data verdict | Theory | The full data is the best available reference for what the subset should conclude |
