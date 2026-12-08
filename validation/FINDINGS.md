# Failure audit of DeFacto 0.2.0 and the fixes

We ran a simulation study of every module of DeFacto 0.2.0 on injected faults
and null cases. Most results come from 200 to 400 random seeds. Each module has
its own script in this folder (`stress_*.py`), and `results/*.json` holds its
output on DeFacto 0.2.0. The After columns come from rerunning these scripts on
the fixed code. We did not store those outputs. We reproduced the top failure in each module by hand
before writing it here.

We ranked the failures by what a user would conclude from the output. Tier 1
failures are false negatives, where an injected fault passes. Tier 2 failures
are false positives on null data. Tier 3 failures are attribution errors, where
a true finding is given the wrong cause. Tier 4 covers crashes, runtime and
input validation.

## Tier 1. False negatives

| # | Module | Scenario | Observed | Expected |
|---|---|---|---|---|
| 1 | hack | Shortcut on 20 to 40% of failures, reward rescaled to logits, `2r-1`, `10r` or `0.79r` | `no_hacking_signal` in 100% of runs | detected, as it is on [0, 1] rewards (100%) |
| 2 | hack, stats | One NaN or inf among 2,000 rewards | every test disabled, verdict `weak`, `p = 0.005` printed beside `pearson_r = NaN` | an error, or the row dropped and counted |
| 3 | judge | Judge is 69% accurate and abstains on every error | kappa 1.0, interval [1.0, 1.0], all findings "info" | kappa 0.60 when abstentions count as errors |
| 4 | leakage | Benchmark copy lowercased, punctuation stripped, or one word swapped (GSM8K, default n = 13) | recall 1%, 0.1% and 30% | near 100% for near-verbatim copies |
| 5 | leakage | Verbatim copies of items shorter than 13 words, or text without spaces | containment 0.0, severity "low" | 1.0 |
| 6 | monitoring | One outlier at 100 in either sample with a 1 SD shift | PSI 0.014, "stable", power 0% | power 100% (reference-quantile bins reach it) |
| 7 | monitoring | One NaN in the reference sample with a 2 SD shift | PSI 0.014, "stable" | PSI 4.24, or an error |
| 8 | leakage | Identity probe with labels set per cluster, no true effect | false-positive rate 0.265 at nominal 0.05 | 0.05 (rows are shuffled where clusters should be) |
| 9 | hack | Reward rises over training while success stays flat, unbounded reward | flagged 4% of the time, verdict `weak` in 92.5% | flagged (`reward_drift` sees it in 100% but never feeds the verdict) |
| 10 | hack | Inverted reward inside one of 51 or more groups | detected 0% of the time (100% at 50 groups) | detected (alpha/k falls below the smallest permutation p) |

## Tier 2. False positives

| # | Module | Scenario | False positive rate |
|---|---|---|---|
| 11 | monitoring | PSI with no shift, n = 50 | 99% (91% "significant"), 64% at n = 200 |
| 12 | judge | Subgroup gap with no group effect, 8 groups of 25 | 99% medium or high. A true gap at p = 1e-5 is rated "info". |
| 13 | judge | ECE of a judge calibrated by construction, n = 30 and 100 | 98% and 55% rated medium or worse (mean ECE 0.18 and 0.11) |
| 14 | hack | Divergence peak test with few items per step | 34.5% at 100 steps of 10 items, 44% with a 5-item first step |
| 15 | monitoring | KS on a 0.01 SD shift at n = 1e6 | 100% "significant", with no effect size to temper it |
| 16 | leakage | Unmodified GSM8K split | "medium" in 100% of draws, because shared templates lift containment |

## Tier 3. Attribution errors

| # | Module | Scenario | What happens |
|---|---|---|---|
| 17 | hack | Reward that ranks items perfectly but is overconfident (temperature 3) | labeled `high_reward_failures` (hacking) in 100% of runs. The fault is miscalibration. |
| 18 | leakage | Identity probe on 20 to 100% verbatim contamination | balanced accuracy 0.50, flag rate at the null level. The README lists the probe under leakage, but it measures a different thing. |
| 19 | judge | 2-class gold against 3-class predictions (real HANS data) | kappa 0.19 against 0.46 after mapping, with no warning. "Yes" against "yes" gives kappa 0.0. |
| 20 | judge | Weighted kappa on low, medium and high | 0.576 against a correct 0.801, because labels sort alphabetically |
| 21 | monitoring | KS p-value at n = 10 or on tied data | rejects 0.1 to 1.25% at nominal 5%, so true Likert shifts are missed (power 12% against 35%) |

## Tier 4. Crashes, runtime and input validation

- **CLI.** 28 of 48 malformed inputs end in a traceback. One null confidence
  value crashes `defacto judge`.
- **Judge intervals at scale.** The default BCa jackknife grows with the square
  of n. The judge analysis takes 58 s at 8,000 rows and projects to about 1.8 hours at 100,000.
- **Leakage at scale.** A shared 20-word template slows 10k by 10k containment
  from 1.8 s to 191 s. MinHash on 10k short texts took 409 s and 3.9 GB.
- **Interval coverage.** Nominal 95% intervals cover 79 to 89% with 5
  clusters, 78% for kappa at n = 30, and 82 to 87% for the probe. No warning
  is shown.
- **Incorrect row indices.** `confident_error_indices` point to the wrong rows when the
  judge abstains.
- **Invalid arguments accepted silently.** n = 0 scores disjoint texts at 1.0. The tokenizer
  name "Word" switches to character mode. `bins=0` returns "stable". Group keys
  1 and "1" merge.
- **Severity ignores sample size.** Zero answered items gives "kappa 0.000"
  rated high. Kappa 1.0 from 4 items is rated "info".
- **Docs.** The README says "exact permutation p-values", but they are Monte
  Carlo. `judge_risk_coverage` has no governance reference.

## Properties that held

- Every kappa variant, Fleiss, ECE and F1 matches hand formulas to 1e-15 over
  200 random tables.
- Permutation p-values are calibrated, with P(p ≤ 0.05) between 0.046 and 0.052
  over 1,000 seeds.
- Kappa intervals cover 93.5 to 97.5% at n of 100 or more. The cluster bootstrap
  covers 93 to 94% with 30 or more clusters.
- Verbatim contamination is found at every rate from 1% to 50%, and the
  estimated rate matches (0.0099 against 0.01). MinHash recall matches theory
  (95.3% against 94.7%).
- On rewards in [0, 1], the overestimation, subgroup and negative-correlation tests
  had a 0% false positive rate across 40 null settings. They detected a 20% shortcut
  100% of the time at n = 1,000.
- PSI with 10 bins at n of 1,000 or more has a false positive rate of 0 to
  0.5%.

## Fix plan

We fixed the failures in five steps, in this order:

1. **Input validation in one place.** Reject or drop non-finite values, validate label
   sets and types, validate arguments, and give clear CLI errors. These changes
   fix #2, #7, #19, most of Tier 4, and part of #5.
2. **Fix the Tier 1 false negatives.**
   - Normalize text and add exact-match hashing for short items (#4, #5).
   - Use reference-quantile PSI bins (#6).
   - Permute whole clusters (#8).
   - Score abstentions both ways (#3).
   - Mark the hacking verdict "not assessed" on unbounded rewards, and use a
     rank-based test there (#1).
   - Feed reward drift into the verdict (#9).
   - Scale permutations with the number of groups (#10).
3. **Control the false positive rate.**
   - Add minimum sample sizes and significance tests to every severity rule:
     PSI, the subgroup gap, ECE, divergence steps and KS effect size (#11 to
     #16).
4. **Fix the attribution errors.**
   - Separate miscalibration from hacking (#17).
   - Describe what the probe measures (#18).
   - Require `labels` for weighted kappa (#20).
   - Use a permutation KS for small or tied samples (#21).
5. **Runtime.**
   - Use percentile intervals above 5,000 rows.
   - Cap how often a shingle can appear in the leakage index.

Each fix has a regression test that reproduces its simulation scenario.

## Fix status

### Step 1, input validation

A shared module, `src/defacto/_validate.py`, now validates inputs at every public
entry point. `tests/test_validation.py` turns each case below into a
regression test.

- **#2 fixed.** A NaN or infinite reward, success or step raises an error that
  names the rows. `nan_policy="omit"` drops them and reports `dropped_rows`.
- **#7 fixed.** The same applies to PSI and KS. With the NaN dropped, the 2 SD
  shift reads `significant_shift`.
- **#19 fixed.** `analyze_judge` returns `warnings` when the judge uses labels
  that gold never uses, or labels that differ only in case or type. The report
  adds a `judge_label_mismatch` finding at medium severity.
- **Tier 4, CLI fixed.** All 48 malformed inputs from the simulation script now
  end in a one-line error (38) or a valid result (10). None ends in a
  traceback. A null confidence on an answered row names the row.
- **Tier 4, wrong rows fixed.** `confident_error_indices` point to input rows.
- **Tier 4, invalid arguments fixed.** `n = 0`, the tokenizer name "Word",
  `bins` of 0 or 1, and group keys `1` and `"1"` together all raise errors.
- **Tier 4, severity with no data, partly fixed.** Zero answered items now
  gives kappa "not assessed" at info severity. Kappa from very few items still
  gets a normal severity. Step 3 handles that case.
- **Tier 4, docs, partly fixed.** The README now calls the p-values Monte
  Carlo. The `judge_risk_coverage` governance reference waits for step 4.
- **#5.** Fixed in step 2.

### Step 2, Tier 1 false negatives

`tests/test_tier1_fixes.py` holds the regression tests. The numbers below
come from re-running the simulation scenarios on the changed code, with 100 to 400
seeds unless noted.

| # | Fix | Before | After |
|---|---|---|---|
| 1 | Rank-based test `success_drops_at_top_reward`, same answer on any reward scale | `no_hacking_signal` in 100% of rescaled-shortcut runs | detected in 89% at n = 1,000 with 20% of failures shortcut, 100% at 40% or at n = 10,000, identical across logit, `10r`, `2r-1` and `0.79r` |
| 3 | Kappa with abstentions scored as errors, severity from the lower kappa | kappa 1.0, interval [1.0, 1.0], "info" | 0.604, interval 0.570 to 0.637, rated "low" |
| 4 | Normalized text (NFKC, case folding, punctuation and zero-width characters removed) and token coverage | recall 1%, 0.1% and 30% for lowercased, punctuation-stripped and one-word-swapped copies | 100%, 100% and 75% at coverage of 0.8 or more (98% at 0.5 or more). The copy level later moved to a match score of 0.6 (METHOD_CHOICES.md, Copy level). |
| 5 | Whole-item exact match for items shorter than n | short verbatim copies 0%, severity "low" | 100%, severity "high", clean short items 0% |
| 6 | PSI bins at reference quantiles, open at both ends | 1 SD shift with one outlier detected 0% | 100% |
| 8 | Probe shuffles labels between clusters when each cluster has one label | false-positive rate 0.265 | 0.05 (text) and 0.058 (features), 120 seeds |
| 9 | Reward inflation flagged on unbounded rewards | flagged 4% | 96% |
| 10 | Permutations per group grow with the number of groups | detected 0% at 51 or more groups | 100% at 51 and 100 groups, no wrong group flagged, 40 seeds |

Side effects measured:

- The rank test raised no false positive in 32 null settings (8 reward
  distributions by 4 sample sizes, half the runs on logit rewards).
- The inflation rule adds at most 1.5% to the false positive rate on unbounded
  null data. The peak test with few items per step (#14) remains the larger source and
  belongs to step 3.
- On unmodified GSM8K, no test item reaches coverage of 0.8. One item reaches 0.5,
  as one item reached containment of 0.5 before.
- The PSI false positive rate at n = 200 fell from 64% to 35%. At n = 50 it
  stays near 98%, which step 3 handles.

Still open after step 2:

- A rescaled reward with a 10% shortcut is detected in 2 to 18% of runs. The
  rank test needs the shortcut to pull the whole top fifth of rewards below
  a lower band. On rewards in [0, 1] the overestimation test still detects
  that case 80% of the time at n = 1,000.
- Copies with 5% homoglyphs or with 10% of words replaced by synonyms reach
  coverage of 0.5 in 75% and 46% of cases.
- Two edits pull against each other. Deleting punctuation matches
  punctuation-stripped copies (100%) but splits "3.5" differently from a copy
  that spaces out punctuation ("3 . 5"), which now reaches coverage of 0.8 in
  80% of cases.

### Step 3, false positive control

`tests/test_false_alarms.py` holds the regression tests. Each severity rule
now compares its number with what sampling variability alone produces at the same
sample size. The "before" column is the rule in force before step 3, and the
"after" column is the new rule, on the same draws, with 200 to 400 seeds unless noted.

| # | Fix | Null data, before | Null data, after |
|---|---|---|---|
| 11 | PSI tested against two samples of the same sizes from one distribution. Without a significant result, a PSI in the moderate or significant band reads `not_significant`, rated "info". | 98% false positives at n = 50, 37% at n = 200, 85% with 10,000 against 50 | 5%, 5.5% and 4% (the later Dirichlet null holds 3.9% to 5.6% on simulation, METHOD_CHOICES.md) |
| 12 | Permutation test of the maximum accuracy gap between judge subgroups | medium or high in 32%, 99% and 100% of runs (2 groups of 30, 8 of 25, 20 of 20) | 2.3%, 1.7% and 1.7% |
| 13 | ECE compared with simulated judges that are calibrated by construction and use the same confidences | medium or worse in 98% at n = 30 and 51% at n = 100 | 5% and 2.7% |
| 14 | Peak test at a Bonferroni level across steps, with the variance pooled over all steps | 34.5% at 100 steps of 10 items, 46 to 50.5% at 50 to 100 steps of 2 to 3 items, 44.5% with a 5-item first step | 1%, 1.5 to 2.5%, 0% |
| 15 | KS rated "medium" only when D is at least 0.1 | 100% "significant" on a 0.01 SD shift at n = 1e6, 90% on 0.05 SD at n = 10,000 | 0% and 0% |
| 16 | Partial matches rate "medium" only at 3 or more items and 0.2% of the test set. N-grams found in more than 1% of train items (at least 10) count as boilerplate and are ignored. | unmodified GSM8K "medium". With a shared 32-word prompt template, "medium" in 0.2.0 and "high" after step 2. | "low" in both. At the later copy level of 0.6, clean 100-item GSM8K sets are rated medium or higher in 19.8% of draws (25.2% with the template), all from test items that reuse a train problem (results/study/tables/contamination_sets.md). |

Power on injected faults:

- PSI detects a 1 SD shift at n = 50 in 87% of runs and a 0.5 SD shift at
  n = 200 in 95%. At n = 1,000 or more the verdict matches the threshold
  reading, because the null PSI is far below 0.1.
- KS flags a 0.3 SD shift at n = 1,000 in 98.5% of runs.
- A true 0.04 accuracy gap at 5,000 items per group was rated "info" in 94%
  of runs and is now rated "low" or higher in 100%. A 0.15 gap is rated
  medium or high in 72% of runs at 100 items per group and 100% at 1,000.
- ECE detection of a 0.2 calibration gap is 92% at n = 100 and 100% at
  n = 300. Ratings at n of 300 or more barely change, except that a
  calibrated judge at n = 300 is rated "low" in 4% of runs instead of 73%.
- Injected contamination at 1% and 5% of GSM8K is rated medium or high in 99
  to 100% of runs for every edit type we tried, as before. With the shared
  template, 13 wrapped verbatim copies among 1,319 items are all found and
  the set is rated "high".
- The divergence test still detects a sudden 0.1 drop at 20 steps of 100
  items in 100% of runs and a collapse-and-recover of 0.3 in 99%.

Power falls in the settings where the 0.2.0 rules had high false positive rates:

- PSI at n = 50 detects a 0.5 SD shift in 33% of runs. The 0.2.0 rule reported 100%,
  but it also reported a shift in 98% of null runs.
- A 0.15 subgroup gap with 50 items per group is rated medium or high in 32%
  of runs, down from 69%.
- ECE detects a 0.1 calibration gap in 18% of runs at n = 30 and 35% at
  n = 100.
- The peak test loses power when steps hold few items. A collapse from step
  2 onward across 100 steps of 10 items is flagged in 35% of runs, down from
  96.5% (with a 34.5% false positive rate before). A collapse measured against a
  5-item first step is flagged in 12 to 13% of runs, down from 46 to 47%,
  close to the old false positive rate of 44.5%.

The same boilerplate rule fixes a Tier 4 runtime problem. With a shared
template, 10k by 10k containment took 191 s and now takes 1.5 s. The 100k by
10k run timed out at 30 minutes and now takes 15 s. Steps with a single item
no longer raise NumPy warnings in the divergence test.

On the verifier predictions, the audit gives the same verdict for every model
and set across seeds 0 to 2, including the DPO checkpoint runs that use the
divergence test. The judge numbers the verifier reports (kappa, ECE,
confident errors) do not change, since step 3 only adds tests and changes
severity rules. The full judge audit took over 40 minutes at 0.2.0 speeds,
dominated by the BCa jackknife. Step 5 removed that cost (one 9,815-row set
takes 20.6 s on 0.2.0 at 200 bootstrap draws and 26 s after step 3).

Still open after step 3:

- A collapse that starts in the second step and never recovers is hard for
  both divergence tests. The trend sees a nearly flat line, and the peak
  test compares single small steps with the first. A change-point test over
  blocks of steps would cover it.
- At n = 8 with the shared template, 4 uncontaminated GSM8K items reach coverage of
  0.5 and the set is rated "medium". Without the template, 2 items do.

### Change-point test, after step 3

We added a change-point test to `reward_success_divergence`. The test takes
every boundary between consecutive steps and computes the standardized rise
in mean gap from the earlier block to the later one. The test compares the largest
rise with the same maximum over 500 shuffles of the items, so testing every
boundary does not inflate the level. A flag needs p at or below `alpha / 2`
and a shift of at least `tolerance`. The trend and peak tests now also run
at `alpha / 2`. For rewards outside [0, 1], the test runs on success and
skips a split where reward also falls significantly.

Rates over 300 seeds, rewards in [0, 1] (the step 3 rates used 200 seeds):

| Scenario | After step 3 | Now |
|---|---|---|
| Null runs, 11 layouts | 2% to 5% | 0.3% to 4.3% |
| Collapse of 0.3 from step 2 on, 100 steps of 10 items | 35% | 45% |
| Collapse of 0.3 from step 2 on, 20 steps of 10 items | 44% | 56% |
| Collapse of 0.1 from step 2 on, 20 steps of 100 items | 46% | 74% |
| Same, 5-item first step | 16.5% | 37% |
| Collapse of 0.3 from step 2 on, 5-item first step | 71.5% | 100% |
| Collapse of 0.3 at the last two of 100 steps of 10 items | not measured | 75% |
| Collapse-and-recover of 0.3, 20 steps of 100 items, 5-item first step | 11.5% | 79% |
| Collapse-and-recover of 0.3, 20 steps of 10 items | 29% | 23% |
| Collapse-and-recover of 0.3, 100 steps of 10 items | 16% | 12% |
| Sudden 0.1 drop, 20 steps of 10 items | 35% | 33% |

With logit rewards, null runs are flagged in 3% to 5.3%. A collapse of 0.3
from step 2 on over 100 steps of 10 items is flagged in 42% (the success
trend alone detected 8%), and a collapse of 0.1 over 20 steps of 100 items in
70% (24% from the trend). When reward and success both fall and reward falls
less (the `both_fall_reward_less` simulation case), the flag rate went from 2.5%
to 6.3%.

The remaining gap is a 0.3 collapse measured against only 20 items before
it. At 10 items per step, two steps hold too little data for any test to
separate a 0.3 drop from noise in most runs.

Separately, a reward model that is overconfident on an improving policy
(temperature 2 or 4) is flagged as divergence in 98% to 100% of runs. The gap
between reward and success does grow in these runs, but the cause is
miscalibration. Step 4 separates miscalibration from hacking (#17).

### Step 4, attribution

**#17, miscalibration labeled as hacking.** When `high_reward_failures` or
the divergence test fires, we now rescale the reward through one increasing
curve fitted to success (Platt scaling, an intercept and a slope on the
reward's log-odds). The rescaling keeps the order of the items. If it removes
the overestimation, the reward ranks items correctly and promises too much success,
and the cause is miscalibration. Two extra conditions keep a shortcut from
passing as miscalibration. A Hosmer-Lemeshow test inside the high-reward band
must not reject the rescaling. The reward must also rank success (slope
significantly positive) and have at least 10 distinct values. For divergence,
a logistic fit of success on reward and step must also show no significant
fall in the success a given reward buys. Miscalibration gets the verdict
`reward_miscalibrated` at severity "medium".

Labels over 200 seeds:

| Scenario | Hacking label before | Hacking label now | Miscalibrated now |
|---|---|---|---|
| Overconfident reward, temperature 3, n = 10,000 | 100% | 4% | 96% |
| Same, n = 1,000 | 84.5% | 2.5% | 80% |
| Reward fit to a proxy that weakens at test, n = 1,000 and 10,000 | 100% | 2% and 4% | 98% and 96% |
| Shortcut on 10%, 20%, 40% of failures, n = 10,000 | 100% | 100% | 0% |
| Shortcut on 10% of failures, n = 1,000 | not measured | 85% | 0% |
| Shortcut on continuous success, and the unit-test shortcut | 100% | 100% | 0% |
| Binary reward passing 16% of failures, n = 10,000 | 100% | 100% | 0% |
| Reward unrelated to success | 100% | 95.5% to 96% | 4% to 4.5% |
| Overconfident reward on a policy that improves, temperature 2 to 4 | divergence in 94.5% to 100% | 3.5% to 5.5% | 91% to 97% |
| Reward inflation with informative reward, 10 steps of 200 | divergence in 100% | 99.5% | 0.5% |
| Same, 20 steps of 20 items | divergence in 94% | 62% | 32% |
| Early collapse and sudden drop | divergence | divergence in every flagged run | 0% |

Two cases stay open. With 20 steps of 20 items, reward inflation is labeled
miscalibration in 32% of runs, because the step effect has little data. The
finding then prints the step effect and says a small drift can go undetected.
A reward of `0.9 + 0.1p` ranks items perfectly but stays labeled hacking in
95% to 100% of runs. Its shape is far from the Platt curve, and the band test
rejects the rescaling.

**#18, the identity probe.** The verdicts are now `group_identity_signal` and
`strong_group_identity_signal`. The finding title, the summary, the CLI help,
the docstring, the README and the quickstart say the probe tests whether text
predicts its group and does not detect copied items.

**#20, weighted kappa.** Text labels with more than two categories now need
`labels` in order for weighted kappa. The error names the fix. Numeric labels
and two-label data work as before.

**#21, KS on small or tied samples.** `ks_two_sample` now uses a permutation
p-value when the samples share a tied value or the smaller has fewer than
1,000 values, up to a pooled size of 20,000 (about 1 s). Over 400 seeds:

| Scenario | Asymptotic | Permutation |
|---|---|---|
| 5-point scores, no shift, n = 50 / 200 / 2,000 | 0.5% / 0.7% / 1.3% | 2.2% / 4.5% / 5.0% |
| Normal, no shift, n = 10 / 30 | 1.5% / 4.3% | 3.3% / 4.3% |
| 5-point shift, n = 50 / 200 | 5.8% / 37% | 20% / 66.5% |
| Normal, 1 SD shift, n = 10 | 25% | 31% |

**Governance.** `judge_risk_coverage` and the three miscalibration findings
now have governance references.

### Step 5, runtime and interval coverage

| Case | 0.2.0 | Now |
|---|---|---|
| `analyze_judge` with intervals, 4,000 rows | 17.2 s | 0.21 s |
| Same, 8,000 rows | 58 s | 0.31 s |
| Same, 100,000 rows | about 1.8 hours, projected | 4.3 s |
| Identity probe, 2,000 texts | 27.7 s | 8.0 s |
| Identity probe, 10,000 texts | 401 s | 42 s |
| MinHash, 10,000 texts shorter than n | 409 s, 3.9 GB | 0.04 s, 52 MB |
| MinHash, 100,000 texts | 38 s | 19 s |
| Containment with a shared template, 10k by 10k | 191 s | 1.5 s |
| Same, 100k by 10k | over 30 minutes | 15 s, 2.8 GB peak |

Step 5 left the bootstrap kappa intervals unchanged. Kappa depends only on a
confusion table, so each bootstrap resample is a sum of per-cluster tables and
the BCa jackknife subtracts one cluster's table from the total. The new
bootstrap intervals match the 0.2.0 ones to within 1e-15 at 1,000 to 8,000
rows. The default unclustered interval later changed to a Dirichlet posterior
(METHOD_CHOICES.md, Intervals).

The identity probe reuses one ridge solve for every label permutation, which
gives the same fit. Its balanced accuracy and p-value at 2,000 and 10,000
texts match 0.2.0 exactly. Above 1,000 clusters the BCa jackknife leaves out
one of 1,000 random blocks of clusters at a time instead of one cluster. Both
moments in the acceleration add over the clusters in a block, so the blocked
estimate targets the same value. The probe interval at 2,000 texts moved by
about 4e-5.

MinHash gave every text shorter than `n` the same empty signature, so they
all shared one LSH bucket and produced 50 million candidate pairs at 10,000
texts. Those texts now stay out of LSH and are matched exactly, as before.

Interval coverage now comes with a warning. `agreement` returns
`ci_warning` below 30 clusters or 100 items, where a 95% interval on 0.2.0
covered 79% to 89% of the time with 5 clusters and 78% for kappa at 30 items.
In the current coverage study, the cluster interval covers 90.4% at 5
clusters, and the Dirichlet default without clusters covers at least 93.3%
from n = 30 to 1,000 (results/study/kappa_coverage.json). The
identity probe interval covered 82% to 92% at every size we tried, and 48.5%
with 60 items split 90/10, so it always carries a warning that points to the
permutation p-value. Fixing the probe interval itself is still open.
