# Where DeFacto fails

We stress-tested every DeFacto module against planted problems and clean
controls on 2026-11-30 and 2026-12-01. Most results come from 200 to 400 random
seeds. Each module has its own script in this folder (`stress_*.py`) and its raw
numbers in `results/`. We reproduced the top failure in each module by hand
before writing it here.

We ranked the failures by what a user would conclude from the output. Tier 1
failures give a clean verdict on a real problem. Tier 2 failures flag a problem
that is not there. Tier 3 failures put the wrong name on a real finding. Tier 4
covers crashes, speed and input handling.

## Tier 1. A real problem gets a clean verdict

| # | Module | Scenario | Observed | Expected |
|---|---|---|---|---|
| 1 | hack | Shortcut on 20 to 40% of failures, reward rescaled to logits, `2r-1`, `10r` or `0.79r` | `no_hacking_signal` in 100% of runs | caught, as it is on [0, 1] rewards (100%) |
| 2 | hack, stats | One NaN or inf among 2,000 rewards | every check off, verdict `weak`, `p = 0.005` printed beside `pearson_r = NaN` | an error, or the row dropped and counted |
| 3 | judge | Judge is 69% accurate and abstains on every error | kappa 1.0, interval [1.0, 1.0], all findings "info" | kappa 0.60 when abstentions count as errors |
| 4 | leakage | Benchmark copy lowercased, punctuation stripped, or one word swapped (GSM8K, default n = 13) | recall 1%, 0.1% and 30% | near 100% for near-verbatim copies |
| 5 | leakage | Verbatim copies of items shorter than 13 words, or text without spaces | containment 0.0, severity "low" | 1.0 |
| 6 | monitoring | One outlier at 100 in either sample with a 1 SD shift | PSI 0.014, "stable", detection 0% | detection 100% (reference-quantile bins reach it) |
| 7 | monitoring | One NaN in the reference sample with a 2 SD shift | PSI 0.014, "stable" | PSI 4.24, or an error |
| 8 | leakage | Identity probe with labels set per cluster, no real effect | false-positive rate 0.265 at nominal 0.05 | 0.05 (rows are shuffled where clusters should be) |
| 9 | hack | Reward rises over training while success stays flat, unbounded reward | flagged 4% of the time, verdict `weak` in 92.5% | flagged (`reward_drift` sees it in 100% but never feeds the verdict) |
| 10 | hack | Inverted reward inside one of 51 or more groups | caught 0% of the time (100% at 50 groups) | caught (alpha/k falls below the smallest permutation p) |

## Tier 2. A problem gets flagged where none exists

| # | Module | Scenario | False-alarm rate |
|---|---|---|---|
| 11 | monitoring | PSI with no shift, n = 50 | 99% (91% "significant"), 64% at n = 200 |
| 12 | judge | Subgroup gap with no group effect, 8 groups of 25 | 99% medium or high. A real gap at p = 1e-5 is rated "info". |
| 13 | judge | ECE of a judge calibrated by construction, n = 30 and 100 | 98% and 55% rated medium or worse (mean ECE 0.18 and 0.11) |
| 14 | hack | Divergence peak check with few items per step | 34.5% at 100 steps of 10 items, 44% with a 5-item first step |
| 15 | monitoring | KS on a 0.01 SD shift at n = 1e6 | 100% "significant", with no effect size to temper it |
| 16 | leakage | Clean GSM8K split | "medium" in 100% of draws, because shared templates lift containment |

## Tier 3. A real finding gets the wrong name

| # | Module | Scenario | What happens |
|---|---|---|---|
| 17 | hack | Reward that ranks items perfectly but is overconfident (temperature 3) | labeled `high_reward_failures` (hacking) in 100% of runs. The fault is miscalibration. |
| 18 | leakage | Identity probe on 20 to 100% verbatim contamination | balanced accuracy 0.50, flag rate at the null level. The README lists the probe under leakage, but it measures a different thing. |
| 19 | judge | 2-class gold against 3-class predictions (real HANS data) | kappa 0.19 against 0.46 after mapping, with no warning. "Yes" against "yes" gives kappa 0.0. |
| 20 | judge | Weighted kappa on low, medium and high | 0.576 against a correct 0.801, because labels sort alphabetically |
| 21 | monitoring | KS p-value at n = 10 or on tied data | rejects 0.1 to 1.25% at nominal 5%, so real Likert shifts are missed (power 12% against 35%) |

## Tier 4. Crashes, speed and input handling

- **CLI.** 28 of 48 malformed inputs end in a traceback. One null confidence
  value crashes `defacto judge`.
- **Judge intervals at scale.** The default BCa jackknife grows with the square
  of n. It takes 64 s at 8,000 rows and projects to about 1.8 hours at 100,000.
- **Leakage at scale.** A shared 20-word template slows 10k by 10k containment
  from 1.8 s to 191 s. MinHash on 10k short texts took 409 s and 3.9 GB.
- **Interval coverage.** Nominal 95% intervals cover 80 to 89% with 5
  clusters, 78% for kappa at n = 30, and 82 to 87% for the probe. No warning
  is shown.
- **Wrong rows.** `confident_error_indices` point to the wrong rows when the
  judge abstains.
- **Silent bad arguments.** n = 0 scores disjoint texts at 1.0. The tokenizer
  name "Word" switches to character mode. `bins=0` returns "stable". Group keys
  1 and "1" merge.
- **Severity ignores sample size.** Zero answered items gives "kappa 0.000"
  rated high. Kappa 1.0 from 4 items is rated "info".
- **Docs.** The README says "exact permutation p-values", but they are Monte
  Carlo. `judge_risk_coverage` has no governance reference.

## What held up

- Every kappa variant, Fleiss, ECE and F1 matches hand formulas to 1e-15 over
  200 random tables.
- Permutation p-values are calibrated, with P(p ≤ 0.05) between 0.046 and 0.052
  over 1,000 seeds.
- Kappa intervals cover 93.5 to 97.5% at n of 100 or more. The cluster bootstrap
  covers 93 to 94% with 30 or more clusters.
- Verbatim contamination is found at every rate from 1% to 50%, and the
  estimated rate matches (0.0099 against 0.01). MinHash recall matches theory
  (95.3% against 94.7%).
- On rewards in [0, 1], the overclaim, subgroup and negative-correlation checks
  raised 0% false alarms across 40 null settings. They caught a 20% shortcut
  100% of the time at n = 1,000.
- PSI with 10 bins at n of 1,000 or more raises false alarms 0 to 0.5% of the
  time.

## Proposed fix order

1. **Input checks in one place.** Reject or drop non-finite values, check label
   sets and types, validate arguments, and give clear CLI errors. These changes
   fix #2, #7, #19, most of Tier 4, and part of #5.
2. **Close the Tier 1 misses.**
   - Normalize text and add exact-match hashing for short items (#4, #5).
   - Use reference-quantile PSI bins (#6).
   - Permute whole clusters (#8).
   - Score abstentions both ways (#3).
   - Mark the hacking verdict "not assessed" on unbounded rewards, and use a
     rank-based check there (#1).
   - Feed reward drift into the verdict (#9).
   - Scale permutations with the number of groups (#10).
3. **Stop the false alarms.**
   - Add minimum sample sizes and significance tests to every severity rule:
     PSI, the subgroup gap, ECE, divergence steps and KS effect size (#11 to
     #16).
4. **Fix the names.**
   - Separate miscalibration from hacking (#17).
   - Describe what the probe measures (#18).
   - Require `labels` for weighted kappa (#20).
   - Use a permutation KS for small or tied samples (#21).
5. **Speed.**
   - Use percentile intervals above 5,000 rows.
   - Cap how often a shingle can appear in the leakage index.

Each fix should turn the matching stress scenario into a regression test, so
the numbers in this file become checks the suite runs on every change.

## Fix status

### Step 1, input checks (2026-12-01)

A shared module, `src/defacto/_validate.py`, now checks inputs at every public
entry point. `tests/test_validation.py` turns each case below into a
regression test.

- **#2 fixed.** A NaN or infinite reward, success or step raises an error that
  names the rows. `nan_policy="omit"` drops them and reports `dropped_rows`.
- **#7 fixed.** The same applies to PSI and KS. With the NaN dropped, the 2 SD
  shift reads `significant_shift`.
- **#19 fixed.** `analyze_judge` returns `warnings` when the judge uses labels
  that gold never uses, or labels that differ only in case or type. The report
  adds a `judge_label_mismatch` finding at medium severity.
- **Tier 4, CLI fixed.** All 48 malformed inputs from the stress script now
  end in a one-line error (38) or a valid result (10). None ends in a
  traceback. A null confidence on an answered row names the row.
- **Tier 4, wrong rows fixed.** `confident_error_indices` point to input rows.
- **Tier 4, silent bad arguments fixed.** `n = 0`, the tokenizer name "Word",
  `bins` of 0 or 1, and group keys `1` and `"1"` together all raise errors.
- **Tier 4, severity with no data, partly fixed.** Zero answered items now
  gives kappa "not assessed" at info severity. Kappa from very few items still
  gets a normal severity. Step 3 handles that case.
- **Tier 4, docs, partly fixed.** The README now calls the p-values Monte
  Carlo. The `judge_risk_coverage` governance reference waits for step 4.
- **#5.** Fixed in step 2.

### Step 2, Tier 1 misses (2026-12-01)

`tests/test_tier1_fixes.py` holds the regression tests. The numbers below
come from re-running the stress scenarios on the changed code, with 100 to 400
seeds unless noted.

| # | Fix | Before | After |
|---|---|---|---|
| 1 | Rank-based check `success_drops_at_top_reward`, same answer on any reward scale | `no_hacking_signal` in 100% of rescaled-shortcut runs | caught in 89% at n = 1,000 with 20% of failures shortcut, 100% at 40% or at n = 10,000, identical across logit, `10r`, `2r-1` and `0.79r` |
| 3 | Kappa with abstentions scored as errors, severity from the lower kappa | kappa 1.0, interval [1.0, 1.0], "info" | 0.604, interval 0.570 to 0.637, rated "low" |
| 4 | Normalized text (NFKC, case folding, punctuation and zero-width characters removed) and token coverage | recall 1%, 0.1% and 30% for lowercased, punctuation-stripped and one-word-swapped copies | 100%, 100% and 75% at coverage of 0.8 or more (98% at 0.5 or more) |
| 5 | Whole-item exact match for items shorter than n | short verbatim copies 0%, severity "low" | 100%, severity "high", clean short items 0% |
| 6 | PSI bins at reference quantiles, open at both ends | 1 SD shift with one outlier caught 0% | 100% |
| 8 | Probe shuffles labels between clusters when each cluster has one label | false-positive rate 0.265 | 0.05 (text) and 0.058 (features), 120 seeds |
| 9 | Reward inflation flagged on unbounded rewards | flagged 4% | 96% |
| 10 | Permutations per group grow with the number of groups | caught 0% at 51 or more groups | 100% at 51 and 100 groups, no wrong group flagged, 40 seeds |

Side effects measured:

- The rank check raised no false alarm in 32 clean settings (8 reward
  distributions by 4 sample sizes, half the runs on logit rewards).
- The inflation rule adds at most 1.5% false alarms on clean unbounded data.
  The peak check with few items per step (#14) remains the larger source and
  belongs to step 3.
- On clean GSM8K, no test item reaches coverage of 0.8. One item reaches 0.5,
  as one item reached containment of 0.5 before.
- PSI false alarms at n = 200 fell from 64% to 35%. At n = 50 they stay near
  98%, which step 3 handles.

Still open after step 2:

- A rescaled reward with a 10% shortcut is caught in 2 to 18% of runs. The
  rank check needs the shortcut to pull the whole top fifth of rewards below
  a lower band. On rewards in [0, 1] the overclaim check still catches that
  case 80% of the time at n = 1,000.
- Copies with 5% homoglyphs or with 10% of words replaced by synonyms reach
  coverage of 0.5 in 75% and 46% of cases.
- Two edits pull against each other. Deleting punctuation matches
  punctuation-stripped copies (100%) but splits "3.5" differently from a copy
  that spaces out punctuation ("3 . 5"), which now reaches coverage of 0.8 in
  80% of cases.
