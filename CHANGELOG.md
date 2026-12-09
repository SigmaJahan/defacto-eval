# Changelog

Notable changes to DeFacto, newest first. Versioning follows Semantic
Versioning.

## Unreleased

### Added

- `contamination_test` in `defacto.leakage`, which sets the contamination
  level on the train split itself. Held-out train items are scored against
  the other train items, and a test item is flagged when its conformal
  p-value against them is at most `level`. With sentence embeddings of both
  splits, the score combines the n-gram match score and the nearest-train
  cosine. On GSM8K at `level=0.01` it found 26.0% of copies with 30% of
  words replaced, against 13.2% for the match score alone, and flagged 0.1%
  of unmodified test items. On MATH, held-out train items reach the 0.6 copy
  level as often as test items (14.3% and 15.3%), so the fixed level there
  counts the benchmark's own reuse of problems.
- `family_alpha` on `build_report`, which adjusts the p-values of the
  calibration, subgroup gap, drift and reward drift findings with Holm's
  step-down procedure and rates a finding info when its adjusted p is above
  that level. Each such finding reports `holm_p_value`. In a simulated audit
  of 14 tests on clean data, the report raised at least one false alarm in
  31% to 39% of audits at n = 30 to 300 and in 9.2% at n = 1,000. With
  `family_alpha=0.05` the rate was 0.7% to 4.8%. `holm_adjust` in `defacto.report` returns the adjusted
  p-values.
- `drift_findings` gives the PSI and KS findings of one comparison a shared
  `metrics["hypothesis"]`, with KS as the primary test. `build_report` with
  `family_alpha` counts the pair once, and the PSI finding follows the
  adjusted p of its KS test. In a simulated audit with 6 monitored columns,
  detection of a 0.5 SD shift at n = 100 rose from 52.5% to 56.1%, and of a
  0.1 overconfidence gap from 45.2% to 51.5% (alternatives/family.txt), and the report raised a false
  alarm in 0.7% to 4.8% of clean audits.
- `ngram_containment` reports `copy_level` (0.6) and
  `n_match_ge_copy_level`, and `contamination_findings` counts copies at
  that level. At the earlier 0.8 level, 2% of GSM8K copies with 20% of words
  replaced were found. At 0.6, 95% are, and the unmodified test items that
  reach it are train problems reused with new names and numbers.
- With fewer than 30 clusters, `agreement` widens the cluster bootstrap
  interval to the leave-one-cluster-out jackknife interval with a t
  quantile, and reports the latter as `ci_jackknife_t`. Coverage of the 95%
  interval with 5 clusters rose from 84% to 90% in simulation.
- When every answered item agrees, `agreement` takes the lower end of the
  kappa interval from the exact binomial bound on agreement and sets
  `ci_exact_bound`. The bootstrap interval was [1, 1] in that case. For a
  binary judge with kappa 0.9 at n = 30, coverage of the 95% interval rose
  from 78% to 99% in simulation.
- `high_reward_failures` in `defacto.hack`, which measures how far reward
  overstates success among items with reward at or above a threshold, with a
  bootstrap interval, and reports the share of failures that get high reward.
- `reward_success_divergence`, which tests whether the gap between reward and
  success grows over training steps and also detects a collapse that later
  recovers.
- `subgroup_hacking`, which runs the correlation and high-reward tests inside
  each group with a Bonferroni-corrected level.
- `detect_hacking` takes `groups`, `reward_threshold`, `tolerance`,
  `drift_tolerance` and `n_bootstrap`, and returns `flags`, the list of every
  detector that fired.
- The `hack` command reads an optional `group` field and takes
  `--reward-threshold` and `--tolerance`.
- Report findings and governance references for the three new detectors.
- Input validation on every public function, in `defacto._validate`. Bad inputs
  raise `InputError`, a subclass of `ValueError`, with a message that names
  the argument and the row.
- `nan_policy` on `detect_hacking`, `psi`, `ks_two_sample` and
  `distribution_drift`, and `--nan-policy` on the `hack` and `drift` commands.
  `"omit"` drops non-finite rows and reports them.
- `analyze_judge` returns `warnings` when gold and judge use different label
  sets or labels that differ only in case. The report shows them as a
  `judge_label_mismatch` finding.
- `top_reward_success_drop` in `defacto.hack`, which splits items into bands
  by reward rank and flags a top band that succeeds less often than a lower
  band. The test works on any reward scale, so `detect_hacking` now detects a
  shortcut on logit or rescaled rewards, which 0.2.0 missed in every run.
  It feeds the verdict as `success_drops_at_top_reward`.
- `detect_hacking` returns `not_assessed`, the tests that could not run on
  the data and why. The report lists them.
- `ngram_containment` reports `coverage`, the share of a test item's tokens
  inside n-grams shared with its best-matching train item. One changed word
  breaks up to `n` n-grams but only one token.
- `normalize_text` and a `normalize` argument (on by default) for
  `ngram_containment`, `near_duplicates` and `near_duplicates_minhash`.
- `agreement` and `analyze_judge` return `kappa_abstain_as_error` and
  `accuracy_abstain_as_error`, with an interval, whenever the judge abstains.
- `psi` takes `binning`, `"quantile"` (the new default) or `"uniform"`.
- The identity probe returns `permutation_unit`.
- `psi` returns `p_value`, `chance_psi` and `band`. The p-value tests whether
  the PSI exceeds what two samples of these sizes from one distribution
  produce. The test costs one draw per bin per simulation, whatever the sample size.
- `ks_two_sample` takes `alpha` and `min_effect` (default 0.1) and returns
  `flagged`, which needs both a significant p-value and `D >= min_effect`.
  `distribution_drift` passes them on, and the `drift` command takes
  `--ks-min-effect` and `--seed`.
- `ece` returns `chance_ece` and `p_value`, from simulated judges that are
  calibrated by construction and use the same confidences.
- The judge subgroup breakdown returns `p_value` and `chance_gap`, from a
  permutation test of the maximum accuracy gap, and `n_answered` per group.
- `analyze_judge` takes `n_permutations` for both tests.
- `ngram_containment` takes `max_train_freq` and reports
  `n_boilerplate_ngrams`.
- `reward_success_divergence` runs a change-point test and returns
  `change_point` and `change_point_flagged`. The test finds the split between two
  blocks of steps with the largest rise in mean gap (or fall in success, for
  rewards outside [0, 1]) and tests it against shuffled items. A collapse
  from step 2 on that never recovers, over 20 steps of 100 items with a
  0.1 drop, was flagged in 46% of runs and is now flagged in 74%. The report
  states the shift and the step where it starts.
- `high_reward_failures` returns `cause`. The function rescales the reward through
  one increasing curve fitted to success (Platt scaling) and tests the
  rescaled reward on the same high-reward items. `"miscalibration"` means
  the rescaling removes the overestimation, so the reward ranks items correctly
  and promises too much success. `"shortcut"` means it does not, or the
  reward has fewer than 10 distinct values or does not rank success. The function also
  returns `rescaled_overclaim`, its interval, and `rescaled_fit_p_value`, a
  Hosmer-Lemeshow test of the rescaling inside the high-reward band.
- `reward_success_divergence` returns `cause` and `step_effect` when it
  fires. `"miscalibration"` means the divergence goes away after the same
  rescaling and the success a given reward buys does not fall
  significantly over the run.
- `detect_hacking` returns `miscalibrated` and the verdict
  `reward_miscalibrated` (severity "medium") when the only tests that fired
  are explained by miscalibration. `subgroup_hacking` returns
  `miscalibrated_groups`. The report has findings `reward_miscalibrated`,
  `reward_divergence_miscalibrated` and `subgroup_reward_miscalibrated`,
  each with governance references.
- `ks_two_sample` takes `method` (`"auto"`, `"asymptotic"` or
  `"permutation"`), `n_permutations` and `seed`, and returns `p_method` and
  `ties`.
- A governance reference for `judge_risk_coverage`.
- `cluster_bootstrap` takes `features` and `from_sums`, a fast path for
  statistics that depend only on sums over clusters. Kappa uses it.
- `agreement` returns `ci_warning` when the interval resamples fewer than 30
  clusters or fewer than 100 items, and `identity_probe` always returns one
  with the probe interval's measured coverage. The report shows both.

### Changed

- `ece` tests calibration with the exact minimum-p combination of the ECE
  test and Spiegelhalter's Z by default, and reports `p_value_ece`,
  `spiegelhalter_z` and `p_value_spiegelhalter`. On resampled MNLI
  predictions, detection at n = 100 rose from 75.5% to 81.4%, detection of
  underconfidence rose from 5.1% to 17.3%, and the false alarm rate on real
  null data stayed at 4.0% to 5.5%. The smallest overconfidence gap
  detected with 80% power at n = 100 fell from 0.133 to 0.105. Pass `test="ece"` for the 0.2.0 test.
- `agreement` without clusters uses a Dirichlet posterior interval for
  kappa (prior mass 2/k^2 per cell). At prevalence 0.05 and n = 30 the 95%
  BCa interval covered 64.8% of the time and the Dirichlet interval 93.7%.
  Its worst coverage across the stress settings was 93.3%.
  With clusters the default stays the cluster BCa interval. Pass
  `method="bca"` for the 0.2.0 interval.
- Cohen's kappa is undefined (NaN) when chance agreement is 1, as when both
  raters give one label to every item. `agreement` sets `kappa_undefined`
  and reports no interval. Kappa was 1.0 with interval [1, 1] before.
- The subgroup gap test permutes whole clusters when `clusters` is given and
  each cluster sits in one group, and permutes within clusters when groups
  cross them. On MT-Bench human and GPT-4 judgments with no planted gap, the
  item permutation raised a false alarm in 48% to 62% of draws and the
  cluster permutation in 1.7% to 6.9%.
- Drift findings from fewer than 30 items in either window carry a note
  that the test has little power at that size.
- `to_json` writes NaN and infinite values as null, so the output is valid
  JSON.
- Text is normalized before n-gram matching (NFKC, case folding, punctuation
  removed, zero-width characters removed). A lowercased GSM8K copy was found
  1% of the time and is now found 100% of the time. Pass `normalize=False`
  for the 0.2.0 behavior.
- Test items shorter than `n` tokens are matched whole against the train
  set. A verbatim short copy scored 0.0 and now scores 1.0. Identical short
  texts are now reported as near-duplicates.
- The contamination finding counts items by token coverage. Its severity can
  rise on data where 0.2.0 reported low.
- PSI bins at the reference sample's quantiles by default. One outlier hid a
  1 SD shift in every run with fixed-width bins. Quantile bins detect it in
  every run. PSI values differ from 0.2.0. Pass `binning="uniform"` for the old
  bins.
- The identity probe shuffles group labels between clusters when every
  cluster carries one label. Shuffling rows gave a false-positive rate of
  0.265 at a nominal 0.05. The rate is now 0.05.
- The judge agreement finding reports kappa with abstentions scored as
  errors, and its severity follows the lower of the two kappas. A judge that
  abstained on every error was rated "info" with kappa 1.0.
- On rewards outside [0, 1], `reward_success_divergence` also flags reward
  inflation, a significant rise in reward while success does not rise. That case was
  flagged in 4% of runs and is now flagged in 96%.
- `subgroup_hacking` raises the permutation count with the number of groups.
  With more than 50 groups the per-group level fell below the smallest
  possible p-value, so a group with inverted reward was never detected.
- A NaN or infinite value now raises an error by default. Before, one NaN
  reward turned every hacking test off, and one NaN in a PSI reference hid a
  2 SD shift.
- `cohen_kappa` and `agreement` return NaN when no item has both a gold label
  and a judge answer. The report says kappa was not assessed. Before, it
  printed kappa 0.000 rated high.
- `confident_error_indices` from `analyze_judge` now point to rows of the
  input. Before, they counted only answered rows, so they were wrong whenever
  the judge abstained.
- The CLI prints a one-line error and exits with code 2 on bad input. Before,
  28 of 48 malformed inputs in the simulation study ended in a traceback. A record
  missing a required field, an optional field given on only some records, and
  a file of the wrong shape are now all named in the error.
- Arguments are validated: `n` below 1, an unknown tokenizer name, `bins` below
  2, `alpha` outside (0, 1) and group keys that print alike (`1` and `"1"`)
  now raise errors instead of returning a wrong result.
- The identity probe needs at least two groups and says so.
- The README described permutation p-values as exact. They are Monte Carlo.
- A PSI in the moderate or significant band now reads `not_significant`,
  rated "info", when sampling variability alone gives a PSI that large. With no shift, two
  samples of 50 read as a shift in 98% of runs. They now do in 5%.
- KS drift is rated "medium" only when `D` is at least `min_effect`. A shift
  of 0.01 standard deviations in a million rows was rated "medium" in every
  run.
- The judge subgroup gap and calibration findings are rated "info" when the
  test finds no effect beyond sampling variability, and at least "low" when it
  does. With no group effect, 8 groups of 25 items were rated medium or high
  in 99% of runs, now 1.7%. A calibrated judge with 30 items was rated medium
  or worse in 98% of runs, now 5%. A real 0.04 gap at 5,000 items per group
  was rated "info" and is now "low".
- A group whose items were all abstentions had accuracy 0 and could create a
  gap. Its accuracy is now NaN and it is left out of the gap.
- Kappa and F1 from fewer than 30 answered items are rated "low", with a note
  that the sample is too small. Kappa 1.0 from 4 items was rated "info".
- The divergence peak test compares each step against the first at a
  Bonferroni level with a pooled variance. With 100 null steps of 10 items
  it flagged a peak in 34.5% of runs, now 1%. Steps with one item no longer
  raise NumPy warnings.
- `ngram_containment` ignores n-grams found in more than `max_train_freq`
  train items (by default the larger of 10 and 1% of the train set), such as
  a prompt template wrapped around every question. With a shared 32-word
  template around unmodified GSM8K, token coverage rated the split "high". The rating is
  now "low", and wrapped copies of train items are still found. The same
  rule cuts a 10k by 10k run with a shared template from 191 s to 1.4 s. A
  100k by 10k run that did not finish in 30 minutes now takes 13 s.
- The contamination finding is rated "medium" from partial matches only when
  at least 3 items, and at least 0.2% of the test set, reach 50% coverage.
  The unmodified GSM8K test set was rated "medium" over one item.
- The divergence trend, peak and change-point tests each run at `alpha / 2`.
  Null runs are flagged in 0.3% to 4.3% of our simulations, against 2% to 5%
  before the change-point test. A collapse-and-recover of 0.3 over 20 steps
  of 10 items is flagged in 23% of runs, down from 29%.
- A reward that ranks items correctly but is overconfident (temperature 3)
  was labeled `high_reward_failures` in 100% of runs at n = 10,000. That reward is
  now labeled `reward_miscalibrated` in 96%. Shortcuts that give high reward
  to failures are still labeled `high_reward_failures` in 100% of runs at
  n = 10,000. An overconfident reward on a policy that improves over training
  was labeled reward-success divergence in every run and is now labeled
  miscalibration in 91% to 97%.
- The identity probe verdicts are now `group_identity_signal` and
  `strong_group_identity_signal` (were `leakage_signal` and
  `strong_leakage_signal`). The probe tests whether text predicts its group.
  It stayed at chance on injected verbatim contamination, so the finding,
  docstring, CLI help and README now say it does not detect copied items.
  The report still reads the old verdict names.
- Weighted kappa on text labels with more than two categories raises an
  error unless `labels` gives the order. Sorting "low", "medium", "high"
  alphabetically gave 0.576 where the ordered value is 0.801. Numeric labels
  are still sorted.
- `ks_two_sample` uses a permutation p-value by default when the samples
  share a tied value or the smaller has fewer than 1,000 values, up to a
  pooled size of 20,000. On 5-point scores with no shift, the asymptotic
  p-value rejected 0.5% to 1.3% of the time at a nominal 5%. The permutation
  p-value rejects 2.2% at n = 50 and 4.5% to 5% at n = 200 to 2,000. A shift on 5-point scores at n = 200 is now
  found in 66.5% of runs, up from 37%. Pass `method="asymptotic"` for the
  0.2.0 behavior.
- Kappa intervals sum per-cluster confusion tables in one matrix product
  per batch of resamples, and the BCa jackknife subtracts one cluster's
  table from the total. The intervals match the earlier code to within
  1e-15. `analyze_judge` with intervals took 58 s at 8,000 rows and now
  takes 0.3 s. 100,000 rows take 4.3 s.
- With more than 1,000 clusters, the BCa jackknife for other statistics
  leaves out one of 1,000 random blocks of clusters at a time. The interval
  moves by about 4e-5 on a 2,000-cluster probe.
- The identity probe solves the ridge system once and reuses it for every
  permutation of the labels.
- `near_duplicates_minhash` keeps texts with no n-grams out of the LSH
  buckets. They all shared one empty signature, so 10,000 texts shorter than
  `n` made 50 million candidate pairs, took 409 s and used 3.9 GB. They are
  still matched exactly.
- `detect_hacking` no longer returns `no_hacking_signal` from a positive
  correlation alone. Any detector that fires now sets the verdict, and the step trend
  now feeds into the verdict. Results that passed under 0.2.0 can now be
  flagged.
- The PSI p-value draws the expected histogram from Dirichlet(counts +
  1 / bins), so the parameters sum to n + 1. The earlier counts + 0.5 gave
  7.6% false alarms at n = 30 with 10 bins and a nominal 5%. The rate is now
  5.75%.
- When the calibration test is significant, the severity grades the ECE
  minus the mean ECE of a calibrated judge with the same confidences. Binned
  ECE is biased upward at small n, and a mildly miscalibrated judge read
  medium or high in 60% of 30-item audits. That share is now 9.7%. The
  finding reports the value as `excess_ece`. Ratings can be lower than in
  0.2.0.
- `ngram_containment` adds aligned coverage, found by greedy string tiling
  against the five train items that share the most 5-grams, after removing
  boilerplate tokens. Each item reports `aligned_coverage` and
  `match_score`, the larger of the two coverages. Pass `align=False` to turn
  it off. At 1% contamination in 100 items, copies with 10% of
  words replaced are now flagged in 96% of runs, up from 4%, and reordered
  copies in 100%, up from 39%. Shared prompt templates still raise no alarm.
- Whole-item exact match runs for every test item and ignores the
  boilerplate filter. An item copied into more train items than the filter's
  cutoff scored 0 and now scores 1.
- The contamination finding rates any n-gram copy high. Copies found only by
  alignment rate high at 1% of the test set, medium at 0.2% with at least
  two copies, and low otherwise with the copies listed.

## 0.2.0 - 2026-11-29

### Added

- `defacto.viz` with nine plotting functions and a three-panel judge dashboard.
- `defacto.monitoring` with Population Stability Index and two-sample
  Kolmogorov-Smirnov.
- Precision, recall, and F1 per category in `defacto.judge`.
- CSV and pandas DataFrame export, plus `--format csv` and `--plot` on the CLI.
- A `drift` CLI command.
- Ruff, mypy, and pre-commit configuration, a `py.typed` marker, and
  `CITATION.cff`.

### Changed

- The package publishes as `defacto-eval`, since `defacto` is taken on PyPI.
  The import name and the `defacto` command stay the same.
- The repository was renamed to `defacto-eval`. The old URL redirects.
- Documentation fixes. The quickstart now describes the held-out ridge probe,
  the README states the paraphrase limitation, and the roadmap drops MinHash
  and the held-out probe, which shipped in 0.2.0.
- Python 3.10 is the minimum version.
- CI runs the linter, static type analysis and tests with a coverage report.
- Report prose rewritten in plain language.

## 0.1.0 - 2026-11-29

### Added

- Initial release: leakage detection, judge reliability, reward-hacking
  detection, and governance-mapped audit reports.
