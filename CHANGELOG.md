# Changelog

Notable changes to DeFacto, newest first. Versioning follows Semantic
Versioning.

## Unreleased

### Added

- `high_reward_failures` in `defacto.hack`. It measures how far reward
  overstates success among items with reward at or above a threshold, with a
  bootstrap interval, and reports the share of failures that get high reward.
- `reward_success_divergence`. It tests whether the gap between reward and
  success grows over training steps, and it also catches a collapse that later
  recovers.
- `subgroup_hacking`. It runs the correlation and high-reward checks inside
  each group with a Bonferroni-corrected level.
- `detect_hacking` takes `groups`, `reward_threshold`, `tolerance`,
  `drift_tolerance` and `n_bootstrap`, and returns `flags`, the list of every
  check that fired.
- The `hack` command reads an optional `group` field and takes
  `--reward-threshold` and `--tolerance`.
- Report findings and governance references for the three new checks.

### Changed

- `detect_hacking` no longer returns `no_hacking_signal` from a positive
  correlation alone. Any fired check now sets the verdict, and the step trend
  now feeds into the verdict. Results that passed under 0.2.0 can now be
  flagged.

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
- The repository moved to `SigmaJahan/defacto-eval`. The old URL redirects.
- Documentation fixes. The quickstart now describes the held-out ridge probe,
  the README states the paraphrase limitation, and the roadmap drops MinHash
  and the held-out probe, which shipped in 0.2.0.
- Python 3.10 is the minimum version.
- CI lints, type-checks, and uploads coverage.
- Report prose rewritten in plain language.

## 0.1.0 - 2026-11-29

### Added

- Initial release: leakage detection, judge reliability, reward-hacking
  detection, and governance-mapped audit reports.
