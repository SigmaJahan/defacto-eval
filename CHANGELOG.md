# Changelog

Notable changes to DeFacto, newest first. Versioning follows Semantic
Versioning.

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

- Python 3.10 is the minimum version.
- CI lints, type-checks, and uploads coverage.
- Report prose rewritten in plain language.

## 0.1.0 - 2026-11-29

### Added

- Initial release: leakage detection, judge reliability, reward-hacking
  detection, and governance-mapped audit reports.
