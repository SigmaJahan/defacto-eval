# Contributing to DeFacto

Thanks for your interest. Contributions that add a tested diagnostic or improve
the documentation are welcome.

## Ground rules

1. Correctness before cleverness. Implement every statistic from its definition
   and test it against a hand-computed value. No threshold without a documented
   basis.
2. Stay NumPy-only in the core. Do not add SciPy, pandas, or scikit-learn as
   hard dependencies. Plotting and DataFrame export are optional extras.
3. Reproducibility. Any stochastic routine accepts a `seed` and documents its
   default.
4. No silent failures. Raise `InputError` (a `ValueError`) on malformed input instead of
   returning a quietly wrong number.

## Development

```bash
pip install -e ".[all,dev]"
pytest                # run the tests
ruff check .          # lint
ruff format .         # format
mypy                  # static type analysis
pytest --cov=defacto  # tests with coverage
```

## Adding a diagnostic

1. Implement it as a pure function in the right module (`judge/`, `leakage/`,
   `hack/`, or `monitoring/`).
2. Add a finding builder in `report/build.py` and a governance mapping entry in
   `report/governance.py`.
3. Add tests with a hand-computed expected value.
4. Wire it into the CLI if it should be a top-level command.
5. Add a plot in `viz/` if the diagnostic has a natural picture.

## Figures

The README figures are scripts in `docs/figures/`. Regenerate them from the
repository root with `python docs/figures/readme_figures.py` and
`python docs/figures/study_design.py`. `python examples/plot_gallery.py` draws
the judge dashboard and the reward scatter into `docs/_static/`.

## Governance mappings

Framework references are plain-language guidance at the function, principle, or
article level. They are not legal advice. Keep them accurate and conservative. When in
doubt, reference the framework at a coarser granularity rather than inventing a
specific clause number.

## Code style

Follow PEP 8 and keep functions short with complete docstrings. Ruff and mypy
are configured in `pyproject.toml` and run in CI.
