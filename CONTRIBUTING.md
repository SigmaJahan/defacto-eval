# Contributing to VeriScope

Thanks for your interest. VeriScope is a small, focused toolkit; contributions
that add a rigorous, well-tested check or improve the documentation are very
welcome.

## Ground rules

1. **Correctness over cleverness.** Every statistic must be implemented from its
   definition and tested against a hand-computed value. No "looks reasonable"
   thresholds without a documented basis.
2. **Stay NumPy-only.** Do not add SciPy, pandas, or scikit-learn as hard
   dependencies. The single-dependency guarantee is a feature, not an accident.
3. **Reproducibility.** Any stochastic routine must accept a `seed` and document
   its default.
4. **No silent failures.** Raise `ValueError` on malformed input rather than
   returning a quietly wrong number.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Adding a check

1. Implement it as a pure function in the right module (`judge/`, `leakage/`,
   or `hack/`).
2. Add a finding builder in `report/build.py` and a governance mapping entry in
   `report/governance.py`.
3. Add tests with a hand-computed expected value.
4. Wire it into the CLI if it should be a top-level command.

## Governance mappings

Framework references are plain-language guidance at the function / principle /
article level, not legal advice. Keep them accurate and conservative; when in
doubt, reference the framework at a coarser granularity rather than inventing a
specific clause number.

## Code style

Follow [PEP 8](https://peps.python.org/pep-0008/). No external formatter is
required; keep functions short and docstrings complete.
