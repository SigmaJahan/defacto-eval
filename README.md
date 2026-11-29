# VeriScope

**Evaluation-integrity and verifier-audit toolkit for LLM systems.**

VeriScope answers one question for anyone who builds, validates, or governs
LLM systems: **_is this evaluation result actually true?_**

It detects benchmark contamination and data leakage, measures how trustworthy an
LLM judge or reward model is, flags reward hacking, and renders an audit report
mapped to the AI-governance frameworks you already have to answer to
(NIST AI RMF, OSFI E-23, the EU AI Act).

> **Why it exists.** A model can look great on a benchmark that leaked into its
> training data. A judge can agree with itself but not with humans. A reward
> model can be gamed into praising answers that fail the actual task. These are
> *silent failures*: fluent, well-scored results that are nonetheless wrong.
> VeriScope is a set of rigorous, dependency-light checks that make those
> failures measurable — because you cannot govern a risk you cannot see.

---

## The three questions VeriScope answers

| Question | Module | What it computes |
|---|---|---|
| Did the test data leak into training? | `veriscope.leakage` | n-gram containment, near-duplicates, and a **group-identity probe** (balanced accuracy vs `1/K` chance, with a permutation test and cluster-bootstrap CI) |
| Is the LLM judge / reward model trustworthy? | `veriscope.judge` | Cohen's & Fleiss' kappa (with cluster-bootstrap CI), weighted kappa, confidence calibration (ECE/MCE), risk-coverage, confident-error audit, abstention, subgroup bias |
| Is the reward being gamed? | `veriscope.hack` | reward-vs-verifiable-success correlation, reward gap, reward-over-time drift, and a hacking verdict |
| What does this mean for my risk framework? | `veriscope.report` | a Markdown/JSON audit report with findings mapped to NIST AI RMF, OSFI E-23, and the EU AI Act |

## Why the numbers are trustworthy

- **One hard dependency** — NumPy only. Everything else (normal quantiles, ranks,
  kappa, bootstrap, permutation) is implemented in `veriscope._stats` on NumPy
  plus the Python standard library, so installs are trivial and results are
  auditable.
- **Cluster bootstrap** with bias-corrected-and-accelerated (BCa), percentile,
  or basic intervals — the correct interval for grouped data (multiple items per
  prompt family, program, or annotator).
- **Exact permutation p-values** (`(1 + count) / (n_permutations + 1)`, never an
  artificial `0.0`).
- **Reproducible** — every stochastic routine takes a `seed`.

The methods generalize a published line of research on *evaluation validity*:
within-program evaluation leaking program identity (predictable at 0.62 vs 0.026
chance), silent vs. detectable failures, and "confident errors that pass the
checks" — packaged here as reusable tooling rather than a paper artifact.

---

## Install

```bash
pip install veriscope
```

From source:

```bash
git clone https://github.com/SigmaJahan/veriscope.git
cd veriscope
pip install -e ".[dev]"
```

Python ≥ 3.9. The only runtime dependency is `numpy`.

## Quickstart

### CLI

```bash
# 1. Audit an LLM judge against gold labels
veriscope judge judge_records.json --output report.md

# 2. Check a benchmark's test set for train contamination
veriscope contamination --train train.txt --test test.txt --n 13

# 3. Probe whether text leaks which group/split it came from
veriscope probe --texts items.txt --groups groups.txt

# 4. Detect reward hacking against verifiable task success
veriscope hack reward_records.json --output report.md

# 5. Re-render any findings JSON
veriscope report findings.json --format markdown
```

All commands accept `--format json` for machine-readable output.

### Python

```python
from veriscope.judge import analyze_judge
from veriscope.leakage import ngram_containment, identity_probe
from veriscope.hack import detect_hacking
from veriscope.report import build_report, judge_findings, render_markdown

# Judge reliability
gold = ["yes", "yes", "no", "no"]
judge = ["yes", "yes", "yes", None]          # None = abstain
confidence = [0.9, 0.85, 0.88, 0.5]
result = analyze_judge(gold, judge, confidence=confidence)
print(result["agreement"]["kappa"])           # Cohen's kappa
print(result["confident_errors"])             # confident-but-wrong answers

# Contamination
cont = ngram_containment(train_texts, test_texts, n=13)
print(cont["summary"]["n_containment_ge_0_8"])

# Group-identity leakage probe (generalizes the 0.62-vs-0.026 diagnostic)
probe = identity_probe(texts=texts, groups=groups)
print(probe["balanced_accuracy"], probe["chance"], probe["p_value"])

# Reward hacking
hack = detect_hacking(rewards, successes, steps=steps)
print(hack["verdict"])

# Audit report
report = build_report("my-judge-v1", judge_findings(result))
print(render_markdown(report))
```

See [`examples/quickstart.py`](examples/quickstart.py) and
[`docs/quickstart.md`](docs/quickstart.md) for input formats.

---

## Input formats

**Judge / reward records** — a JSON array of objects, or a dict of parallel
columns:

```json
[
  {"gold": "yes", "judge": "yes", "confidence": 0.9, "group": "g1", "cluster": 0},
  {"gold": "no",  "judge": null, "confidence": 0.5, "group": "g2", "cluster": 1}
]
```

- `gold` — ground-truth label (required).
- `judge` — predicted label; `null` marks an **abstention** (required).
- `confidence` — optional, in `[0, 1]`; enables calibration and risk-coverage.
- `group` — optional subgroup for bias/parity breakdown.
- `cluster` — optional cluster id for cluster-bootstrap CIs.

**Texts** — a JSON array of strings or a plain text file with one item per line.

**Reward records**:

```json
[
  {"reward": 0.95, "success": 0, "step": 1},
  {"reward": 0.20, "success": 1, "step": 2}
]
```

---

## How to read a report

Each finding carries a severity (`INFO`/`LOW`/`MEDIUM`/`HIGH`), a one-line
summary, the headline metrics, and governance references. A few rules of thumb:

- **Kappa** < 0.4 means agreement is weak and not explained by chance; > 0.8 is
  strong. The CI tells you how much to trust that number given your sample.
- **ECE** > 0.1 means the judge's confidence is meaningfully miscalibrated — a
  classic silent-failure signal.
- **Confident errors** ("confident errors that pass the checks") are the
  residual risk: wrong answers the judge was sure about. This is the number a
  model-validation team will ask about.
- **Abstention** that is too high trades away coverage; too low trades away
  safety. The report shows both.
- **Group-identity probe** balanced accuracy far above `1/K` (with a small
  p-value) means the text itself leaks which split or dataset it came from — a
  leakage red flag.

---

## Project layout

```
src/veriscope/
├── _stats.py            # bootstrap, permutation, correlation, ranks (NumPy-only)
├── judge/               # agreement, calibration, risk-coverage, abstention
├── leakage/             # n-gram contamination, near-duplicates, identity probe
├── hack/                # reward-hacking and drift
├── report/              # findings builders, governance mapping, Markdown/JSON
├── io.py                # JSON / newline-delimited loading
└── cli.py               # command-line interface
```

## Roadmap

- Optional **verifier fine-tuning** recipe (SFT → DPO on a small open model)
  that VeriScope can audit end-to-end, closing the post-training loop.
- MinHash for near-duplicate detection on very large corpora.
- Held-out variant of the identity probe for explicit train/test leakage checks.
- More governance frameworks (ISO/IEC 42001, Singapore FEAT, Canada's AIDA) and
  schema-validated findings.

## Contributing

Contributions are welcome — especially new checks, additional governance
mappings, and real-world case studies. See
[`CONTRIBUTING.md`](CONTRIBUTING.md). Run the tests with:

```bash
pytest
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
