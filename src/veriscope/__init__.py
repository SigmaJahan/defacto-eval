"""VeriScope: evaluation-integrity and verifier-audit toolkit for LLM systems.

VeriScope answers one question for people who build, validate, or govern LLM
systems: *is this evaluation result actually true?* It detects data leakage and
benchmark contamination, measures how trustworthy an LLM judge or reward model
is (agreement, calibration, risk-coverage, abstention), flags reward hacking,
and renders an audit report mapped to common AI-governance frameworks.

The core is a single hard dependency (NumPy) so it runs anywhere on CPU and
every number it reports is reproducible and auditable.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
