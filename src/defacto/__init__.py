"""DeFacto: evaluation-integrity and verifier-audit toolkit for LLM systems.

DeFacto answers one question for people who build, validate, or govern LLM
systems: is this evaluation result actually true? It detects data leakage and
benchmark contamination, measures how trustworthy an LLM judge or reward model
is, flags reward hacking, tracks distribution drift, and renders an audit report
mapped to common AI-governance frameworks.

The core has one hard dependency (NumPy) so it runs anywhere on CPU. Plotting
and DataFrame export are optional extras.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .hack import detect_hacking
from .judge import analyze_judge, classification_report, cohen_kappa, fleiss_kappa
from .leakage import contamination_test, identity_probe, near_duplicates, ngram_containment
from .monitoring import distribution_drift, ks_two_sample, psi
from .report import build_report, render_markdown, to_json

__all__ = [
    "__version__",
    "analyze_judge",
    "cohen_kappa",
    "fleiss_kappa",
    "classification_report",
    "ngram_containment",
    "contamination_test",
    "near_duplicates",
    "identity_probe",
    "detect_hacking",
    "psi",
    "ks_two_sample",
    "distribution_drift",
    "build_report",
    "render_markdown",
    "to_json",
]
