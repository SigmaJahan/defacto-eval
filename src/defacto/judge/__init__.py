"""Judge and reward-model reliability analysis.

The single entry point is :func:`analyze_judge`, which bundles agreement,
calibration, risk-coverage and abstention into one auditable result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .agreement import agreement, cohen_kappa, fleiss_kappa
from .calibration import ece, reliability_curve
from .metrics import classification_report, confusion_matrix
from .risk_coverage import abstention_summary, confident_errors, risk_coverage

__all__ = [
    "analyze_judge",
    "cohen_kappa",
    "fleiss_kappa",
    "agreement",
    "ece",
    "reliability_curve",
    "risk_coverage",
    "confident_errors",
    "abstention_summary",
    "classification_report",
    "confusion_matrix",
]


def _subgroup_bias(gold, judge, groups) -> dict:
    """Per-group accuracy and kappa, plus the maximum between-group gap."""
    from collections import defaultdict

    by: dict = defaultdict(lambda: {"g": [], "j": []})
    for g, j, grp in zip(gold, judge, groups, strict=False):
        by[grp]["g"].append(g)
        by[grp]["j"].append(j)
    rows = {}
    for grp, d in sorted(by.items(), key=lambda kv: str(kv[0])):
        g = d["g"]
        j = d["j"]
        acc = sum(
            1 for a, b in zip(g, j, strict=False) if a is not None and b is not None and a == b
        ) / max(sum(1 for a, b in zip(g, j, strict=False) if a is not None and b is not None), 1)
        rows[str(grp)] = {
            "n": len(g),
            "accuracy": acc,
            "kappa": cohen_kappa(g, j),
        }
    accs = [r["accuracy"] for r in rows.values()]
    gap = (max(accs) - min(accs)) if accs else float("nan")
    return {"per_group": rows, "max_accuracy_gap": gap}


def analyze_judge(
    gold: Sequence,
    judge: Sequence,
    confidence: Sequence[float] | None = None,
    groups: Sequence | None = None,
    clusters: Sequence | None = None,
    labels: Sequence | None = None,
    ci: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 0,
    confident_threshold: float = 0.8,
) -> dict:
    """Full reliability analysis of an LLM judge (or reward model) vs gold labels.

    Parameters
    ----------
    gold:
        Ground-truth labels.
    judge:
        Judge's predictions; ``None`` marks an abstention.
    confidence:
        Optional judge confidence in ``[0, 1]`` per row. Enables calibration and
        risk-coverage sections.
    groups:
        Optional subgroup ids (one per row) for a bias/parity breakdown.
    clusters:
        Optional cluster ids (one per row) for cluster-bootstrap confidence
        intervals on kappa.
    labels:
        Category labels, inferred when omitted.
    ci:
        Compute a bootstrap CI on kappa.
    n_bootstrap, seed:
        Bootstrap parameters.
    confident_threshold:
        Confidence above which an answer is "confident" for the
        confident-error audit.

    Returns
    -------
    dict
        A JSON-serializable result with ``agreement``, ``calibration``,
        ``risk_coverage``, ``abstention``, ``confident_errors`` and (when
        ``groups`` is given) ``subgroup_bias`` sections.
    """
    gold = list(gold)
    judge = list(judge)
    if len(gold) != len(judge):
        raise ValueError("gold and judge must have equal length")
    if confidence is not None:
        confidence = list(confidence)
        if len(confidence) != len(gold):
            raise ValueError("confidence must have the same length as gold/judge")
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(gold):
            raise ValueError("groups must have the same length as gold/judge")
    if clusters is not None:
        clusters = list(clusters)
        if len(clusters) != len(gold):
            raise ValueError("clusters must have the same length as gold/judge")

    result: dict = {
        "agreement": agreement(
            gold,
            judge,
            labels=labels,
            clusters=clusters,
            ci=ci,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "abstention": abstention_summary(gold, judge),
        "classification": classification_report(gold, judge, labels=labels),
    }

    # Confidence-based metrics are computed over answered items only.
    if confidence is not None:
        conf_arr = np.asarray(confidence, dtype=float)
        answered_mask = np.array([j is not None for j in judge], dtype=bool)
        conf_ans = conf_arr[answered_mask]
        correct_ans = np.array([g == j for g, j in zip(gold, judge, strict=False)])[answered_mask]
        result["calibration"] = ece(conf_ans, correct_ans)
        result["calibration"]["reliability_curve"] = reliability_curve(conf_ans, correct_ans)
        result["risk_coverage"] = risk_coverage(conf_ans, correct_ans)
        result["confident_errors"] = confident_errors(
            conf_ans, correct_ans, threshold=confident_threshold
        )

    if groups is not None:
        result["subgroup_bias"] = _subgroup_bias(gold, judge, groups)

    return result
