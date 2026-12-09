"""Publication-style plots for DeFacto results.

All functions import matplotlib lazily, so the NumPy-only core never requires
it. Install the optional dependency with ``pip install "defacto-eval[viz]"``.

Every function draws on an existing axis when one is passed and otherwise
creates a new figure, then returns the figure.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..leakage.text import COPY_LEVEL

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

    Axes = matplotlib.axes.Axes
    Figure = matplotlib.figure.Figure


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            'matplotlib is required for plotting; install with `pip install "defacto-eval[viz]"`'
        ) from exc
    return plt


def _fig_ax(ax, figsize):
    plt = _pyplot()
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def reliability_diagram(
    confidences: Sequence[float],
    correct: Sequence,
    n_bins: int = 10,
    ax: Axes | None = None,
    figsize: tuple = (5.0, 5.0),
) -> Figure:
    """Plot binned confidence against observed accuracy.

    Points on the diagonal are perfectly calibrated. Points below it mean the
    judge is overconfident; points above it mean it is underconfident.
    """
    from ..judge.calibration import reliability_curve

    fig, ax = _fig_ax(ax, figsize)
    rc = reliability_curve(confidences, correct, n_bins=n_bins)
    conf = np.asarray(rc["bin_confidence"])
    acc = np.asarray(rc["bin_accuracy"])
    mask = ~np.isnan(conf) & ~np.isnan(acc)
    ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1, label="Perfect calibration")
    ax.plot(conf[mask], acc[mask], "o-", lw=2, label="Judge")
    ax.fill_between(conf[mask], conf[mask], acc[mask], alpha=0.15)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    ax.set_title("Reliability diagram")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    gold: Sequence,
    judge: Sequence,
    labels: Sequence | None = None,
    normalize: bool = True,
    ax: Axes | None = None,
    figsize: tuple = (5.0, 4.5),
    cmap: str = "Blues",
) -> Figure:
    """Draw a confusion matrix of gold labels against judge predictions."""
    from ..judge.metrics import confusion_matrix

    fig, ax = _fig_ax(ax, figsize)
    cm, labels = confusion_matrix(gold, judge, labels=labels)
    display = cm.astype(float)
    if normalize:
        row_sums = display.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        display = display / row_sums
    im = ax.imshow(display, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = f"{cm[i, j]}" if not normalize else f"{cm[i, j]}\n{display[i, j]:.2f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if display[i, j] > 0.5 else "0.2",
            )
    fig.colorbar(im, ax=ax, label="Row share" if normalize else "Count")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    return fig


def risk_coverage_curve(
    confidences: Sequence[float],
    correct: Sequence,
    abstained: Sequence | None = None,
    ax: Axes | None = None,
    figsize: tuple = (5.5, 4.0),
) -> Figure:
    """Plot the error rate of answered items against the share answered."""
    from ..judge.risk_coverage import risk_coverage

    fig, ax = _fig_ax(ax, figsize)
    rc = risk_coverage(confidences, correct, abstained=abstained)
    ax.plot(rc["coverage"], rc["risk"], "o-", lw=2)
    ax.set_xlabel("Coverage (share answered)")
    ax.set_ylabel("Risk (error rate)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.set_title("Risk-coverage curve")
    fig.tight_layout()
    return fig


def reward_success_scatter(
    rewards: Sequence[float],
    successes: Sequence,
    ax: Axes | None = None,
    figsize: tuple = (5.5, 4.0),
) -> Figure:
    """Scatter reward against verifiable success, with a least-squares line."""
    fig, ax = _fig_ax(ax, figsize)
    r = np.asarray(rewards, dtype=float)
    s = np.asarray(successes, dtype=float)
    binary = np.all(np.isin(s, [0.0, 1.0]))
    x = s if not binary else s + np.random.default_rng(0).uniform(-0.03, 0.03, s.size)
    ax.scatter(x, r, alpha=0.6, s=30)
    if r.size >= 2:
        A = np.vstack([s, np.ones_like(s)]).T
        coef, *_ = np.linalg.lstsq(A, r, rcond=None)
        xs = np.linspace(s.min(), s.max(), 50)
        ax.plot(xs, coef[0] * xs + coef[1], "-", color="0.3", lw=2, label="Trend")
    ax.set_xlabel("Success (verifiable)" if binary else "Success score")
    ax.set_ylabel("Reward")
    if binary:
        ax.set_xticks([0, 1])
    ax.legend()
    ax.set_title("Reward vs success")
    fig.tight_layout()
    return fig


def reward_drift_plot(
    rewards: Sequence[float],
    steps: Sequence | None = None,
    ax: Axes | None = None,
    figsize: tuple = (5.5, 4.0),
) -> Figure:
    """Plot reward over time or steps with a trend line."""
    fig, ax = _fig_ax(ax, figsize)
    r = np.asarray(rewards, dtype=float)
    st = np.arange(r.size, dtype=float) if steps is None else np.asarray(steps, dtype=float)
    ax.plot(st, r, "o-", lw=1.5)
    if r.size >= 2:
        A = np.vstack([st, np.ones_like(st)]).T
        coef, *_ = np.linalg.lstsq(A, r, rcond=None)
        xs = np.linspace(np.min(st), np.max(st), 50)
        ax.plot(xs, coef[0] * xs + coef[1], "--", color="0.3", lw=2, label="Trend")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.legend()
    ax.set_title("Reward drift")
    fig.tight_layout()
    return fig


def containment_histogram(
    containments: Sequence[float],
    ax: Axes | None = None,
    figsize: tuple = (5.5, 4.0),
) -> Figure:
    """Histogram of the match score per test item, with the 0.5 partial-match
    level and the copy level used by the contamination finding."""
    fig, ax = _fig_ax(ax, figsize)
    vals = np.asarray(containments, dtype=float)
    ax.hist(vals, bins=30, range=(0, 1), alpha=0.7)
    for thr, color, name in ((0.5, "orange", "partial match"), (COPY_LEVEL, "red", "copy level")):
        ax.axvline(thr, color=color, linestyle="--", lw=1.5, label=f"{thr:.1f} {name}")
    ax.set_xlabel("Match score with the train split")
    ax.set_ylabel("Test items")
    ax.legend()
    ax.set_title("Benchmark contamination")
    fig.tight_layout()
    return fig


def identity_probe_bar(
    balanced_accuracy: float,
    chance: float,
    ci: tuple | None = None,
    ax: Axes | None = None,
    figsize: tuple = (4.5, 4.0),
) -> Figure:
    """Bar of probe accuracy against the chance baseline, with a CI when given."""
    fig, ax = _fig_ax(ax, figsize)
    yerr = None
    if ci is not None:
        lo, hi = ci
        yerr = [[max(0.0, balanced_accuracy - lo)], [max(0.0, hi - balanced_accuracy)]]
    ax.bar(["Probe"], [balanced_accuracy], yerr=yerr, capsize=8, color="0.5")
    ax.axhline(chance, color="red", linestyle="--", lw=2, label=f"Chance (1/K = {chance:.3f})")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Group-identity probe")
    fig.tight_layout()
    return fig


def bootstrap_histogram(
    samples: Sequence[float],
    estimate: float,
    ci: tuple | None = None,
    ax: Axes | None = None,
    figsize: tuple = (5.5, 4.0),
) -> Figure:
    """Histogram of bootstrap replicates with the estimate and CI marked."""
    fig, ax = _fig_ax(ax, figsize)
    vals = np.asarray(samples, dtype=float)
    ax.hist(vals, bins=40, alpha=0.7)
    ax.axvline(estimate, color="black", lw=2, label="Estimate")
    if ci is not None:
        lo, hi = ci
        ax.axvline(lo, color="red", linestyle="--", lw=1.5, label="CI lower")
        ax.axvline(hi, color="red", linestyle="--", lw=1.5, label="CI upper")
    ax.set_xlabel("Bootstrap estimate")
    ax.set_ylabel("Replicates")
    ax.legend()
    ax.set_title("Bootstrap distribution")
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str, dpi: int = 150) -> str:
    """Save a figure to a file and return the path."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def judge_dashboard(
    gold: Sequence,
    judge: Sequence,
    confidence: Sequence[float] | None = None,
    figsize: tuple = (13.0, 4.0),
) -> Figure:
    """Composite figure: confusion matrix, reliability diagram, risk-coverage.

    The confusion matrix is always drawn. The other two panels appear when
    ``confidence`` is supplied.
    """
    plt = _pyplot()
    from ..judge.calibration import reliability_curve
    from ..judge.metrics import confusion_matrix as build_cm
    from ..judge.risk_coverage import risk_coverage

    has_conf = confidence is not None
    n_panels = 3 if has_conf else 1
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    cm, labels = build_cm(gold, judge)
    disp = cm.astype(float)
    row_sums = disp.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    disp = disp / row_sums

    ax = axes[0]
    im = ax.imshow(disp, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if disp[i, j] > 0.5 else "0.2",
            )
    fig.colorbar(im, ax=ax, label="Row share")
    ax.set_title("Confusion matrix")

    if has_conf:
        conf = np.asarray(confidence, dtype=float)
        answered = np.array([j is not None for j in judge])
        conf_ans = conf[answered]
        correct = np.array([g == j for g, j in zip(gold, judge, strict=False)])[answered]

        ax = axes[1]
        rc = reliability_curve(conf_ans, correct)
        c = np.asarray(rc["bin_confidence"])
        a = np.asarray(rc["bin_accuracy"])
        mask = ~np.isnan(c) & ~np.isnan(a)
        ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1)
        ax.plot(c[mask], a[mask], "o-", lw=2)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Reliability diagram")

        ax = axes[2]
        rcv = risk_coverage(conf_ans, correct)
        ax.plot(rcv["coverage"], rcv["risk"], "o-", lw=2)
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Risk")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title("Risk-coverage curve")

    fig.tight_layout()
    return fig
