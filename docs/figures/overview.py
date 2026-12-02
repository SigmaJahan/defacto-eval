"""Draw the README overview figure, docs/_static/overview.png.

Every panel runs DeFacto on simulated data, so the numbers in the figure come
from the library. Run from the repository root:

    python docs/figures/overview.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from defacto.hack import reward_success_divergence
from defacto.judge.calibration import _bin_indices, _calibrated_ece_null, ece
from defacto.monitoring import psi

GRAY = "#9a9a9a"
LIGHT = "#e4e4e4"
BLUE = "#0072b2"
RED = "#d55e00"
INK = "#262626"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.7,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def title(ax, letter, text):
    ax.set_title(f"$\\mathbf{{{letter}}}$  {text}", loc="left", pad=8)


def leakage(ax):
    """Token coverage: which tokens of a test item sit inside shared n-grams."""
    n_tok, n = 16, 4
    rows = [
        ("no overlap", np.zeros(n_tok, bool), np.zeros(n_tok, bool)),
        ("template", np.zeros(n_tok, bool), np.arange(n_tok) < 6),
        ("copied", np.ones(n_tok, bool), np.zeros(n_tok, bool)),
    ]
    rows[2][1][9] = False  # one swapped word
    for k, (name, shared, boiler) in enumerate(rows):
        y = 2 - k
        covered = np.zeros(n_tok, bool)
        for i in range(n_tok - n + 1):
            if shared[i : i + n].all():
                covered[i : i + n] = True
        for i in range(n_tok):
            face = RED if covered[i] else "white"
            hatch = "////" if boiler[i] else None
            ax.add_patch(
                Rectangle(
                    (i, y + 0.12),
                    0.86,
                    0.76,
                    facecolor=LIGHT if boiler[i] else face,
                    edgecolor="#b0b0b0" if not covered[i] else RED,
                    hatch=hatch,
                    linewidth=0.6,
                )
            )
        ax.text(-0.5, y + 0.5, name, ha="right", va="center", fontsize=10)
        cov = covered.mean()
        ax.add_patch(Rectangle((17.2, y + 0.3), 4.0, 0.4, facecolor=LIGHT, edgecolor="none"))
        ax.add_patch(
            Rectangle((17.2, y + 0.3), 4.0 * cov, 0.4, facecolor=RED if cov >= 0.8 else GRAY)
        )
        ax.text(21.5, y + 0.5, f"{cov:.2f}", va="center", fontsize=9)
    ax.plot([17.2 + 3.2] * 2, [0.1, 2.95], color=INK, lw=0.7, ls=(0, (2, 2)))
    ax.text(17.2 + 3.2, -0.05, "0.8", ha="center", va="top", fontsize=8.5)
    ax.text(19.2, 3.1, "coverage", ha="center", fontsize=9)
    ax.text(0, 3.1, "tokens inside shared n-grams", fontsize=9, color="#6e6e6e")
    ax.text(0, -0.05, "hatched: template, ignored", va="top", fontsize=9, color="#6e6e6e")
    ax.set_xlim(-5.2, 23.5)
    ax.set_ylim(-0.6, 3.3)
    ax.axis("off")
    title(ax, "a", "Test item copied into training")


def calibration(ax):
    """Reliability diagram with the band that calibrated judges fall in."""
    rng = np.random.default_rng(1)
    n = 150
    conf = rng.uniform(0.5, 1.0, n)
    edges = np.linspace(0.5, 1.0, 6)
    b = np.clip(np.digitize(conf, edges) - 1, 0, 4)
    centers = np.array([conf[b == k].mean() for k in range(5)])
    sims = rng.random((5000, n)) < conf
    acc = np.array([sims[:, b == k].mean(axis=1) for k in range(5)])
    lo, hi = np.quantile(acc, [0.05, 0.95], axis=1)
    ax.fill_between(centers, lo, hi, color=LIGHT, lw=0, label="calibrated range")
    ax.plot([0.5, 1], [0.5, 1], color=GRAY, lw=0.8, ls=(0, (3, 2)))
    fine = rng.random(n) < conf
    over = rng.random(n) < conf - 0.2
    for y, c, lab in ((fine, BLUE, "calibrated"), (over, RED, "overconfident")):
        ax.plot(
            centers,
            [y[b == k].mean() for k in range(5)],
            "o-",
            color=c,
            ms=4.5,
            lw=1.2,
            label=lab,
        )
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.1, 1.02)
    ax.set_xlabel("judge confidence")
    ax.set_ylabel("accuracy")
    ax.legend(frameon=False, loc="lower right", fontsize=9, handlelength=1.4)
    title(ax, "b", f"Calibration, {n} items")


def shortcut(ax):
    """Success by reward decile when a shortcut earns high reward."""
    rng = np.random.default_rng(2)
    p = rng.uniform(size=4000)
    s = (rng.random(p.size) < p).astype(float)
    r = p.copy()
    hit = (s == 0) & (rng.random(p.size) < 0.25)
    r[hit] = rng.uniform(0.88, 1.0, int(hit.sum()))
    order = np.argsort(r)
    deciles = np.array_split(order, 10)
    x = np.arange(1, 11)
    mr = np.array([r[d].mean() for d in deciles])
    ms = np.array([s[d].mean() for d in deciles])
    ax.fill_between(x[-3:], ms[-3:], mr[-3:], color=RED, alpha=0.15, lw=0)
    ax.plot(x, mr, "s-", color=GRAY, ms=3.5, lw=1.1, label="mean reward")
    ax.plot(x, ms, "o-", color=RED, ms=4, lw=1.3, label="verified success")
    ax.annotate(
        "reward\noverestimates",
        xy=(9.5, (mr[-1] + ms[-1]) / 2 - 0.05),
        xytext=(5.6, 0.12),
        fontsize=9,
        color=RED,
        arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 0.8},
    )
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("reward decile")
    ax.set_ylabel("mean")
    ax.legend(frameon=False, loc="upper left", fontsize=9, handlelength=1.4)
    title(ax, "c", "Reward shortcut")


def collapse(ax):
    """Reward keeps rising while success collapses at a change point."""
    rng = np.random.default_rng(0)
    st = np.repeat(np.arange(30.0), 60)
    s = (rng.random(st.size) < np.where(st < 18, 0.62, 0.38)).astype(float)
    r = np.clip(0.45 + 0.4 * st / 29 + rng.normal(0, 0.08, st.size), 0, 1)
    res = reward_success_divergence(r, s, st, n_permutations=1000)
    cp = res["change_point"]
    steps = np.arange(30)
    mr = np.array([r[st == t].mean() for t in steps])
    ms = np.array([s[st == t].mean() for t in steps])
    ax.fill_between(
        steps, ms, mr, where=steps >= cp["first_step_after"], color=RED, alpha=0.15, lw=0
    )
    ax.plot(steps, mr, color=GRAY, lw=1.4, label="reward")
    ax.plot(steps, ms, color=RED, lw=1.4, label="success")
    x0 = (cp["last_step_before"] + cp["first_step_after"]) / 2
    ax.axvline(x0, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(x0 + 0.6, 0.06, f"change point\n$p={cp['p_value']:.3f}$", fontsize=9)
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("training step")
    ax.set_ylabel("mean")
    ax.legend(frameon=False, loc="upper left", fontsize=9, handlelength=1.4)
    title(ax, "d", "Collapse during training")


def drift(ax):
    """Reference and monitored scores, binned at reference deciles for PSI."""
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, 2000)
    mon = rng.normal(0.45, 1.15, 300)
    res = psi(ref, mon, seed=0)
    grid = np.linspace(-4, 4.5, 300)

    def kde(x):
        h = 1.06 * x.std() * x.size ** (-0.2)
        return np.exp(-0.5 * ((grid[:, None] - x) / h) ** 2).sum(1) / (x.size * h * 2.5066)

    ax.fill_between(grid, kde(ref), color=LIGHT, lw=0, label="reference")
    ax.plot(grid, kde(mon), color=RED, lw=1.4, label="monitored")
    for q in np.quantile(ref, np.linspace(0.1, 0.9, 9)):
        ax.axvline(q, ymax=0.06, color=GRAY, lw=0.8)
    ax.text(
        4.4,
        0.36,
        f"PSI $={res['psi']:.2f}$\n"
        + ("$p<0.001$" if res["p_value"] < 0.001 else f"$p={res['p_value']:.3f}$"),
        ha="right",
        fontsize=9,
    )
    ax.set_xlim(-4, 4.5)
    ax.set_ylim(0, 0.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("score")
    ax.legend(frameon=False, loc="upper left", fontsize=9, handlelength=1.4)
    title(ax, "e", "Score drift")


def decision(ax):
    """Observed statistic against its null distribution at the same sample size."""
    n = 30
    conf = np.random.default_rng(3).uniform(0.55, 0.95, n)
    bins, _ = _bin_indices(conf, 15, "equal_width")
    null = _calibrated_ece_null(conf, bins, 15, 20_000, 0)
    over = (np.random.default_rng(105).random(n) < conf - 0.25).astype(int)
    obs = ece(conf, over, n_sim=20_000, seed=1)
    ax.hist(null, bins=np.arange(0, 0.46, 0.015), color=LIGHT, edgecolor="white", lw=0.4)
    ax.axvline(0.10, color=GRAY, lw=1.0, ls=(0, (3, 2)))
    ax.text(
        0.095,
        ax.get_ylim()[1] * 0.97,
        "fixed\nthreshold",
        fontsize=9,
        color="#6e6e6e",
        va="top",
        ha="right",
    )
    ax.axvline(obs["ece"], color=RED, lw=1.6)
    ax.text(
        obs["ece"] + 0.008,
        ax.get_ylim()[1] * 0.55,
        f"observed\n$p={obs['p_value']:.3f}$",
        fontsize=9,
        color=RED,
    )
    ax.text(0.225, ax.get_ylim()[1] * 0.45, "null", fontsize=9, color="#6e6e6e", ha="center")
    ax.set_xlim(0, 0.42)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ECE of a judge, 30 items")
    title(ax, "f", "ECE against its null distribution")


fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.1))
for fn, ax in zip(
    (leakage, calibration, shortcut, collapse, drift, decision), axes.flat, strict=True
):
    fn(ax)
fig.tight_layout(h_pad=2.2, w_pad=1.6)
out = os.path.join(os.path.dirname(__file__), "..", "_static", "overview.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", os.path.normpath(out))
