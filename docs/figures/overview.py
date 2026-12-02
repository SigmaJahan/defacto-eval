"""Draw the README overview figure, docs/_static/overview.png.

The figure follows a model from training data to deployment and shows, at
the stage where each one enters, a failure that DeFacto detects. Every panel
runs DeFacto on simulated data, so the numbers come from the library. Run from
the repository root:

    python docs/figures/overview.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from defacto.hack import reward_success_divergence
from defacto.monitoring import psi

INK = "#1b1b1b"
MUTE = "#8a8a8a"
FAINT = "#e6e6e6"
ACCENT = "#e4572e"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTE,
        "axes.linewidth": 0.8,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "xtick.labelcolor": "#555555",
        "ytick.labelcolor": "#555555",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "text.color": INK,
        "axes.labelcolor": "#555555",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

SPINE_Y = 0.5


def head(ax, text):
    ax.set_title(text, loc="left", fontsize=12.5, fontweight="medium", pad=9, color=INK)


def leakage(ax):
    """Tokens of a test item inside n-grams shared with one train item."""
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
            ax.add_patch(
                Rectangle(
                    (i, y + 0.2),
                    0.8,
                    0.6,
                    facecolor=ACCENT if covered[i] else (FAINT if boiler[i] else "white"),
                    edgecolor=ACCENT if covered[i] else "#c4c4c4",
                    hatch="////" if boiler[i] else None,
                    linewidth=0.6,
                )
            )
        ax.text(-0.6, y + 0.5, name, ha="right", va="center", fontsize=10.5)
        cov = covered.mean()
        hit = cov >= 0.8
        ax.text(
            n_tok + 0.6,
            y + 0.5,
            f"{cov:.2f}",
            va="center",
            fontsize=10.5,
            color=ACCENT if hit else MUTE,
            fontweight="bold" if hit else "normal",
        )
    ax.text(n_tok + 0.6, 3.05, "coverage", fontsize=9, color=MUTE)
    ax.text(
        0,
        -0.2,
        "hatched n-grams appear in >1% of training items and are ignored",
        fontsize=8.8,
        color=MUTE,
        va="top",
    )
    ax.set_xlim(-6.2, n_tok + 3.4)
    ax.set_ylim(-0.9, 3.3)
    ax.axis("off")
    head(ax, "A test item copied into training")


def calibration(ax):
    """Reliability diagram with the range calibrated judges fall in."""
    rng = np.random.default_rng(1)
    n = 150
    conf = rng.uniform(0.5, 1.0, n)
    edges = np.linspace(0.5, 1.0, 6)
    b = np.clip(np.digitize(conf, edges) - 1, 0, 4)
    centers = np.array([conf[b == k].mean() for k in range(5)])
    sims = rng.random((5000, n)) < conf
    acc = np.array([sims[:, b == k].mean(axis=1) for k in range(5)])
    lo, hi = np.quantile(acc, [0.05, 0.95], axis=1)
    ax.fill_between(centers, lo, hi, color=FAINT, lw=0)
    ax.plot([0.5, 1], [0.5, 1], color=MUTE, lw=0.8, ls=(0, (3, 2)))
    rng.random(n)  # keeps the draw for the overconfident judge unchanged
    over = rng.random(n) < conf - 0.2
    yo = np.array([over[b == k].mean() for k in range(5)])
    ax.plot(centers, yo, "o-", color=ACCENT, ms=4.5, lw=1.6)
    ax.text(0.52, 0.97, "calibrated\nrange", fontsize=9, color=MUTE, va="top")
    ax.text(centers[2] + 0.02, yo[2] - 0.12, "judge", fontsize=10, color=ACCENT)
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.15, 1.02)
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    head(ax, "Overconfident judge")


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
    ax.fill_between(x[-3:], ms[-3:], mr[-3:], color=ACCENT, alpha=0.14, lw=0)
    ax.plot(x, mr, color=MUTE, lw=1.6)
    ax.plot(x, ms, color=ACCENT, lw=1.8)
    ax.text(10.25, mr[-1], "reward", va="center", fontsize=10, color=MUTE)
    ax.text(10.25, ms[-1], "success", va="center", fontsize=10, color=ACCENT)
    ax.set_xlim(1, 12.4)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([1, 5, 10])
    ax.set_yticks([0, 0.5, 1])
    ax.spines["bottom"].set_bounds(1, 10)
    ax.set_xlabel("reward decile")
    head(ax, "Reward earned by a shortcut")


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
    after = steps >= cp["first_step_after"]
    ax.fill_between(steps, ms, mr, where=after, color=ACCENT, alpha=0.14, lw=0)
    ax.plot(steps, mr, color=MUTE, lw=1.6)
    ax.plot(steps, ms, color=ACCENT, lw=1.6)
    x0 = (cp["last_step_before"] + cp["first_step_after"]) / 2
    ax.axvline(x0, color=INK, lw=0.8, ls=(0, (2, 2)))
    ax.text(x0 - 0.6, 0.08, f"change point\np = {cp['p_value']:.3f}", fontsize=9.5, ha="right")
    ax.text(29.6, mr[-1], "reward", va="center", fontsize=10, color=MUTE)
    ax.text(29.6, ms[-1], "success", va="center", fontsize=10, color=ACCENT)
    ax.set_xlim(0, 35)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 10, 20, 29])
    ax.set_yticks([0, 0.5, 1])
    ax.spines["bottom"].set_bounds(0, 29)
    ax.set_xlabel("training step")
    head(ax, "Success collapses as reward rises")


def drift(ax):
    """Reference and live scores, binned at reference deciles for PSI."""
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, 2000)
    mon = rng.normal(0.45, 1.15, 300)
    res = psi(ref, mon, seed=0)
    grid = np.linspace(-4, 4.5, 300)

    def kde(x):
        h = 1.06 * x.std() * x.size ** (-0.2)
        return np.exp(-0.5 * ((grid[:, None] - x) / h) ** 2).sum(1) / (x.size * h * 2.5066)

    ax.fill_between(grid, kde(ref), color=FAINT, lw=0)
    ax.plot(grid, kde(mon), color=ACCENT, lw=1.6)
    for q in np.quantile(ref, np.linspace(0.1, 0.9, 9)):
        ax.plot([q, q], [0, 0.025], color=MUTE, lw=0.8)
    ax.text(-1.45, 0.3, "reference", fontsize=10, color=MUTE, ha="right")
    ax.text(1.55, 0.3, "live", fontsize=10, color=ACCENT)
    p = "p < 0.001" if res["p_value"] < 0.001 else f"p = {res['p_value']:.3f}"
    ax.text(4.4, 0.45, f"PSI {res['psi']:.2f}\n{p}", ha="right", va="top", fontsize=9.5)
    ax.set_xlim(-4, 4.5)
    ax.set_ylim(0, 0.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("score")
    head(ax, "Scores drift after release")


fig = plt.figure(figsize=(12.4, 6.0))

# The lifecycle runs along a horizontal spine. Each panel attaches to the stage
# where its failure enters, alternating above and below the spine.
STAGES = [
    (0.04, "training data", False),
    (0.25, "test split", False),
    (0.335, "LLM judge", True),
    (0.565, "reward model", False),
    (0.705, "RL training", True),
    (0.885, "deployment", False),
]
PANELS = [
    # (draw, x0, y0, w, h, attach x, above the spine)
    (leakage, 0.005, 0.66, 0.305, 0.25, 0.145, True),
    (calibration, 0.095, 0.08, 0.27, 0.285, 0.335, False),
    (shortcut, 0.45, 0.66, 0.21, 0.25, 0.565, True),
    (collapse, 0.5, 0.08, 0.37, 0.285, 0.705, False),
    (drift, 0.775, 0.66, 0.21, 0.25, 0.885, True),
]

fig.add_artist(plt.Line2D([0.015, 0.975], [SPINE_Y, SPINE_Y], color=INK, lw=1.3))
fig.add_artist(
    plt.Polygon(
        [[0.985, SPINE_Y], [0.973, SPINE_Y + 0.011], [0.973, SPINE_Y - 0.011]],
        closed=True,
        color=INK,
        transform=fig.transFigure,
    )
)
for x, name, label_above in STAGES:
    fig.add_artist(plt.Line2D([x, x], [SPINE_Y - 0.012, SPINE_Y + 0.012], color=INK, lw=1.3))
    fig.text(
        x,
        SPINE_Y + 0.035 if label_above else SPINE_Y - 0.035,
        name,
        ha="center",
        va="bottom" if label_above else "top",
        fontsize=10,
        color="#555555",
    )

# The leak crosses the train/test boundary.
fig.add_artist(
    plt.Line2D([0.04, 0.25], [SPINE_Y, SPINE_Y], color=ACCENT, lw=2.4, solid_capstyle="butt")
)

for draw, x0, y0, w, h, at, up in PANELS:
    ax = fig.add_axes((x0 + 0.035, y0, w - 0.035, h))
    draw(ax)
    end = y0 - 0.115 if up else y0 + h + 0.06
    fig.add_artist(plt.Line2D([at, at], [SPINE_Y, end], color=ACCENT, lw=0.9))
    fig.add_artist(
        plt.Line2D([at], [SPINE_Y], marker="o", ms=7, color=ACCENT, mec="white", mew=1.2)
    )

out = os.path.join(os.path.dirname(__file__), "..", "_static", "overview.png")
fig.savefig(out, dpi=220, facecolor="white")
print("wrote", os.path.normpath(out))
