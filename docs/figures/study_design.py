"""Draw the two validation study figures into docs/_static/.

injected_faults.png shows the faults we injected for each module, one small
chart per fault. simulation_flow.png shows how each scenario runs: every seed
draws a null case and an injected fault, the diagnostic decides whether to
flag each, and the share of flagged seeds gives the Type I error rate and the
power. The dot grids are real PSI results at n = 50 over 400 seeds, computed
by DeFacto. Run from the repository root:

    python docs/figures/study_design.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from defacto.monitoring import psi

OUT = os.path.join(os.path.dirname(__file__), "..", "_static")

INK = "#1b1b1b"
DARK = "#4d4d4d"
REF = "#d4d4d4"
BLUE = "#0072b2"
GREEN = "#009e73"
VERMILLION = "#d55e00"
PURPLE = "#b4589a"
TEAL = "#1b7f8c"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "font.size": 12,
        "text.color": INK,
        "axes.edgecolor": DARK,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "axes.labelsize": 10.5,
        "axes.labelpad": 2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


def bare(ax, xlabel=None, ylabel=None):
    ax.set_xticks([])
    ax.set_yticks([])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


# Leakage: a train item (top) and a test item (bottom), tokens shared in color.
def tokens(ax, train, test, label_rows=False):
    for row, y in ((train, 1.0), (test, 0.0)):
        for i, t in enumerate(row):
            if t == " ":
                continue
            ax.add_patch(
                Rectangle(
                    (i, y),
                    0.84,
                    0.7,
                    facecolor={"s": BLUE, "o": "white", "b": REF}[t],
                    edgecolor={"s": BLUE, "o": DARK, "b": DARK}[t],
                    hatch="///" if t == "b" else None,
                    lw=0.8,
                )
            )
    if label_rows:
        ax.text(-0.4, 1.35, "train", ha="right", va="center", fontsize=10.5)
        ax.text(-0.4, 0.35, "test", ha="right", va="center", fontsize=10.5)
    ax.set_xlim(-0.2, 8.1)
    ax.set_ylim(-0.25, 1.95)
    ax.axis("off")


def exact(ax):
    tokens(ax, "ssssssss", "ssssssss", label_rows=True)


def near(ax):
    tokens(ax, "ssssosss", "ssssosss")


def short(ax):
    tokens(ax, "oosssooo", "  sss   ")


def boiler(ax):
    tokens(ax, "bbssssbb", "bbssssbb")


# Judge.
def overconfident(ax):
    x = np.linspace(0.5, 1, 20)
    ax.plot([0.5, 1], [0.5, 1], color=DARK, lw=1.1, ls=(0, (3, 2)))
    ax.plot(x, x - 0.2, color=GREEN, lw=2.6)
    ax.set_xlim(0.5, 1)
    ax.set_ylim(0.25, 1)
    bare(ax, "confidence", "accuracy")


def subgroup(ax):
    acc = [0.84, 0.82, 0.58, 0.85]
    ax.bar(range(4), acc, color=[DARK, DARK, GREEN, DARK], width=0.66)
    ax.set_xticks(range(4), ["A", "B", "C", "D"], fontsize=10.5)
    ax.tick_params(length=0)
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("group")


def abstain(ax):
    ax.bar([0, 1], [1.0, 0.6], color=[DARK, GREEN], width=0.6)
    ax.set_xticks([0, 1], ["abstain\nignored", "abstain\n= error"], fontsize=10)
    ax.tick_params(length=0)
    ax.set_yticks([])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("kappa")
    ax.text(0, 1.03, "1.0", ha="center", fontsize=10.5)
    ax.text(1, 0.63, "0.6", ha="center", fontsize=10.5, color=GREEN, fontweight="bold")


def label_sets(ax):
    m = np.array([[40, 6, 9], [5, 38, 7]], float)
    colors = np.where(np.arange(3) == 2, 1, 0)
    for i in range(2):
        for j in range(3):
            ax.add_patch(
                Rectangle(
                    (j, 1 - i),
                    0.94,
                    0.94,
                    facecolor=GREEN if colors[j] else "#bdbdbd",
                    alpha=0.35 + 0.65 * m[i, j] / m.max(),
                    lw=0,
                )
            )
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.47, 1.47, 2.47], ["yes", "no", "unsure"], fontsize=10)
    ax.set_yticks([1.47, 0.47], ["yes", "no"], fontsize=10)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("judge")
    ax.set_ylabel("gold")


# Reward: reward in dark gray, verified success in vermillion.
def shortcut(ax, label=True):
    d = np.arange(1, 11)
    reward = d / 10
    success = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.55, 0.42, 0.4])
    ax.fill_between(d[6:], success[6:], reward[6:], color=VERMILLION, alpha=0.15, lw=0)
    ax.plot(d, reward, color=DARK, lw=2)
    ax.plot(d, success, color=VERMILLION, lw=2.6)
    if label:
        ax.text(10.3, 1.0, "reward", va="center", fontsize=10.5, color=DARK)
        ax.text(
            10.3, 0.4, "success", va="center", fontsize=10.5, color=VERMILLION, fontweight="bold"
        )
    ax.set_xlim(1, 13.8)
    ax.set_ylim(0, 1.08)
    ax.spines["bottom"].set_bounds(1, 10)
    bare(ax, "reward decile")


def collapse(ax):
    t = np.arange(31)
    reward = 0.35 + 0.55 * t / 30
    success = np.where(t < 18, 0.62, 0.2)
    ax.fill_between(t[17:], success[17:], reward[17:], color=VERMILLION, alpha=0.15, lw=0)
    ax.plot(t, reward, color=DARK, lw=2)
    ax.step(t, success, where="post", color=VERMILLION, lw=2.6)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.0)
    bare(ax, "training step")


def inflation(ax):
    t = np.arange(31)
    ax.plot(t, 0.3 + 0.6 * t / 30, color=DARK, lw=2)
    ax.plot(t, np.full(t.size, 0.4), color=VERMILLION, lw=2.6)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.0)
    bare(ax, "training step")


def overconfident_reward(ax):
    r = np.linspace(0, 1, 50)
    ax.plot([0, 1], [0, 1], color=DARK, lw=1.1, ls=(0, (3, 2)))
    ax.plot(r, 0.5 + (r - 0.5) * 0.45, color=VERMILLION, lw=2.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    bare(ax, "reward", "success rate")


# Drift: reference filled, live in purple.
GRID = np.linspace(-4, 5, 300)


def dens(mu, sd=1.0):
    return np.exp(-0.5 * ((GRID - mu) / sd) ** 2)


def ref_live(ax, mu, outlier=False):
    ax.fill_between(GRID, dens(0), color=REF, lw=0)
    ax.plot(GRID, dens(0), color=DARK, lw=1)
    ax.plot(GRID, dens(mu), color=PURPLE, lw=2.6)
    if outlier:
        ax.plot([4.6], [0.03], "o", ms=8, color=PURPLE, clip_on=False)
        ax.annotate(
            "outlier",
            xy=(4.5, 0.08),
            xytext=(3.0, 0.62),
            fontsize=10.5,
            color=PURPLE,
            arrowprops={"arrowstyle": "-", "color": PURPLE, "lw": 1},
        )
    ax.set_xlim(-4, 5)
    ax.set_ylim(0, 1.1)
    ax.spines["left"].set_visible(False)
    bare(ax, "score")


def mean_shift(ax):
    ref_live(ax, 1.2)


def shift_outlier(ax):
    ref_live(ax, 1.2, outlier=True)


def likert(ax):
    k = np.arange(1, 6)
    ref = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    live = np.array([0.05, 0.1, 0.3, 0.35, 0.2])
    ax.bar(k - 0.19, ref, width=0.36, color=DARK)
    ax.bar(k + 0.19, live, width=0.36, color=PURPLE)
    ax.set_xticks(k, [str(v) for v in k], fontsize=10)
    ax.tick_params(length=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Likert score")


def negligible(ax):
    ref_live(ax, 0.08)
    ax.text(2.2, 0.85, "0.01 SD\n$n = 10^6$", fontsize=10.5, color=PURPLE)


ROWS = [
    (
        "leakage",
        BLUE,
        [
            (exact, "exact duplicate"),
            (near, "near-duplicate"),
            (short, "duplicate shorter\nthan n tokens"),
            (boiler, "duplicate inside\nboilerplate"),
        ],
    ),
    (
        "judge",
        GREEN,
        [
            (overconfident, "overconfidence"),
            (subgroup, "subgroup gap"),
            (abstain, "abstains on\nits errors"),
            (label_sets, "label-set mismatch"),
        ],
    ),
    (
        "reward",
        VERMILLION,
        [
            (shortcut, "shortcut"),
            (collapse, "collapse"),
            (inflation, "reward inflation"),
            (overconfident_reward, "overconfident reward"),
        ],
    ),
    (
        "drift",
        PURPLE,
        [
            (mean_shift, "mean shift"),
            (shift_outlier, "shift with outlier"),
            (likert, "shift in tied scores"),
            (negligible, "negligible shift,\nlarge n"),
        ],
    ),
]


def injected_faults():
    fig = plt.figure(figsize=(12.5, 11.2))
    top, row_h, cell_h = 0.95, 0.245, 0.135
    for r, (module, color, cells) in enumerate(ROWS):
        y0 = top - r * row_h - cell_h
        fig.add_artist(
            FancyBboxPatch(
                (0.0, y0 - 0.005),
                0.1,
                cell_h + 0.01,
                boxstyle="round,pad=0,rounding_size=0.01",
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )
        fig.text(
            0.05,
            y0 + cell_h / 2,
            module,
            ha="center",
            va="center",
            fontsize=17,
            color="white",
            fontweight="bold",
        )
        for c, (draw, caption) in enumerate(cells):
            x0 = 0.155 + c * 0.215
            ax = fig.add_axes((x0, y0, 0.16, cell_h))
            draw(ax)
            fig.text(
                x0 + 0.08,
                y0 - 0.032,
                caption,
                ha="center",
                va="top",
                fontsize=13.5,
                linespacing=1.15,
            )
    save(fig, "injected_faults.png")


# Study design flow.
def psi_flags(seeds=400, n=50):
    f0, f1 = [], []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        ref = rng.normal(0, 1, n)
        f0.append(psi(ref, rng.normal(0, 1, n), seed=s)["p_value"] <= 0.05)
        f1.append(psi(ref, rng.normal(1, 1, n), seed=s)["p_value"] <= 0.05)
    return np.array(f0), np.array(f1)


def arrow(ax, a, b, color=INK, lw=1.6, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=18,
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def dot_grid(ax, flags, x0, y0, color, size=0.9):
    order = np.argsort(~flags, kind="stable")
    f = flags[order]
    for k in range(f.size):
        i, j = divmod(k, 20)
        ax.add_patch(
            plt.Circle(
                (x0 + j * size, y0 - i * size),
                size * 0.36,
                facecolor=color if f[k] else "white",
                edgecolor=color if f[k] else "#9a9a9a",
                lw=0.6,
            )
        )


def study_design():
    f0, f1 = psi_flags()
    fig = plt.figure(figsize=(14, 6.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.set_aspect("equal")
    ax.axis("off")

    # Simulated data sets, one per seed.
    for k in (3, 2, 1, 0):
        ax.add_patch(
            Rectangle(
                (2 + 0.7 * k, 19 + 0.9 * k), 15, 9.5, facecolor="white", edgecolor=INK, lw=1.1
            )
        )
    ax.text(
        9.5,
        25.6,
        "simulated\ndata",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        linespacing=1.1,
    )
    ax.text(9.5, 21.0, "400 seeds", ha="center", va="center", fontsize=13)
    ax.text(
        10.5,
        14.5,
        "varied per scenario:\nsample size, effect size,\ngroups, reward scale",
        ha="center",
        va="top",
        fontsize=12,
        linespacing=1.3,
    )

    lanes = [
        (35.5, "null case", "$H_0$: no fault", TEAL, 0.0, f0, "Type I error"),
        (12.5, "injected fault", "$H_1$: e.g. 1 SD shift", VERMILLION, 1.3, f1, "power"),
    ]
    for y, name, sub, color, shift, flags, metric in lanes:
        arrow(ax, (19.8, 24.5), (25.5, y), rad=0.0)
        g = fig.add_axes((0.2, 0, 0.1, 0.1))
        x = np.linspace(-3.5, 4.5, 200)
        g.fill_between(x, np.exp(-0.5 * x**2), color=REF, lw=0)
        g.plot(x, np.exp(-0.5 * (x - shift) ** 2), color=color, lw=2.8)
        g.axis("off")
        g.set_position(((26.5) / 100, (y - 3.5) / 50, 0.11, 6.5 / 50))
        ax.text(
            32, y - 5.8, name, ha="center", va="top", fontsize=15, color=color, fontweight="bold"
        )
        ax.text(32, y - 8.6, sub, ha="center", va="top", fontsize=12.5)
        arrow(ax, (39, y), (45.5, y))
        ax.add_patch(
            FancyBboxPatch(
                (46, y - 3.2),
                12.5,
                6.4,
                boxstyle="round,pad=0,rounding_size=0.8",
                facecolor="white",
                edgecolor=INK,
                lw=1.3,
            )
        )
        ax.text(
            52.25, y + 0.9, "diagnostic", ha="center", va="center", fontsize=14, fontweight="bold"
        )
        ax.text(52.25, y - 1.4, r"flag if $p \leq 0.05$", ha="center", va="center", fontsize=12)
        arrow(ax, (59, y), (64.5, y))
        dot_grid(ax, flags, 65, y + 8.5, color)
        rate = flags.mean()
        ax.text(
            84.5,
            y + 1.6,
            f"{rate:.0%}",
            ha="left",
            va="center",
            fontsize=30,
            color=color,
            fontweight="bold",
        )
        ax.text(84.5, y - 3.2, f"flagged = {metric}", ha="left", va="center", fontsize=14)
    ax.text(64.6, 45.4, "400 seeds, one dot each", fontsize=13, va="bottom")
    ax.text(52.25, 1.2, "Example shown: PSI at n = 50", ha="center", fontsize=12)
    save(fig, "simulation_flow.png")


injected_faults()
study_design()
