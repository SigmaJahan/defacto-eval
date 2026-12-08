"""Draw the README figures into docs/_static/.

lifecycle.png maps each failure DeFacto detects to the stage where it enters a
model's life. The ECE, collapse and drift figures run DeFacto on simulated
data. The contamination, reliability and reward figures are schematics drawn
from simulated data. Run from the repository root:

    python docs/figures/readme_figures.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from defacto.hack import reward_success_divergence
from defacto.judge.calibration import _bin_indices, _calibrated_ece_null, ece
from defacto.monitoring import psi

OUT = os.path.join(os.path.dirname(__file__), "..", "_static")

INK = "#1b1b1b"
GRAY = "#8f8f8f"
FAINT = "#e4e4e4"
BLUE = "#0072b2"
GREEN = "#009e73"
VERMILLION = "#d55e00"
AMBER = "#e69f00"
PURPLE = "#b4589a"
RED = "#c0392b"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": 13,
        "axes.labelcolor": "#444444",
        "axes.edgecolor": "#777777",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.color": "#777777",
        "ytick.color": "#777777",
        "xtick.labelcolor": "#444444",
        "ytick.labelcolor": "#444444",
        "legend.fontsize": 12,
        "legend.frameon": False,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


def lifecycle():
    """Where each failure enters, from training data to deployment."""
    fig = plt.figure(figsize=(13, 2.2))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.85, 1.6)
    ax.axis("off")
    y = 0
    ax.plot([2, 96.5], [y, y], color=INK, lw=1.6, solid_capstyle="butt")
    ax.add_patch(plt.Polygon([[98, y], [96.2, 0.13], [96.2, -0.13]], color=INK))
    stages = [
        (5, "training data"),
        (24, "test split"),
        (40, "LLM judge"),
        (58, "reward model"),
        (74, "RL training"),
        (91, "deployment"),
    ]
    for x, name in stages:
        ax.plot([x, x], [y - 0.14, y + 0.14], color=INK, lw=1.6)
        ax.text(x, y - 0.42, name, ha="center", va="top", fontsize=15, color="#333333")
    failures = [
        (14.5, "contamination", "defacto.leakage", BLUE),
        (40, "miscalibration", "defacto.judge", GREEN),
        (58, "reward hacking", "defacto.hack", VERMILLION),
        (74, "reward-success\ndivergence", "defacto.hack", AMBER),
        (91, "distribution shift", "defacto.monitoring", PURPLE),
    ]
    ax.plot([5, 24], [y, y], color=BLUE, lw=4, solid_capstyle="butt")
    for x, name, module, color in failures:
        ax.plot([x, x], [y, y + 0.5], color=color, lw=1.4)
        ax.plot([x], [y], "o", ms=12, color=color, mec="white", mew=2)
        ax.text(
            x,
            y + 0.62,
            name,
            ha="center",
            va="bottom",
            fontsize=16,
            color=color,
            fontweight="bold",
            linespacing=1.1,
        )
        ax.text(
            x,
            y + 1.3,
            module,
            ha="center",
            va="bottom",
            fontsize=11.5,
            color=GRAY,
            family="monospace",
        )
    save(fig, "lifecycle.png")


def contamination():
    """Tokens of a test item inside n-grams shared with one train item."""
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    n_tok, n = 16, 4
    rows = [
        ("disjoint", np.zeros(n_tok, bool), np.zeros(n_tok, bool)),
        ("boilerplate", np.zeros(n_tok, bool), np.arange(n_tok) < 6),
        ("near-duplicate", np.ones(n_tok, bool), np.zeros(n_tok, bool)),
    ]
    rows[2][1][9] = False  # one substituted word
    for k, (name, shared, boiler) in enumerate(rows):
        yy = 2 - k
        covered = np.zeros(n_tok, bool)
        for i in range(n_tok - n + 1):
            if shared[i : i + n].all():
                covered[i : i + n] = True
        for i in range(n_tok):
            ax.add_patch(
                Rectangle(
                    (i, yy + 0.18),
                    0.82,
                    0.64,
                    facecolor=BLUE if covered[i] else (FAINT if boiler[i] else "white"),
                    edgecolor=BLUE if covered[i] else "#bdbdbd",
                    hatch="///" if boiler[i] else None,
                    linewidth=0.7,
                )
            )
        ax.text(-0.6, yy + 0.5, name, ha="right", va="center", fontsize=13.5)
        cov = covered.mean()
        hit = cov >= 0.8
        ax.text(
            n_tok + 0.7,
            yy + 0.5,
            f"{cov:.2f}",
            va="center",
            fontsize=13.5,
            color=BLUE if hit else GRAY,
            fontweight="bold" if hit else "normal",
        )
    ax.text(n_tok + 0.7, 3.1, "token\ncoverage", fontsize=11.5, color=GRAY, va="bottom")
    ax.text(0, -0.15, "hatched: boilerplate, excluded", fontsize=11.5, color=GRAY, va="top")
    ax.set_xlim(-7.4, n_tok + 3.6)
    ax.set_ylim(-0.7, 3.9)
    ax.axis("off")
    ax.set_title("Train-test contamination", x=0.0)
    save(fig, "contamination.png")


def reliability():
    """Reliability diagram with the range calibrated judges fall in."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    rng = np.random.default_rng(1)
    n = 150
    conf = rng.uniform(0.5, 1.0, n)
    edges = np.linspace(0.5, 1.0, 6)
    b = np.clip(np.digitize(conf, edges) - 1, 0, 4)
    centers = np.array([conf[b == k].mean() for k in range(5)])
    sims = rng.random((5000, n)) < conf
    acc = np.array([sims[:, b == k].mean(axis=1) for k in range(5)])
    lo, hi = np.quantile(acc, [0.05, 0.95], axis=1)
    ax.fill_between(centers, lo, hi, color=FAINT, lw=0, label="calibrated range")
    ax.plot([0.5, 1], [0.5, 1], color=GRAY, lw=0.9, ls=(0, (3, 2)))
    fine = rng.random(n) < conf
    over = rng.random(n) < conf - 0.2
    for yv, c, lab in ((fine, BLUE, "calibrated"), (over, VERMILLION, "overconfident")):
        ax.plot(
            centers, [yv[b == k].mean() for k in range(5)], "o-", color=c, ms=6, lw=1.8, label=lab
        )
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.1, 1.02)
    ax.set_xlabel("judge confidence")
    ax.set_ylabel("accuracy")
    ax.legend(loc="lower right", handlelength=1.4)
    ax.set_title("Reliability diagram, n = 150")
    save(fig, "reliability.png")


def ece_test():
    """ECE of an overconfident judge against its null distribution."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    n = 30
    conf = np.random.default_rng(3).uniform(0.55, 0.95, n)
    bins, _ = _bin_indices(conf, 15, "equal_width")
    null, _ = _calibrated_ece_null(conf, bins, 15, 20_000, 0)
    over = (np.random.default_rng(105).random(n) < conf - 0.25).astype(int)
    obs = ece(conf, over, n_sim=20_000, seed=1, test="ece")
    q95 = float(np.quantile(null, 0.95))
    share = float((null >= 0.10).mean())
    ax.hist(
        null,
        bins=np.arange(0, 0.46, 0.015),
        density=True,
        color=FAINT,
        edgecolor="#a8a8a8",
        lw=0.6,
        histtype="stepfilled",
    )
    top = ax.get_ylim()[1]
    ax.axvline(0.10, color=RED, lw=1.6, ls=(0, (4, 2)))
    ax.text(
        0.095,
        top * 1.02,
        f"0.2.0 fixed threshold 0.10\n{share:.0%} of calibrated judges flagged",
        color=RED,
        ha="right",
        va="bottom",
        fontsize=12,
    )
    ax.plot([q95, q95], [0, top * 0.62], color=INK, lw=1.0, ls=(0, (1, 1.5)))
    ax.text(q95, top * 0.64, "95th pct.", ha="center", va="bottom", fontsize=11.5)
    ax.axvline(obs["ece"], color=BLUE, lw=2.2, ymax=0.85)
    ax.text(
        obs["ece"] + 0.008,
        top * 0.75,
        f"observed {obs['ece']:.3f}\np = {obs['p_value']:.3f}",
        color=BLUE,
        fontsize=12,
        va="top",
    )
    ax.text(0.155, top * 0.18, "null", ha="center", fontsize=12, color="#666666")
    ax.set_xlim(0, 0.45)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, top * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("expected calibration error")
    ax.set_title("ECE significance test, n = 30")
    save(fig, "ece_test.png")


def shortcut():
    """Success by reward decile when a shortcut earns high reward."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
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
    ax.fill_between(x[-3:], ms[-3:], mr[-3:], color=VERMILLION, alpha=0.15, lw=0)
    ax.plot(x, mr, "s-", color=GRAY, ms=5.5, lw=1.6, label="mean reward")
    ax.plot(x, ms, "o-", color=VERMILLION, ms=6, lw=1.8, label="verified success")
    ax.annotate(
        "reward\noverestimates",
        xy=(9.4, (mr[-1] + ms[-1]) / 2 - 0.04),
        xytext=(5.4, 0.1),
        fontsize=12,
        color=VERMILLION,
        arrowprops={"arrowstyle": "-|>", "color": VERMILLION, "lw": 1.0},
    )
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("reward decile")
    ax.set_ylabel("mean")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.set_title("Reward vs. verified success")
    save(fig, "reward_shortcut.png")


def collapse():
    """Reward keeps rising while success collapses at a change point."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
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
    ax.fill_between(steps, ms, mr, where=after, color=AMBER, alpha=0.2, lw=0)
    ax.plot(steps, mr, color=GRAY, lw=2)
    ax.plot(steps, ms, color=AMBER, lw=2)
    x0 = (cp["last_step_before"] + cp["first_step_after"]) / 2
    ax.axvline(x0, color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(x0 - 0.6, 0.06, f"change point\np = {cp['p_value']:.3f}", fontsize=12, ha="right")
    ax.text(29.6, mr[-1], "reward", va="center", fontsize=13, color="#666666")
    ax.text(29.6, ms[-1], "success", va="center", fontsize=13, color=AMBER, fontweight="bold")
    ax.set_xlim(0, 35)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 10, 20, 29])
    ax.set_yticks([0, 0.5, 1])
    ax.spines["bottom"].set_bounds(0, 29)
    ax.set_xlabel("training step")
    ax.set_title("Success collapses as reward rises")
    save(fig, "collapse.png")


def drift():
    """Reference and live scores, binned at reference deciles for PSI."""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, 2000)
    mon = rng.normal(0.45, 1.15, 300)
    res = psi(ref, mon, seed=0)
    grid = np.linspace(-4, 4.5, 300)

    def kde(x):
        h = 1.06 * x.std() * x.size ** (-0.2)
        return np.exp(-0.5 * ((grid[:, None] - x) / h) ** 2).sum(1) / (x.size * h * 2.5066)

    ax.fill_between(grid, kde(ref), color=FAINT, lw=0)
    ax.plot(grid, kde(mon), color=PURPLE, lw=2.2)
    for q in np.quantile(ref, np.linspace(0.1, 0.9, 9)):
        ax.plot([q, q], [0, 0.025], color=GRAY, lw=0.9)
    ax.text(-1.4, 0.3, "reference", fontsize=13, color="#777777", ha="right")
    ax.text(1.55, 0.3, "live", fontsize=13, color=PURPLE, fontweight="bold")
    p = "p < 0.001" if res["p_value"] < 0.001 else f"p = {res['p_value']:.3f}"
    ax.text(4.4, 0.46, f"PSI {res['psi']:.2f}\n{p}", ha="right", va="top", fontsize=12.5)
    ax.set_xlim(-4, 4.5)
    ax.set_ylim(0, 0.46)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("score")
    ax.set_title("Scores drift after release")
    save(fig, "drift.png")


for draw in (lifecycle, contamination, reliability, ece_test, shortcut, collapse, drift):
    draw()
