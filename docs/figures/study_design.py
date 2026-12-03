"""Draw the validation study figure, docs/_static/study_design.png.

Left, the design of the simulation study. Each seed draws a data set twice,
once with no fault (the null case) and once with a fault injected, and the
diagnostic returns a p-value for each. The histograms are those p-values for
PSI at n = 50 over 400 seeds, computed by DeFacto. Right, the Type I error
rate of twelve null scenarios under the v0.2.0 rules and under the current
tests, from validation/FINDINGS.md. Run from the repository root:

    python docs/figures/study_design.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from defacto.monitoring import psi

INK = "#232323"
SOFT = "#5f6b76"
NAVY = "#1f4e79"
STEEL = "#a9b6c3"
BAND = "#e2ecf5"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "font.size": 12,
        "axes.edgecolor": SOFT,
        "axes.linewidth": 0.7,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Type I error rate (%) on null data, v0.2.0 rule and current test.
NULL_RATES = [
    ("PSI, $n$ = 50", 98, 5),
    ("PSI, $n$ = 200", 37, 5.5),
    ("PSI, 10,000 against 50", 85, 4),
    ("subgroup gap, 2 groups of 30", 32, 2.3),
    ("subgroup gap, 8 groups of 25", 99, 1.7),
    ("subgroup gap, 20 groups of 20", 100, 1.7),
    ("ECE, $n$ = 30", 98, 5),
    ("ECE, $n$ = 100", 51, 2.7),
    ("divergence, 100 steps of 10", 34.5, 1),
    ("divergence, 5-item first step", 44.5, 0),
    ("KS, 0.01 SD at $n = 10^6$", 100, 0),
    ("KS, 0.05 SD at $n = 10^4$", 90, 0),
]


def psi_pvalues(seeds=400, n=50):
    """PSI p-values with no shift and with a 1 SD shift, plus the old flag rate."""
    p0, p1, old = [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        ref = rng.normal(0, 1, n)
        same = psi(ref, rng.normal(0, 1, n), seed=s)
        shifted = psi(ref, rng.normal(1, 1, n), seed=s)
        p0.append(same["p_value"])
        p1.append(shifted["p_value"])
        old.append(same["psi"] >= 0.1)
    return np.array(p0), np.array(p1), float(np.mean(old))


def density_glyph(ax, shift):
    x = np.linspace(-3.2, 4.2, 200)
    ax.fill_between(x, np.exp(-0.5 * x**2), color=STEEL, alpha=0.55, lw=0)
    ax.plot(x, np.exp(-0.5 * (x - shift) ** 2), color=NAVY, lw=1.5)
    ax.set_xlim(-3.2, 4.2)
    ax.set_ylim(0, 1.15)
    ax.axis("off")


def pvalue_hist(ax, p, label, rate_name):
    bins = np.linspace(0, 1, 21)
    counts, _ = np.histogram(p, bins)
    share = counts / p.size * 100
    for k in range(20):
        ax.bar(
            bins[k],
            share[k],
            width=0.05,
            align="edge",
            color=NAVY if k == 0 else STEEL,
            edgecolor="white",
            lw=0.6,
        )
    ax.axhline(5, color=SOFT, lw=0.7, ls=(0, (2, 2)))
    rate = (p <= 0.05).mean() * 100
    ax.text(0.98, 0.97, label, transform=ax.transAxes, ha="right", va="top", fontsize=10.5)
    ax.annotate(
        f"{rate_name} {rate:.0f}%",
        xy=(0.025, share[0]),
        xytext=(0.2, max(share[0], 10) * 0.85 + 4),
        fontsize=10,
        color=NAVY,
        arrowprops={"arrowstyle": "-", "color": NAVY, "lw": 0.7},
    )
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.05, 0.5, 1])
    ax.set_xticklabels(["0", "", "0.5", "1"])
    ax.set_xlabel("$p$-value")


fig = plt.figure(figsize=(12, 6.9))

# Left: design schematic.
sch = fig.add_axes((0.02, 0.53, 0.44, 0.44))
sch.set_xlim(0, 10)
sch.set_ylim(0, 10)
sch.axis("off")
for k in (3, 2, 1, 0):
    sch.add_patch(
        Rectangle(
            (4.0 + 0.16 * k, 6.3 + 0.2 * k),
            3.6,
            2.6,
            facecolor="white",
            edgecolor=SOFT if k else INK,
            lw=0.8,
        )
    )
sch.text(5.8, 8.15, "simulated data", ha="center", fontsize=11.5)
sch.text(5.8, 7.45, "seed 1, 2, ..., 400", ha="center", fontsize=10, color=SOFT, style="italic")
sch.text(5.8, 6.8, "200 to 400 per scenario", ha="center", fontsize=9, color=SOFT)
sch.text(0.0, 9.35, "factors varied", fontsize=10.5, fontweight="bold")
for i, f in enumerate(
    ["sample size", "effect size", "groups, clusters", "reward scale", "ties, $n$-gram size"]
):
    sch.text(0.0, 8.6 - i * 0.62, f, fontsize=10, color=SOFT)
sch.add_patch(
    FancyArrowPatch((3.0, 7.6), (3.9, 7.6), arrowstyle="-|>", mutation_scale=10, color=SOFT)
)
for x_end in (2.6, 8.4):
    sch.add_patch(
        FancyArrowPatch(
            (5.8, 6.2),
            (x_end, 4.35),
            arrowstyle="-|>",
            mutation_scale=11,
            color=INK,
            lw=0.9,
            connectionstyle="arc3,rad=0.0",
        )
    )
density_glyph(fig.add_axes((0.045, 0.6, 0.15, 0.1)), 0.0)
density_glyph(fig.add_axes((0.3, 0.6, 0.15, 0.1)), 1.4)
sch.text(2.6, 0.75, "null case, $H_0$", ha="center", fontsize=11.5)
sch.text(2.6, 0.05, "no fault", ha="center", fontsize=9.5, color=SOFT)
sch.text(8.4, 0.75, "injected fault, $H_1$", ha="center", fontsize=11.5)
sch.text(8.4, 0.05, "e.g. a 1 SD shift", ha="center", fontsize=9.5, color=SOFT)

# Arrows from the schematic into the p-value histograms.
for x in (0.12, 0.375):
    fig.add_artist(
        FancyArrowPatch(
            (x, 0.515),
            (x, 0.455),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=11,
            color=INK,
            lw=0.9,
        )
    )
fig.text(
    0.247,
    0.48,
    "run the diagnostic, keep $p$",
    ha="center",
    fontsize=10,
    color=SOFT,
    style="italic",
)

p0, p1, old_rate = psi_pvalues()
h0 = fig.add_axes((0.05, 0.14, 0.18, 0.28))
pvalue_hist(h0, p0, "$H_0$", "Type I error")
h0.set_ylabel("share of seeds (%)")
h0.set_ylim(0, 100)
h1 = fig.add_axes((0.3, 0.14, 0.18, 0.28), sharey=h0)
pvalue_hist(h1, p1, "$H_1$", "power")
h1.tick_params(labelleft=False)
fig.text(
    0.05,
    0.015,
    f"PSI at $n$ = 50, 400 seeds. The v0.2.0 rule, PSI ≥ 0.1, flagged {old_rate:.0%} of the "
    "null seeds.",
    fontsize=9.5,
    color=SOFT,
)

# Right: slopegraph of the Type I error rate.
sl = fig.add_axes((0.69, 0.1, 0.235, 0.82))
sl.fill_between([0.82, 1.18], 0, 5, color=BAND, lw=0, zorder=0)
sl.text(
    0.8, 2.5, "α = 5%", va="center", ha="right", fontsize=10.5, color=NAVY, family="DejaVu Sans"
)
rows = sorted(NULL_RATES, key=lambda r: -r[1])
label_y, prev = [], 104.0
for _, before, _ in rows:
    y = min(before, prev - 4.4)
    label_y.append(y)
    prev = y
for (name, before, after), ly in zip(rows, label_y, strict=True):
    sl.plot([0, 1], [before, after], color=STEEL, lw=1.1, zorder=1)
    sl.scatter([0], [before], s=22, color=STEEL, zorder=2)
    sl.scatter([1], [after], s=26, color=NAVY, zorder=3)
    sl.plot([-0.1, -0.03], [ly, before], color=STEEL, lw=0.6)
    sl.text(-0.12, ly, name, ha="right", va="center", fontsize=9.8)
sl.set_xlim(-0.12, 1.42)
sl.set_ylim(-2, 104)
sl.set_xticks([0, 1])
sl.set_xticklabels(["v0.2.0 rule", "current test"], fontsize=10.5)
sl.spines["left"].set_visible(False)
sl.spines["bottom"].set_bounds(0, 1)
sl.yaxis.tick_right()
sl.spines["right"].set_visible(True)
sl.spines["right"].set_bounds(0, 100)
sl.set_yticks([0, 25, 50, 75, 100])
sl.set_yticklabels(["0", "25", "50", "75", "100%"])
sl.text(
    1.42,
    106,
    "share of null runs flagged",
    ha="right",
    va="bottom",
    fontsize=10.5,
    fontweight="bold",
)

out = os.path.join(os.path.dirname(__file__), "..", "_static", "study_design.png")
fig.savefig(out, dpi=220, facecolor="white")
print("wrote", os.path.normpath(out))
