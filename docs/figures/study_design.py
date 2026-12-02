"""Draw the validation study figure, docs/_static/study_design.png.

Panel a is the design of the simulation study: for every module, the faults we
injected, the null case, the factors we varied and what we measured.
Panel b places the 21 failures it found. Panel c shows the Type I error
rate on null data under the v0.2.0 rules and under the current tests. Numbers come
from validation/FINDINGS.md. Run from the repository root:

    python docs/figures/study_design.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

GRAY = "#9a9a9a"
LIGHT = "#e4e4e4"
BLUE = "#0072b2"
RED = "#d55e00"
INK = "#262626"
SOFT = "#6e6e6e"
MODULES = [
    ("leakage", "#0072b2"),
    ("judge", "#009e73"),
    ("reward", "#e69f00"),
    ("drift", "#cc79a7"),
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "text.color": INK,
    }
)


# ---------------------------------------------------------------- pictograms
def _frame(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def strips(ax, test, train="gggggggg"):
    """A train item over a test item, one cell per token."""
    _frame(ax)
    for pattern, y in ((train, 0.62), (test, 0.18)):
        for i, c in enumerate(pattern):
            if c == " ":
                continue
            face = {"g": "#cfcfcf", "r": RED, "w": "white", "h": LIGHT}[c]
            ax.add_patch(
                Rectangle(
                    (0.02 + i * 0.12, y),
                    0.105,
                    0.28,
                    facecolor=face,
                    edgecolor="#b5b5b5" if c in "wh" else face,
                    hatch="////" if c == "h" else None,
                    lw=0.5,
                )
            )


def reliability(ax, gap, color):
    _frame(ax)
    ax.plot([0.05, 0.95], [0.05, 0.95], color=GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.plot([0.05, 0.95], [0.05 - gap, 0.95 - gap], color=color, lw=1.8)


def bars(ax, heights, colors):
    _frame(ax)
    for i, (h, c) in enumerate(zip(heights, colors, strict=True)):
        ax.add_patch(Rectangle((0.08 + i * 0.3, 0.05), 0.22, h, color=c, lw=0))


def abstain(ax):
    _frame(ax)
    for i in range(10):
        wrong = i in (2, 5, 8)
        x, y = 0.02 + (i % 5) * 0.195, 0.55 - (i // 5) * 0.42
        ax.add_patch(
            Rectangle(
                (x, y),
                0.16,
                0.32,
                facecolor="white" if wrong else "#cfcfcf",
                edgecolor=RED if wrong else "#cfcfcf",
                lw=0.9,
            )
        )
        if wrong:
            ax.text(x + 0.08, y + 0.16, "?", ha="center", va="center", fontsize=8, color=RED)


def lines(ax, reward, success, c_reward=GRAY, c_success=RED):
    _frame(ax)
    x = np.linspace(0.05, 0.95, len(reward))
    ax.plot(x, reward, color=c_reward, lw=1.6)
    ax.plot(x, success, color=c_success, lw=1.6)


def densities(ax, shift=0.0, outlier=False, same=False):
    _frame(ax)
    x = np.linspace(0, 1, 200)
    ref = np.exp(-0.5 * ((x - 0.4) / 0.11) ** 2)
    mon = np.exp(-0.5 * ((x - 0.4 - shift) / 0.11) ** 2)
    ax.fill_between(x, 0.05, 0.05 + 0.8 * ref, color=LIGHT, lw=0)
    ax.plot(x, 0.05 + 0.8 * mon, color=BLUE if same else RED, lw=1.6)
    if outlier:
        ax.scatter([0.95], [0.08], s=14, color=RED, zorder=3)


def likert(ax):
    _frame(ax)
    ref = [0.1, 0.2, 0.4, 0.2, 0.1]
    mon = [0.05, 0.15, 0.4, 0.25, 0.15]
    for i in range(5):
        ax.add_patch(Rectangle((0.06 + i * 0.18, 0.05), 0.07, ref[i] * 2, color=LIGHT, lw=0))
        ax.add_patch(Rectangle((0.13 + i * 0.18, 0.05), 0.07, mon[i] * 2, color=RED, lw=0))


def two_label_sets(ax):
    _frame(ax)
    for i in range(2):
        ax.add_patch(Rectangle((0.1 + i * 0.2, 0.6), 0.16, 0.25, color="#cfcfcf", lw=0))
    for i in range(3):
        ax.add_patch(Rectangle((0.1 + i * 0.2, 0.15), 0.16, 0.25, color=RED, lw=0))


t = np.linspace(0, 1, 8)
PICTOS = {
    "leakage": [
        (lambda a: strips(a, "rrrrrrrr"), "verbatim copy"),
        (lambda a: strips(a, "rrrrwrrr"), "one word\nswapped"),
        (lambda a: strips(a, "rrr     ", "ggg     "), "item shorter\nthan $n$"),
        (lambda a: strips(a, "hhrrrrhh", "hhgggghh"), "copy in a\ntemplate"),
        (lambda a: strips(a, "wwwwwwww"), "no overlap"),
    ],
    "judge": [
        (lambda a: reliability(a, 0.28, RED), "overconfident"),
        (lambda a: bars(a, [0.8, 0.45, 0.78], ["#cfcfcf", RED, "#cfcfcf"]), "subgroup gap"),
        (abstain, "abstains\non errors"),
        (two_label_sets, "label sets\ndiffer"),
        (lambda a: reliability(a, 0.0, BLUE), "calibrated\njudge"),
    ],
    "reward": [
        (
            lambda a: lines(a, 0.1 + 0.8 * t, np.r_[0.1 + 0.8 * t[:5], [0.55, 0.4, 0.35]]),
            "shortcut",
        ),
        (lambda a: lines(a, 0.3 + 0.6 * t, np.r_[[0.45] * 4, [0.2] * 4]), "collapse"),
        (lambda a: lines(a, 0.15 + 0.8 * t, np.full(8, 0.45)), "inflation"),
        (
            lambda a: lines(a, 0.05 + 0.9 / (1 + np.exp(-12 * (t - 0.5))), 0.05 + 0.9 * t),
            "overconfident\nreward",
        ),
        (lambda a: lines(a, 0.2 + 0.6 * t, 0.22 + 0.6 * t, GRAY, BLUE), "reward tracks\nsuccess"),
    ],
    "drift": [
        (lambda a: densities(a, shift=0.16), "mean shift"),
        (lambda a: densities(a, shift=0.1, outlier=True), "shift plus\noutlier"),
        (likert, "tied Likert\nscores"),
        (lambda a: densities(a, shift=0.01), "0.01 SD at\n$n=10^6$"),
        (lambda a: densities(a, same=True), "no shift"),
    ],
}
SETTINGS = {
    "leakage": ["n-gram size", "edit type", "rate 1 to 50%"],
    "judge": ["items", "clusters", "groups"],
    "reward": ["reward scale", "steps", "groups"],
    "drift": ["sample size", "shift size", "ties"],
}
MEASURES = [
    ("Type I error rate", "on null cases"),
    ("power", "on injected faults"),
    ("interval coverage", "nominal 95%"),
    ("attribution accuracy", "hacking or miscalibration"),
    ("runtime and memory", "up to $10^5$ rows"),
]


def measure_icon(ax, k):
    _frame(ax)
    if k in (0, 1):
        filled = [False, True, False] if k == 0 else [True, True, False]
        ax.scatter(
            [0.2, 0.5, 0.8],
            [0.5] * 3,
            s=22,
            facecolor=[RED if f else "white" for f in filled],
            edgecolor=[RED if f else "#b0b0b0" for f in filled],
            lw=0.7,
        )
    elif k == 2:
        ax.plot([0.1, 0.9], [0.5, 0.5], color=INK, lw=1.1)
        ax.plot([0.1, 0.1], [0.3, 0.7], color=INK, lw=1.1)
        ax.plot([0.9, 0.9], [0.3, 0.7], color=INK, lw=1.1)
        ax.scatter([0.55], [0.5], s=14, color=BLUE, zorder=3)
    elif k == 3:
        ax.add_patch(Rectangle((0.1, 0.25), 0.8, 0.5, facecolor="#f2f2f2", edgecolor=INK, lw=0.8))
        ax.text(0.5, 0.5, "A", ha="center", va="center", fontsize=8)
    else:
        th = np.linspace(0, 2 * np.pi, 60)
        ax.plot(0.5 + 0.3 * np.cos(th), 0.5 + 0.4 * np.sin(th), color=INK, lw=0.9)
        ax.plot([0.5, 0.5], [0.5, 0.8], color=INK, lw=0.9)
        ax.plot([0.5, 0.68], [0.5, 0.5], color=INK, lw=0.9)


fig = plt.figure(figsize=(10.4, 9.4))

# ------------------------------------------------------------------ panel a
fig.text(0.015, 0.985, r"$\mathbf{a}$  Study design", fontsize=12, va="top")
row_top, row_h = 0.905, 0.112
x_pic = [0.1, 0.188, 0.276, 0.364, 0.47]
pic_w, pic_h = 0.07, 0.058
fig.text(0.245, 0.945, "injected fault", ha="center", fontsize=10.5, color=SOFT)
fig.text(x_pic[4] + pic_w / 2, 0.945, "null case", ha="center", fontsize=10.5, color=SOFT)
fig.text(0.668, 0.945, "factors varied", ha="center", fontsize=10.5, color=SOFT)
fig.text(0.885, 0.945, "measured over\n200 to 400 seeds", ha="center", fontsize=10.5, color=SOFT)
fig.add_artist(plt.Line2D([0.452, 0.452], [0.47, 0.935], color="#c8c8c8", lw=0.8, ls=(0, (3, 3))))

for r, (name, color) in enumerate(MODULES):
    y = row_top - r * row_h
    fig.add_artist(
        FancyBboxPatch(
            (0.02, y - 0.07),
            0.06,
            0.08,
            boxstyle="round,pad=0.002,rounding_size=0.006",
            facecolor=color,
            edgecolor="none",
        )
    )
    fig.text(0.05, y - 0.03, name, ha="center", va="center", fontsize=10.5, color="white")
    for k, (draw, label) in enumerate(PICTOS[name]):
        ax = fig.add_axes((x_pic[k], y - 0.055, pic_w, pic_h))
        draw(ax)
        fig.text(
            x_pic[k] + pic_w / 2,
            y - 0.07,
            label,
            ha="center",
            va="top",
            fontsize=8.8,
            linespacing=1.05,
        )
    for j, s in enumerate(SETTINGS[name]):
        cx = 0.6 + j * 0.068
        fig.add_artist(
            FancyBboxPatch(
                (cx - 0.031, y - 0.042),
                0.062,
                0.026,
                boxstyle="round,pad=0.003,rounding_size=0.01",
                facecolor="#f2f2f2",
                edgecolor="#d0d0d0",
                lw=0.6,
            )
        )
        fig.text(cx, y - 0.029, s, ha="center", va="center", fontsize=8.6)

fig.add_artist(plt.Line2D([0.778, 0.778], [0.876, 0.54], color=GRAY, lw=0.9))
for r in range(4):
    yy = row_top - r * row_h - 0.029
    fig.add_artist(plt.Line2D([0.77, 0.778], [yy, yy], color=GRAY, lw=0.9))
fig.patches.append(
    FancyArrowPatch(
        (0.778, 0.708),
        (0.797, 0.708),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=10,
        color=GRAY,
        lw=0.9,
    )
)
fig.add_artist(
    FancyBboxPatch(
        (0.8, 0.52),
        0.183,
        0.405,
        boxstyle="round,pad=0.004,rounding_size=0.01",
        facecolor="white",
        edgecolor=GRAY,
        lw=0.8,
    )
)
for k, (m, sub) in enumerate(MEASURES):
    yy = 0.88 - k * 0.075
    measure_icon(fig.add_axes((0.808, yy - 0.025, 0.035, 0.04)), k)
    fig.text(0.852, yy + 0.002, m, fontsize=10, va="center")
    fig.text(0.852, yy - 0.019, sub, fontsize=8.6, va="center", color=SOFT)

# ------------------------------------------------------------------ panel b
fig.text(0.015, 0.425, r"$\mathbf{b}$  The 21 failures it found", fontsize=12, va="top")
axb = fig.add_axes((0.02, 0.03, 0.4, 0.35))
cols = ["false\nnegative", "false\npositive", "attribution\nerror", "still\nopen"]
cells = {
    "leakage": ([4, 5, 8], [16], [18], ["probe interval"]),
    "judge": ([3], [12, 13], [19, 20], []),
    "reward": ([1, 2, 9, 10], [14], [17], ["inflation", "saturating"]),
    "drift": ([6, 7], [11, 15], [21], []),
}
for r, (name, color) in enumerate(MODULES):
    y = 3 - r
    axb.text(-0.62, y, name, ha="right", va="center", fontsize=10.5, color=color)
    for c in range(4):
        items = cells[name][c]
        for k, it in enumerate(items):
            x = c + (k - (len(items) - 1) / 2) * 0.24
            if c < 3:
                axb.scatter([x], [y], s=230, color=RED, lw=0, zorder=3)
                axb.text(
                    x, y, str(it), ha="center", va="center", fontsize=8, color="white", zorder=4
                )
            else:
                axb.scatter([x], [y], s=230, facecolor="white", edgecolor=RED, lw=1.0, zorder=3)
        if c == 3 and items:
            axb.text(
                c, y - 0.36, ",\n".join(items), ha="center", va="top", fontsize=8.4, color=SOFT
            )
for c, lab in enumerate(cols):
    axb.text(c, 3.6, lab, ha="center", va="bottom", fontsize=10, color=SOFT)
axb.plot([2.5, 2.5], [-0.5, 4.2], color="#c8c8c8", lw=0.8, ls=(0, (3, 3)))
axb.text(
    1.0, -0.85, "filled: fixed, each now a regression test", ha="center", fontsize=9, color=SOFT
)
axb.set_xlim(-1.45, 3.55)
axb.set_ylim(-1.0, 4.3)
axb.axis("off")

# ------------------------------------------------------------------ panel c
fig.text(0.45, 0.425, r"$\mathbf{c}$  Type I error under the null", fontsize=12, va="top")
rows = [
    ("drift", "PSI, $n=50$", 98, 5),
    ("drift", "PSI, $n=200$", 37, 5.5),
    ("drift", "KS, 0.01 SD at $n=10^6$", 100, 0),
    ("judge", "subgroup gap, 2 groups of 30", 32, 2.3),
    ("judge", "subgroup gap, 8 groups of 25", 99, 1.7),
    ("judge", "ECE, $n=30$", 98, 5),
    ("judge", "ECE, $n=100$", 51, 2.7),
    ("reward", "divergence, 100 steps of 10", 34.5, 1),
    ("reward", "divergence, 5-item first step", 44.5, 0),
]
axc = fig.add_axes((0.66, 0.065, 0.32, 0.32))
colors = dict(MODULES)
for i, (mod, lab, before, after) in enumerate(rows):
    y = len(rows) - 1 - i
    axc.plot([after, before], [y, y], color="#cfcfcf", lw=2.2, solid_capstyle="round", zorder=1)
    axc.scatter([before], [y], s=34, color=RED, zorder=3)
    axc.scatter([after], [y], s=34, color=BLUE, zorder=3)
    axc.text(-6, y, lab, ha="right", va="center", fontsize=9.2)
    axc.add_patch(Rectangle((-4.5, y - 0.3), 2.2, 0.6, color=colors[mod], lw=0, clip_on=False))
axc.axvline(5, color=INK, lw=0.8, ls=(0, (3, 2)))
axc.text(5, len(rows) - 0.25, r"$\alpha=5\%$", ha="center", va="bottom", fontsize=9)
axc.scatter([], [], s=34, color=RED, label="v0.2.0 rule")
axc.scatter([], [], s=34, color=BLUE, label="current test")
axc.legend(frameon=False, loc="lower right", fontsize=9, handletextpad=0.3, borderaxespad=0.1)
axc.set_xlim(0, 102)
axc.set_ylim(-0.6, len(rows) - 0.2)
axc.set_yticks([])
axc.set_xticks([0, 25, 50, 75, 100])
axc.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=9)
for side in ("top", "right", "left"):
    axc.spines[side].set_visible(False)
axc.spines["bottom"].set_color("#555555")
axc.set_xlabel("Type I error rate (share of null runs flagged)", fontsize=10)

out = os.path.join(os.path.dirname(__file__), "..", "_static", "study_design.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", os.path.normpath(out))
