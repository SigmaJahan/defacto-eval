"""Tables and figures from the study outputs in validation/results/study.

    ../defacto-verifier/.venv/bin/python validation/experiments/make_tables.py

Reads only the JSON outputs, so it runs in seconds and needs no rerun of a
simulation. Writes Markdown and LaTeX (booktabs) tables to
validation/results/study/tables/ and figures (PDF and PNG) to
validation/results/study/figures/. Rates are percentages, with the Wilson
95% interval where a table has room for it.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS  # noqa: E402

TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
NS = ("30", "100", "300", "1000")
# Categorical slots 1 to 4 of the validated default palette, in fixed order.
# Markers and line styles repeat the identity for grayscale print.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
MARKERS = ("o", "s", "^", "D")
STYLES = ("-", "--", "-.", ":")


def load(name: str) -> dict:
    with open(os.path.join(RESULTS, f"{name}.json")) as fh:
        return json.load(fh)


def pct(cell: dict, ci: bool = False) -> str:
    s = f"{100 * cell['rate']:.1f}"
    if ci:
        s += f" [{100 * cell['lo']:.1f}, {100 * cell['hi']:.1f}]"
    return s


def pooled(cells: list[dict]) -> dict:
    from common import rate_cell

    k = sum(c["k"] for c in cells)
    n = sum(c["n_seeds"] for c in cells)
    return rate_cell([True] * k + [False] * (n - k))


def write_table(name: str, caption: str, header: list[str], rows: list[list[str]]) -> str:
    os.makedirs(TABLES, exist_ok=True)
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |"]
    md.append("|" + "|".join("---" for _ in header) + "|")
    md += ["| " + " | ".join(r) + " |" for r in rows]
    with open(os.path.join(TABLES, f"{name}.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")

    def tex(s: str) -> str:
        return s.replace("%", r"\%").replace("_", r"\_").replace("≥", r"$\geq$")

    cols = "l" + "r" * (len(header) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        rf"\caption{{{tex(caption)}}}",
        rf"\label{{tab:{name}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(tex(h) for h in header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(tex(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES, f"{name}.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return "\n".join(md)


RULE_LABEL = {
    "psi_0.1": "PSI ≥ 0.1",
    "psi_0.25": "PSI ≥ 0.25",
    "ks_scipy": "scipy KS (default)",
    "ks_asymptotic": "scipy KS (asymptotic)",
    "ad_scipy": "scipy Anderson-Darling",
    "psi_test": "PSI, simulated null",
    "defacto_psi": "PSI ≥ 0.1 and simulated null",
    "defacto_ks": "KS, permutation p",
    "defacto_ks_flagged": "KS, permutation p and D ≥ 0.1",
    "ece_0.05": "ECE ≥ 0.05",
    "ece_0.10": "ECE ≥ 0.10",
    "defacto_ece": "ECE, resampling test",
    "defacto_ece_equal_mass": "ECE test, equal-mass bins",
    "report_ece": "report, medium or high",
    "gap_0.05": "raw gap ≥ 0.05",
    "gap_0.10": "raw gap ≥ 0.10",
    "pairwise_z": "pairwise z, uncorrected",
    "defacto_gap": "max-gap permutation test",
}
FAMILY_LABEL = {
    "drift_continuous": "Drift, continuous",
    "drift_likert": "Drift, 5-point",
    "calibration": "Calibration",
    "calibration_discrete": "Calibration, verbalized",
    "subgroup": "Subgroup gap",
}
POWER_EFFECT = {
    "drift_continuous": "0.2",
    "drift_likert": "0.2",
    "calibration": "0.05",
    "calibration_discrete": "0.05",
    "subgroup": "0.1",
}


def error_rate_tables(er: dict) -> list[str]:
    out = []
    rows = []
    for fam, cells in er["cells"].items():
        for rule in cells["30"]["0.0"]:
            rows.append(
                [FAMILY_LABEL[fam], RULE_LABEL[rule]] + [pct(cells[n]["0.0"][rule]) for n in NS]
            )
    out.append(
        write_table(
            "false_alarms",
            "False alarm rate (%) with no planted problem, alpha 0.05, 1,000 seeds per cell",
            ["Test", "Rule"] + [f"n = {n}" for n in NS],
            rows,
        )
    )
    rows = []
    for fam, cells in er["cells"].items():
        eff = POWER_EFFECT[fam]
        for rule in cells["30"][eff]:
            rows.append(
                [f"{FAMILY_LABEL[fam]} ({eff})", RULE_LABEL[rule]]
                + [pct(cells[n][eff][rule]) for n in NS]
            )
    out.append(
        write_table(
            "power",
            "Detection rate (%) of a planted problem: a 0.2 SD shift, a 0.05 overconfidence gap, "
            "one group 0.1 less accurate. 1,000 seeds per cell",
            ["Test (effect)", "Rule"] + [f"n = {n}" for n in NS],
            rows,
        )
    )
    return out


def mde_table(de: dict) -> str:
    label = {
        "drift_continuous/defacto_ks": ("KS drift, continuous", "SD"),
        "drift_likert/defacto_ks": ("KS drift, 5-point", "latent SD"),
        "drift_continuous/psi_test": ("PSI test, continuous", "SD"),
        "drift_continuous/defacto_psi": ("PSI ≥ 0.1 and test, continuous", "SD"),
        "calibration/defacto_ece": ("ECE test", "overconfidence gap"),
        "calibration_discrete/defacto_ece": ("ECE test, verbalized", "overconfidence gap"),
        "subgroup/defacto_gap": ("Max-gap test, 4 groups", "accuracy drop"),
    }
    rows = []
    for key, cells in de["cells"].items():
        name, unit = label.get(key, (key, ""))
        rows.append([name, unit] + [f"{cells[n]['mde']:.2f}" for n in NS])
    return write_table(
        "detectable_effect",
        "Smallest effect detected with 80% power at alpha 0.05 (bisection, 400 replicates per step)",
        ["Test", "Effect unit"] + [f"n = {n}" for n in NS],
        rows,
    )


def contamination_tables(g: dict) -> list[str]:
    edits = ("verbatim", "synonym_10pct", "synonym_20pct", "number_change", "sentence_reorder")
    edit_label = {
        "verbatim": "verbatim",
        "synonym_10pct": "10% words replaced",
        "synonym_20pct": "20% words replaced",
        "number_change": "numbers changed",
        "sentence_reorder": "sentences reordered",
    }
    methods = {
        "ngram13_any": "13-gram, any match",
        "defacto_noalign": "n-gram coverage, filtered",
        "defacto_level08": "+ aligned coverage, level 0.8",
        "defacto": "+ aligned coverage, level 0.6",
    }
    rows = []
    for fmt in ("raw", "template"):
        for m, ml in methods.items():
            clean = g["cells"][f"{fmt}/{m}/n100/rho0.0/none"]["flag"]
            excl = g["cells"][f"{fmt}/{m}/n100/rho0.0/none_excl_reused"]["flag"]
            rows.append(
                [f"{fmt}: {ml}", pct(clean), pct(excl)]
                + [pct(g["cells"][f"{fmt}/{m}/n100/rho0.01/{e}"]["flag"]) for e in edits]
            )
    out = [
        write_table(
            "contamination_sets",
            "GSM8K test sets of 100 items flagged as contaminated (%), clean and with 1% planted "
            "copies of train items, 500 draws per cell",
            ["Format: method", "clean", "clean, 5 reused items removed"]
            + [edit_label[e] for e in edits],
            rows,
        )
    ]
    rows = []
    for fmt in ("raw", "template"):
        for m, ml in methods.items():
            s = g["per_item_summary"][f"{fmt}/{m}"]
            rows.append(
                [f"{fmt}: {ml}", f"{100 * s['clean_items_called_dirty']:.2f}"]
                + [f"{100 * s[f'recall_{e}']:.1f}" for e in edits]
            )
    out.append(
        write_table(
            "contamination_items",
            "Item level: clean GSM8K test items called copies (%) and planted copies found at "
            "the method's level (%)",
            ["Format: method", "clean called copy"] + [edit_label[e] for e in edits],
            rows,
        )
    )
    return out


def verifier_table(vc: dict) -> str:
    rows = []
    specs = [
        ("judge_bias", False, "Subgroup gap, none in full data"),
        ("judge_bias", True, "Subgroup gap, present in full data"),
        ("judge_calibration", False, "Calibration, low in full data"),
        ("judge_calibration", True, "Calibration, medium+ in full data"),
    ]
    for finding, fires, label in specs:
        for n in ("30", "100", "300"):
            cells = [
                v[finding]
                for k, v in vc["sub_judge"].items()
                if k.endswith(f"/n{n}") and finding in v and v[finding]["full_set_fires"] == fires
            ]
            if not cells:
                continue
            rows.append(
                [label, n]
                + [pct(pooled([c[x] for c in cells])) for x in ("v020", "fixed")]
                + [
                    pct(pooled([c[x] for c in cells]))
                    for x in ("v020_agrees_with_full", "fixed_agrees_with_full")
                ]
            )
    for finding, label in (
        ("drift_population", "PSI, same-source halves"),
        ("drift_two-sample", "KS, same-source halves"),
    ):
        for n in ("30", "100", "300"):
            cells = [
                v[finding]
                for k, v in vc["sub_drift"].items()
                if "/null/" in k and k.endswith(f"/n{n}")
            ]
            rows.append(
                [label, n]
                + [pct(pooled([c[x] for c in cells])) for x in ("v020", "fixed")]
                + ["", ""]
            )
    return write_table(
        "verifier_subsets",
        "Claim verifier, random subsets of n items (200 per cell, pooled over models and sets): "
        "findings rated medium or high (%) and agreement with the full-data verdict (%)",
        ["Finding", "n", "fires, 0.2.0", "fires, fixed", "agrees, 0.2.0", "agrees, fixed"],
        rows,
    )


def scifact_table(fixed: dict) -> str:
    by_model: dict[str, list] = {}
    for key, cell in fixed["cells"].items():
        model = key.split("/", 1)[1]
        nums = next(f for f in cell["judge"] if f["type"] == "_numbers")
        sev = {f["type"]: f["severity"] for f in cell["judge"] if f["type"] != "_numbers"}
        drift = next(f for f in cell["drift_from_mnli_matched"] if f["type"] == "_numbers")
        by_model.setdefault(model, []).append((cell["accuracy"], nums, sev, drift))
    rows = []
    for model, runs in by_model.items():
        acc = [r[0] for r in runs]
        kap = [r[1]["kappa"] for r in runs]
        ece_ = [r[1]["ece"] for r in runs]
        pmax = max(r[1]["ece_p"] for r in runs)
        ksd = [r[3]["ks_d"] for r in runs]
        cal = "/".join(sorted({r[2]["judge_calibration"] for r in runs}))
        conf = "/".join(sorted({r[2]["judge_confident_errors"] for r in runs}))
        rows.append(
            [
                model,
                f"{np.mean(acc):.3f}",
                f"{np.mean(kap):.2f}",
                f"{min(ece_):.2f}-{max(ece_):.2f}",
                f"{pmax:.3f}",
                cal,
                conf,
                f"{min(ksd):.2f}-{max(ksd):.2f}",
            ]
        )
    return write_table(
        "scifact",
        "Claim verifier on SciFact (339 pairs), 3 seeds: mean accuracy and kappa, ECE range, "
        "largest ECE p-value, severities, and KS D of confidence from MNLI matched",
        ["Model", "accuracy", "kappa", "ECE", "max p", "calibration", "confident errors", "KS D"],
        rows,
    )


def kappa_table(k: dict) -> str:
    rows = []
    for K in ("K=5", "K=10", "K=30", "K=100"):
        c = k["clustered"][K]
        rows.append(
            [K.replace("K=", "")]
            + [
                f"{100 * c[m]['coverage']:.1f}"
                for m in ("iid_bootstrap_bca", "cluster_bootstrap_bca")
            ]
        )
    for name, label in (
        ("balanced_3class", "3 classes, balanced"),
        ("imbalanced_binary_prev0.1", "binary, prevalence 0.1"),
        ("high_kappa_binary", "binary, kappa 0.9"),
    ):
        for n in ("n=30", "n=100", "n=1000"):
            rows.append([f"{label}, {n}", f"{100 * k[name][n]['bca']['coverage']:.1f}", ""])
    return write_table(
        "kappa_coverage",
        "Coverage (%) of 95% kappa intervals. Top: clustered data, clusters of 10 items, "
        "iid against cluster BCa bootstrap, 1,000 data sets per cell. Bottom: unclustered data, "
        "BCa, 2,000 data sets per cell (1,000 at n=1000)",
        ["Clusters or setting", "iid BCa", "cluster BCa"],
        rows,
    )


def familywise_table(fw: dict) -> str:
    rows = []
    rules = (
        ("thresholds", "thresholds"),
        ("defacto", "tests, uncorrected"),
        ("defacto_holm", "tests, Holm"),
        ("report", "report"),
        ("report_holm", "report, family_alpha 0.05"),
    )
    for scen in ("clean", "drift", "calibration"):
        for rule, label in rules:
            for n in NS:
                c = fw["cells"][scen][n]
                if f"{rule}/false_alarm" not in c:
                    continue
                row = [
                    scen,
                    label,
                    n,
                    pct(c[f"{rule}/false_alarm"], ci=True),
                    f"{c[f'{rule}/mean_false']:.2f}",
                ]
                row.append(pct(c[f"{rule}/detected"]) if f"{rule}/detected" in c else "")
                rows.append(row)
    return write_table(
        "audit_familywise",
        f"Full audit of {fw['design']['n_tests']} tests: audits with at least one false alarm (%), "
        "mean false alarms per audit, and detection of the one planted problem (%). "
        f"{fw['meta']['n_seeds']:,} seeds per cell",
        ["Scenario", "Rule", "n", "any false alarm", "mean false", "detected"],
        rows,
    )


def figure_false_alarms(er: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("drift_continuous", ("defacto_psi", "psi_0.1", "psi_0.25"), "Drift (PSI)"),
        ("calibration", ("defacto_ece", "ece_0.05", "ece_0.10"), "Calibration (ECE)"),
        ("subgroup", ("defacto_gap", "gap_0.05", "gap_0.10", "pairwise_z"), "Subgroup gap"),
    )
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True, layout="constrained")
    x = np.array([int(n) for n in NS])
    for ax, (fam, rules, title) in zip(axes, panels, strict=True):
        for i, rule in enumerate(rules):
            c = [er["cells"][fam][n]["0.0"][rule] for n in NS]
            y = np.array([v["rate"] for v in c])
            lo = np.clip(y - np.array([v["lo"] for v in c]), 0, None)
            hi = np.clip(np.array([v["hi"] for v in c]) - y, 0, None)
            ax.errorbar(
                x,
                y,
                yerr=[lo, hi],
                color=COLORS[i],
                marker=MARKERS[i],
                linestyle=STYLES[i],
                linewidth=1.5,
                markersize=4,
                capsize=2,
                label=RULE_LABEL[rule],
            )
        ax.axhline(0.05, color="#888888", linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("n")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.minorticks_off()
        ax.legend(
            frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1
        )
    axes[0].set_ylabel("false alarm rate")
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURES, f"false_alarms.{ext}"), dpi=200)
    plt.close(fig)


REAL_CONTROLS = (
    ("drift_halves", "Drift: two random halves of MNLI", "none"),
    ("drift_mismatched", "Drift: MNLI matched to mismatched", "negligible, D 0.01-0.04"),
    ("drift_anli", "Drift: MNLI to ANLI R1", "real, D 0.09-0.51"),
    ("calibration_resampled", "Calibration: outcomes drawn from confidence", "none"),
    ("calibration_recalibrated", "Calibration: isotonic fit outside the draw", "residual only"),
    ("calibration_raw", "Calibration: raw MNLI confidence", "real, ECE 0.03-0.28"),
    ("subgroup_shuffled", "Subgroup: MNLI genres shuffled", "none"),
    ("subgroup_genres", "Subgroup: MNLI genres", "small, gap 0.02-0.07"),
    ("subgroup_hans", "Subgroup: HANS heuristics", "real, gap 0.14-0.37"),
)
REAL_RULES = {
    "drift": (
        "psi_0.1",
        "psi_0.25",
        "ks_scipy",
        "psi_test",
        "defacto_psi",
        "defacto_ks",
        "defacto_ks_flagged",
    ),
    "calibration": ("ece_0.05", "ece_0.10", "defacto_ece", "report_ece"),
    "subgroup": ("gap_0.05", "gap_0.10", "pairwise_z", "defacto_gap"),
}


def real_controls_table(rc: dict) -> str:
    rows = []
    for key, label, truth in REAL_CONTROLS:
        cells = rc["cells"][key]
        for rule in REAL_RULES[key.split("_")[0]]:
            rows.append([label, truth, RULE_LABEL[rule]] + [pct(cells[n][rule]) for n in NS])
    return write_table(
        "real_controls",
        "Real verifier predictions (4 models, 3 seeds): flag rate (%) by control. Where the "
        "problem is none, every flag is a false alarm. 2,000 draws per cell",
        ["Control", "Problem in full data", "Rule"] + [f"n = {n}" for n in NS],
        rows,
    )


def ece_validity_table(v: dict) -> str:
    label = {
        "resampled": "fresh outcomes from confidence (exact null)",
        "fixed_pool_4900": "fixed calibrated pool of 4,900",
        "fixed_pool_9800": "fixed calibrated pool of 9,800",
        "isotonic_refit": "real outcomes, isotonic fit outside the draw",
    }
    rows = []
    for d, by_n in v["cells"].items():
        for n, c in by_n.items():
            rows.append(
                [label[d], n, f"{c['draws']:,}"]
                + [f"{100 * c[f'reject_{a}']:.2f}" for a in ("0.01", "0.05", "0.1")]
                + [f"{c['ks_uniform_p']:.2g}"]
            )
    return write_table(
        "ece_null_validity",
        "ECE test on real MNLI confidences: rejection rate (%) at three levels and a "
        "Kolmogorov-Smirnov test of p-value uniformity",
        ["Design", "n", "draws", "at 0.01", "at 0.05", "at 0.10", "uniform p"],
        rows,
    )


def main() -> None:
    er = load("error_rates")
    parts = error_rate_tables(er)
    parts.append(mde_table(load("detectable_effect")))
    parts += contamination_tables(load("gsm8k_contamination"))
    parts.append(verifier_table(load("verifier_compare")))
    parts.append(scifact_table(load("scifact_audit_fixed")))
    parts.append(kappa_table(load("kappa_coverage")))
    if os.path.exists(os.path.join(RESULTS, "audit_familywise.json")):
        parts.append(familywise_table(load("audit_familywise")))
    if os.path.exists(os.path.join(RESULTS, "real_controls.json")):
        parts.append(real_controls_table(load("real_controls")))
    if os.path.exists(os.path.join(RESULTS, "ece_null_validity.json")):
        parts.append(ece_validity_table(load("ece_null_validity")))
    figure_false_alarms(er)
    with open(os.path.join(TABLES, "all_tables.md"), "w") as fh:
        fh.write("\n\n".join(parts) + "\n")
    print(TABLES, FIGURES)


if __name__ == "__main__":
    main()
