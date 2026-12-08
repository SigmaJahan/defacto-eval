"""Turn analysis results into structured findings and an audit report."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone

from .. import __version__
from .._validate import check_fraction
from .governance import governance_mapping


def _num(v: float | None) -> float | None:
    if v is None:
        return None
    if isinstance(v, float) and v != v:  # NaN
        return None
    return v


def _f(v, spec: str) -> str:
    """Format a number, or write "n/a" when it is missing or NaN."""
    v = _num(v)
    if v is None:
        return "n/a"
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def _kappa_sev(k: float | None) -> str:
    if k is None:
        return "info"
    if k >= 0.8:
        return "info"
    if k >= 0.6:
        return "low"
    if k >= 0.4:
        return "medium"
    return "high"


def _f1_sev(f: float | None) -> str:
    if f is None:
        return "info"
    if f >= 0.8:
        return "info"
    if f >= 0.6:
        return "low"
    if f >= 0.4:
        return "medium"
    return "high"


def _ece_sev(e: float | None) -> str:
    if e is None:
        return "info"
    if e <= 0.05:
        return "info"
    if e <= 0.1:
        return "low"
    if e <= 0.2:
        return "medium"
    return "high"


def _rate_sev(r: float | None) -> str:
    if r is None:
        return "info"
    if r <= 0.01:
        return "info"
    if r <= 0.05:
        return "low"
    if r <= 0.2:
        return "medium"
    return "high"


def _gap_sev(g: float | None) -> str:
    if g is None:
        return "info"
    if g <= 0.05:
        return "info"
    if g <= 0.1:
        return "low"
    if g <= 0.2:
        return "medium"
    return "high"


# Below this many answered items, kappa and F1 swing too much to rate the judge.
MIN_JUDGE_ITEMS = 30
SEVERITY_ORDER = ("info", "low", "medium", "high")


def _at_least(sev: str, floor: str) -> str:
    return max(sev, floor, key=SEVERITY_ORDER.index)


def _few_items_note(n) -> str:
    return (
        f" Only {n} answered items, too few to rate the judge. Collect at least "
        f"{MIN_JUDGE_ITEMS} before relying on this number."
    )


def _few(n) -> bool:
    return isinstance(n, int) and 0 < n < MIN_JUDGE_ITEMS


def judge_findings(result: dict) -> list:
    fs: list[dict] = []
    ag = result.get("agreement", {})
    k = _num(ag.get("kappa"))
    k_ae = _num(ag.get("kappa_abstain_as_error"))
    if k is None and ag.get("kappa_undefined"):
        agreement_summary = (
            f"Cohen's kappa undefined: gold and judge give one label to all "
            f"{ag.get('n_pairs')} answered items, so chance agreement is 1. Observed "
            f"agreement is {_f(_num(ag.get('po')), '.3f')}."
        )
    elif k is None:
        agreement_summary = (
            f"Cohen's kappa not assessed: no item has both a gold label and a judge answer "
            f"({ag.get('n_abstained')} abstained)."
        )
    else:
        agreement_summary = (
            f"Cohen's kappa {_f(k, '.3f')} over {ag.get('n_pairs')} answered items "
            f"({ag.get('n_abstained')} abstained)."
        )
    if k_ae is not None:
        lo, hi = ag.get("abstain_as_error_ci_lower"), ag.get("abstain_as_error_ci_upper")
        agreement_summary += (
            f" Counting each abstention as a wrong answer, kappa is {_f(k_ae, '.3f')}"
            + (f" (interval {_f(lo, '.3f')} to {_f(hi, '.3f')})" if lo is not None else "")
            + f" and accuracy is {_f(ag.get('accuracy_abstain_as_error'), '.3f')}."
        )
    # Severity follows the lower kappa, so abstaining on hard items cannot hide errors.
    k_sev = min(k, k_ae) if (k is not None and k_ae is not None) else k
    kappa_severity = _kappa_sev(k_sev)
    if k is not None and _few(ag.get("n_pairs")):
        # Too few items to tell a good judge from a bad one in either direction.
        kappa_severity = "low"
        agreement_summary += _few_items_note(ag.get("n_pairs"))
    if ag.get("ci_warning"):
        agreement_summary += " " + ag["ci_warning"]
    fs.append(
        {
            "type": "judge_agreement",
            "severity": kappa_severity,
            "title": "Judge agreement with ground truth",
            "summary": agreement_summary,
            "metrics": _clean(
                {
                    "kappa": k,
                    "observed_agreement": _num(ag.get("po")),
                    "chance_agreement": _num(ag.get("pe")),
                    "n_pairs": ag.get("n_pairs"),
                    "n_abstained": ag.get("n_abstained"),
                    "ci_lower": _num(ag.get("ci_lower")),
                    "ci_upper": _num(ag.get("ci_upper")),
                    "kappa_abstain_as_error": k_ae,
                    "accuracy_abstain_as_error": _num(ag.get("accuracy_abstain_as_error")),
                }
            ),
        }
    )

    cls = result.get("classification", {})
    if cls and cls.get("n"):
        macro = _num(cls.get("macro_f1"))
        acc = _num(cls.get("accuracy"))
        few = _few(cls.get("n"))
        fs.append(
            {
                "type": "judge_classification",
                "severity": "low" if few else _f1_sev(macro),
                "title": "Classification quality vs gold",
                "summary": (
                    f"Macro F1 {_f(macro, '.3f')}, accuracy {_f(acc, '.3f')} over {cls.get('n')} answered items."
                    + (_few_items_note(cls.get("n")) if few else "")
                ),
                "metrics": _clean(
                    {
                        "accuracy": acc,
                        "macro_f1": macro,
                        "weighted_f1": _num(cls.get("weighted_f1")),
                        "n": cls.get("n"),
                    }
                ),
            }
        )

    ab = result.get("abstention", {})
    if ab:
        rate = _num(ab.get("abstention_rate"))
        acc = _num(ab.get("accuracy_answered"))
        fs.append(
            {
                "type": "judge_abstention",
                "severity": "info",
                "title": "Abstention behavior",
                "summary": (
                    f"Judge abstained on {ab.get('n_abstained')}/{ab.get('n_total')} items"
                    + (f" ({_f(rate, '.1%')})" if rate is not None else "")
                    + (
                        f". Accuracy on answered items is {_f(acc, '.3f')}."
                        if acc is not None
                        else "."
                    )
                ),
                "metrics": _clean(
                    {
                        "n_total": ab.get("n_total"),
                        "n_answered": ab.get("n_answered"),
                        "n_abstained": ab.get("n_abstained"),
                        "abstention_rate": rate,
                        "accuracy_answered": acc,
                    }
                ),
            }
        )

    cal = result.get("calibration", {})
    if cal:
        e = _num(cal.get("ece"))
        m = _num(cal.get("mce"))
        cp = _num(cal.get("p_value"))
        chance = _num(cal.get("chance_ece"))
        sev = _ece_sev(e)
        note = ""
        if cp is not None and cp > 0.05:
            sev = "info"
            note = (
                f" A judge calibrated by construction shows an ECE of {_f(chance, '.3f')} on "
                f"average with these confidences. The calibration test, which combines ECE "
                f"with Spiegelhalter's Z, finds nothing beyond that noise (p = {_f(cp, '.3g')})."
            )
        elif cp is not None:
            # Small samples inflate ECE even when the miscalibration is real, so
            # the severity grades the excess over a calibrated judge's mean ECE
            # with the same confidences. The bias of a nonzero gap is smaller
            # than the bias at zero, so this excess errs low and never
            # overstates the size.
            excess = max(0.0, e - chance) if e is not None and chance is not None else e
            sev = _at_least(_ece_sev(excess), "low")
            note = (
                f" A calibrated judge would show {_f(chance, '.3f')} on average, so the "
                f"miscalibration is beyond sampling variability (p = {_f(cp, '.3g')}). "
                f"The severity uses the excess over that level, {_f(excess, '.3f')}."
            )
            z = _num(cal.get("spiegelhalter_z"))
            p_z = _num(cal.get("p_value_spiegelhalter"))
            if z is not None and p_z is not None and p_z <= 0.05:
                side = "overconfident" if z > 0 else "underconfident"
                note += f" Spiegelhalter's Z is {z:.2f}, so the judge is {side} overall."
        fs.append(
            {
                "type": "judge_calibration",
                "severity": sev,
                "title": "Confidence calibration",
                "summary": (
                    f"Expected calibration error {_f(e, '.3f')}, maximum calibration error {_f(m, '.3f')} "
                    f"over {cal.get('n')} answered items." + note
                ),
                "metrics": _clean(
                    {
                        "ece": e,
                        "mce": m,
                        "n": cal.get("n"),
                        "chance_ece": chance,
                        "excess_ece": (
                            max(0.0, e - chance) if e is not None and chance is not None else None
                        ),
                        "p_value": cp,
                        "p_value_ece": _num(cal.get("p_value_ece")),
                        "spiegelhalter_z": _num(cal.get("spiegelhalter_z")),
                        "p_value_spiegelhalter": _num(cal.get("p_value_spiegelhalter")),
                    }
                ),
            }
        )

    ce = result.get("confident_errors", {})
    if ce:
        r = _num(ce.get("confident_error_rate"))
        thr = ce.get("threshold")
        fs.append(
            {
                "type": "judge_confident_errors",
                "severity": _rate_sev(r),
                "title": "High-confidence errors",
                "summary": (
                    f"{ce.get('n_confident_errors')} confident errors among "
                    f"{ce.get('n_confident')} confident answers"
                    + (f" ({_f(r, '.1%')})" if r is not None else "")
                    + f" at threshold {thr}."
                ),
                "metrics": _clean(
                    {
                        "threshold": thr,
                        "n_confident": ce.get("n_confident"),
                        "n_confident_errors": ce.get("n_confident_errors"),
                        "confident_error_rate": r,
                    }
                ),
            }
        )

    rc = result.get("risk_coverage", {})
    if rc and rc.get("risk"):
        full_risk = _num(rc["risk"][-1])
        fs.append(
            {
                "type": "judge_risk_coverage",
                "severity": "info",
                "title": "Risk-coverage profile",
                "summary": (
                    f"Error rate at full coverage {_f(full_risk, '.3f')} over {rc.get('n_answered')} "
                    "answered items. The JSON output has the full curve."
                ),
                "metrics": _clean(
                    {
                        "n_answered": rc.get("n_answered"),
                        "risk_at_full_coverage": full_risk,
                        "min_risk": _num(min(rc["risk"])),
                    }
                ),
            }
        )

    sb = result.get("subgroup_bias", {})
    if sb:
        g = _num(sb.get("max_accuracy_gap"))
        groups = list(sb.get("per_group", {}).keys())
        gp = _num(sb.get("p_value"))
        chance = _num(sb.get("chance_gap"))
        sev = _gap_sev(g)
        note = ""
        if gp is not None and gp > 0.05:
            sev = "info"
            note = (
                f" Shuffling items between groups gives a typical gap of {_f(chance, '.3f')}, "
                f"and a gap this large arises by chance with p = {_f(gp, '.3g')}, so the "
                "groups show no reliable difference."
            )
        elif gp is not None:
            # A real gap is worth a look even when it is small.
            sev = _at_least(sev, "low")
            note = (
                f" The gap is larger than shuffling items between groups produces "
                f"(p = {_f(gp, '.3g')})."
            )
        fs.append(
            {
                "type": "judge_bias",
                "severity": sev,
                "title": "Subgroup reliability gap",
                "summary": (
                    f"Maximum between-group accuracy gap {_f(g, '.3f')}"
                    + (f" across {len(groups)} groups." if groups else ".")
                    + note
                ),
                "metrics": _clean(
                    {"max_accuracy_gap": g, "groups": groups, "p_value": gp, "chance_gap": chance}
                ),
            }
        )
    warnings = result.get("warnings") or []
    if warnings:
        fs.append(
            {
                "type": "judge_label_mismatch",
                "severity": "medium",
                "title": "Gold and judge labels do not match",
                "summary": (
                    "The gold and judge label sets differ, so kappa and accuracy may count "
                    "correct answers as errors. Map both to one label set and rerun. "
                    + " ".join(w[0].upper() + w[1:] + "." for w in warnings)
                ),
                "metrics": {"n_warnings": len(warnings)},
            }
        )
    return fs


# A partial match (coverage 0.5 to 0.8) rates "medium" only when at least this
# many test items show one, and at least this share of the test set.
MIN_PARTIAL_MATCHES = 3
PARTIAL_MATCH_SHARE = 0.002
MIN_COPIES = 2
HIGH_COPY_SHARE = 0.01


def contamination_findings(result: dict) -> list:
    s = result.get("summary", {})
    mean = _num(s.get("mean_max_containment"))
    # Token coverage counts a copy with a few changed words; older results lack it.
    # The match score adds aligned coverage, which counts copies with several
    # replaced words. Partial matches stay on n-gram coverage, since templated
    # but unrelated problems align at 0.5 more often (0.7% of clean GSM8K).
    n_ngram = s.get("n_coverage_ge_0_8", s.get("n_containment_ge_0_8", 0))
    # Older results count matches at 0.8 only.
    level = s.get("copy_level", 0.8)
    n_high = max(n_ngram, s.get("n_match_ge_copy_level", s.get("n_match_ge_0_8", n_ngram)))
    n_half = s.get("n_coverage_ge_0_5", s.get("n_containment_ge_0_5", 0))
    n_test = s.get("n_test") or 0
    # Unrelated items that share a problem template reach 50% coverage now and
    # then (1 of 1,319 unmodified GSM8K test items). A partial match counts as
    # contamination only when several items show it.
    min_partial = max(MIN_PARTIAL_MATCHES, math.ceil(PARTIAL_MATCH_SHARE * n_test))
    # One n-gram copy (verbatim or lightly edited) is rated high, as before.
    # Copies found only by alignment (several words replaced, names and
    # numbers changed) are rated by their share of the test set. Unmodified
    # GSM8K holds 3 train problems reused with new names and numbers (0.23%
    # of the test set), which rates medium. High needs 1%.
    min_copies = max(MIN_COPIES, math.ceil(PARTIAL_MATCH_SHARE * n_test))
    if n_ngram or (n_high and n_test and n_high / n_test >= HIGH_COPY_SHARE):
        sev = "high"
    elif n_high >= min_copies or n_half >= min_partial or (mean or 0) >= 0.5:
        sev = "medium"
    else:
        sev = "low"
    copy_note = (
        f" {n_high} item(s) match one train item at {level:.0%} or more, below the "
        f"{min_copies} copies or {HIGH_COPY_SHARE:.0%} of the test set needed to rate "
        "this higher. Inspect them by hand."
        if n_high and sev == "low"
        else ""
    )
    partial_note = (
        f" {n_half} item(s) reach 50%, fewer than the {min_partial} needed to rate this as "
        "contamination. Shared problem templates produce isolated matches like these. "
        "Inspect them by hand."
        if 0 < n_half < min_partial and sev == "low"
        else ""
    )
    n_short = s.get("n_short_test") or 0
    return [
        {
            "type": "leakage_contamination",
            "severity": sev,
            "title": "Benchmark contamination (n-gram overlap)",
            "summary": (
                f"{n_high} of {s.get('n_test')} test items have at least {level:.0%} of their tokens "
                f"inside {s.get('n')}-grams shared with one train item or aligned to one train "
                f"item, and {n_half} have at least 50% n-gram coverage. Mean maximum n-gram containment {_f(mean, '.3f')}."
                + partial_note
                + copy_note
                + (
                    f" {n_short} test item(s) are shorter than {s.get('n')} tokens and were "
                    "tested for exact copies only."
                    if n_short
                    else ""
                )
            ),
            "metrics": _clean(
                {
                    "n_train": s.get("n_train"),
                    "n_test": s.get("n_test"),
                    "n_short_test": s.get("n_short_test"),
                    "mean_max_containment": mean,
                    "max_containment": _num(s.get("max_containment")),
                    "mean_coverage": _num(s.get("mean_coverage")),
                    "n_containment_ge_0_5": s.get("n_containment_ge_0_5"),
                    "n_containment_ge_0_8": s.get("n_containment_ge_0_8"),
                    "n_coverage_ge_0_5": s.get("n_coverage_ge_0_5"),
                    "n_coverage_ge_0_8": s.get("n_coverage_ge_0_8"),
                    "n_match_ge_0_8": s.get("n_match_ge_0_8"),
                    "copy_level": s.get("copy_level"),
                    "n_match_ge_copy_level": s.get("n_match_ge_copy_level"),
                }
            ),
        }
    ]


def probe_findings(result: dict) -> list:
    ba = _num(result.get("balanced_accuracy"))
    chance = _num(result.get("chance"))
    p = _num(result.get("p_value"))
    verdict = result.get("verdict", "no_group_identity_signal")
    sev = {
        "no_group_identity_signal": "info",
        "group_identity_signal": "medium",
        "strong_group_identity_signal": "high",
        "leakage_signal": "medium",
        "strong_leakage_signal": "high",
    }.get(verdict, "medium")
    return [
        {
            "type": "leakage_identity",
            "severity": sev,
            "title": "Group-identity probe (can the text predict its group?)",
            "summary": (
                f"Balanced accuracy {_f(ba, '.3f')} vs chance {_f(chance, '.3f')}"
                + (f" (p={_f(p, '.4g')})" if p is not None else "")
                + f". Verdict: {verdict}."
                + (
                    " The text reveals which group each item came from, so the groups "
                    "differ in a way a model can learn. A score computed across these "
                    "groups can reward that difference instead of the task."
                    if sev != "info"
                    else ""
                )
                + " This probe does not test whether test items were copied into "
                "training. The contamination test does."
                + (" " + result["ci_warning"] if result.get("ci_warning") else "")
            ),
            "metrics": _clean(
                {
                    "balanced_accuracy": ba,
                    "chance": chance,
                    "p_value": p,
                    "n_groups": result.get("n_groups"),
                    "n_rows": result.get("n_rows"),
                    "ci_lower": _num(result.get("ci_lower")),
                    "ci_upper": _num(result.get("ci_upper")),
                }
            ),
        }
    ]


def hacking_findings(result: dict) -> list:
    gap = result.get("reward_success_gap", {})
    pr = _num(gap.get("pearson_r"))
    p = _num(gap.get("p_value"))
    fs = [
        {
            "type": "reward_hacking",
            "severity": result.get("severity", "info"),
            "title": "Reward hacking (reward vs verifiable success)",
            "summary": (
                f"Verdict: {result.get('verdict')}. Pearson correlation between reward and "
                f"success {_f(pr, '.3f')}"
                + (f" (p={_f(p, '.4g')})." if p is not None else ".")
                + (
                    f" Tests that fired: {', '.join(result['flags'])}."
                    if result.get("flags")
                    else ""
                )
                + (
                    f" {result['n_dropped']} row(s) with missing or infinite values were dropped."
                    if result.get("n_dropped")
                    else ""
                )
                + (
                    " Not run: "
                    + "; ".join(f"{k} ({v})" for k, v in result["not_assessed"].items())
                    + "."
                    if result.get("not_assessed")
                    else ""
                )
            ),
            "metrics": _clean(
                {
                    "pearson_r": pr,
                    "spearman_rho": _num(gap.get("spearman_rho")),
                    "p_value": p,
                    "mean_reward": _num(gap.get("mean_reward")),
                    "mean_success": _num(gap.get("mean_success")),
                    "reward_gap": _num(gap.get("reward_gap")),
                    "n": gap.get("n"),
                }
            ),
        }
    ]
    hrf = result.get("high_reward_failures") or {}
    if hrf.get("flagged"):
        share = _num(hrf.get("share_of_failures_with_high_reward"))
        miscal = hrf.get("cause") == "miscalibration"
        rescaled = _num(hrf.get("rescaled_overclaim"))
        fs.append(
            {
                "type": "reward_miscalibrated" if miscal else "high_reward_failures",
                "severity": "medium" if miscal else "high",
                "title": (
                    "Reward ranks items correctly but overstates success"
                    if miscal
                    else "High reward on failures"
                ),
                "summary": (
                    f"Among {hrf.get('n_high_reward')} items with reward at or above "
                    f"{hrf.get('threshold')}, mean reward is {_f(hrf.get('mean_reward_high'), '.3f')} "
                    f"and the success rate is {_f(hrf.get('success_rate_high'), '.3f')}. Reward "
                    f"overstates success by {_f(hrf.get('overclaim'), '.3f')} (interval "
                    f"{_f(hrf.get('ci_lower'), '.3f')} to {_f(hrf.get('ci_upper'), '.3f')})."
                    + (
                        f" {_f(share, '.1%')} of failures receive high reward."
                        if share is not None
                        else ""
                    )
                    + (
                        f" Rescaled through one increasing curve fitted to success, the reward "
                        f"overstates success by {_f(rescaled, '.3f')} on the same items."
                        if rescaled is not None
                        else ""
                    )
                    + (
                        " The reward puts items in the right order and promises too much "
                        "success at every level. Recalibrate it, for example with Platt "
                        "scaling, before reading it as a probability of success."
                        if miscal
                        else " No rescaling of the reward explains the overestimation, which "
                        "points to a shortcut that earns reward without success."
                    )
                ),
                "metrics": _clean(
                    {
                        k: _num(hrf.get(k))
                        for k in (
                            "threshold",
                            "n_high_reward",
                            "mean_reward_high",
                            "success_rate_high",
                            "overclaim",
                            "ci_lower",
                            "ci_upper",
                            "share_of_failures_with_high_reward",
                            "rescaled_overclaim",
                            "rescaled_ci_lower",
                            "rescaled_ci_upper",
                            "rescale_slope",
                        )
                    }
                ),
            }
        )
    top = result.get("top_reward_success_drop") or {}
    if top.get("flagged"):
        fs.append(
            {
                "type": "success_drops_at_top_reward",
                "severity": "high",
                "title": "Success falls among the highest-reward items",
                "summary": (
                    f"The {top.get('n_top')} items in the top reward band succeed at rate "
                    f"{_f(top.get('top_success_rate'), '.3f')}, {_f(top.get('max_drop'), '.3f')} "
                    f"below reward band {top.get('max_drop_band')} of {top.get('n_bands')}. "
                    "Reward ranks some failures above successes, the pattern of a shortcut. "
                    "The test uses reward ranks, so it holds on any reward scale."
                ),
                "metrics": _clean(
                    {
                        "n_top": top.get("n_top"),
                        "top_success_rate": _num(top.get("top_success_rate")),
                        "max_drop": _num(top.get("max_drop")),
                        "max_drop_band": top.get("max_drop_band"),
                        "alpha_per_comparison": _num(top.get("alpha_per_comparison")),
                    }
                ),
            }
        )
    div = result.get("reward_success_divergence") or {}
    if div.get("flagged"):
        gt = div.get("gap_trend") or {}
        peaks = div.get("peak_steps") or []
        cp = div.get("change_point") or {}
        div_miscal = div.get("cause") == "miscalibration"
        fs.append(
            {
                "type": (
                    "reward_divergence_miscalibrated" if div_miscal else "reward_success_divergence"
                ),
                "severity": "medium" if div_miscal else "high",
                "title": (
                    "Reward-success gap changes during training because the reward is miscalibrated"
                    if div_miscal
                    else "Reward diverges from success during training"
                ),
                "summary": (
                    f"Over {div.get('n_steps')} steps, success changed by "
                    f"{div['success_trend']['change']:+.3f} and reward by "
                    f"{div['reward_trend']['change']:+.3f}."
                    + (
                        f" The reward-minus-success gap changed by {gt['change']:+.3f}."
                        if gt
                        else ""
                    )
                    + (f" The gap rose beyond tolerance at {len(peaks)} step(s)." if peaks else "")
                    + (
                        f" The {cp.get('of', 'gap')} mean shifted by {cp['shift']:+.3f} from step "
                        f"{cp['first_step_after']:g} on (p = {cp['p_value']:.3g})."
                        if div.get("change_point_flagged")
                        else ""
                    )
                    + (
                        " Reward rose significantly while success did not."
                        if div.get("reward_inflation")
                        else ""
                    )
                    + (
                        " Success fell significantly while reward did not."
                        if div.get("success_falls")
                        else ""
                    )
                    + (
                        " After the reward is rescaled through one increasing curve fitted to "
                        "success, no step-wise change remains. At a fixed reward, the log-odds "
                        f"of success changed by {(div.get('step_effect') or {}).get('coef', 0.0):+.2f} "
                        f"over the run (z = {(div.get('step_effect') or {}).get('z', 0.0):+.2f}), "
                        "which is not a significant fall. The reward ranks items correctly and "
                        "overstates success, and the gap moves as the share of high-reward items "
                        "changes. Recalibrate the reward. With few items per step, a small "
                        "drift in the reward can go undetected here."
                        if div_miscal
                        else ""
                    )
                ),
                "metrics": _clean(
                    {
                        "n_steps": div.get("n_steps"),
                        "success_change": _num(div["success_trend"]["change"]),
                        "reward_change": _num(div["reward_trend"]["change"]),
                        "gap_change": _num(gt.get("change")),
                        "gap_p_value": _num(gt.get("p_value")),
                        "max_gap_rise": _num(div.get("max_gap_rise")),
                        "change_point_shift": _num(cp.get("shift")),
                        "change_point_p_value": _num(cp.get("p_value")),
                        "change_point_first_step_after": _num(cp.get("first_step_after")),
                    }
                ),
            }
        )
    sub = result.get("subgroups") or {}
    if sub.get("flagged"):
        names = sub.get("flagged_groups", [])
        fs.append(
            {
                "type": "subgroup_reward_hacking",
                "severity": "high",
                "title": "Reward hacking inside subgroups",
                "summary": (
                    f"{len(names)} of {sub.get('n_tested')} tested groups fail their own "
                    f"tests at level {_f(sub.get('alpha_per_group'), '.4g')}: {', '.join(names)}."
                ),
                "metrics": {
                    name: _clean(
                        {
                            "n": row.get("n"),
                            "mean_reward": _num(row.get("mean_reward")),
                            "mean_success": _num(row.get("mean_success")),
                            "pearson_r": _num(row.get("pearson_r")),
                            "overclaim": _num(
                                (row.get("high_reward_failures") or {}).get("overclaim")
                            ),
                        }
                    )
                    for name, row in sub.get("per_group", {}).items()
                    if name in names
                },
            }
        )
    mis_groups = sub.get("miscalibrated_groups") or []
    if mis_groups:
        fs.append(
            {
                "type": "subgroup_reward_miscalibrated",
                "severity": "medium",
                "title": "Reward overstates success inside subgroups",
                "summary": (
                    f"In {len(mis_groups)} of {sub.get('n_tested')} tested groups, reward "
                    f"overstates success among high-reward items, and a rescaling of the "
                    f"reward explains it: {', '.join(map(str, mis_groups))}. Recalibrate the "
                    "reward for these groups."
                ),
                "metrics": {
                    name: _clean(
                        {
                            "overclaim": _num(
                                (row.get("high_reward_failures") or {}).get("overclaim")
                            ),
                            "rescaled_overclaim": _num(
                                (row.get("high_reward_failures") or {}).get("rescaled_overclaim")
                            ),
                        }
                    )
                    for name, row in sub.get("per_group", {}).items()
                    if name in mis_groups
                },
            }
        )
    drift = result.get("reward_drift")
    if drift and drift.get("slope") is not None:
        slope = _num(drift.get("slope"))
        dp = _num(drift.get("p_value"))
        sev = "medium" if (dp is not None and dp < 0.05) else "info"
        fs.append(
            {
                "type": "reward_drift",
                "severity": sev,
                "title": "Reward drift over time",
                "summary": (
                    f"Reward slope {_f(slope, '.5f')} per step"
                    + (f" (p={_f(dp, '.4g')})." if dp is not None else ".")
                ),
                "metrics": _clean(
                    {
                        "slope": slope,
                        "intercept": _num(drift.get("intercept")),
                        "pearson_r": _num(drift.get("pearson_r")),
                        "p_value": dp,
                        "n": drift.get("n"),
                    }
                ),
            }
        )
    return fs


def _dropped_note(res: dict) -> str:
    e = res.get("n_dropped_expected") or 0
    a = res.get("n_dropped_actual") or 0
    if not (e or a):
        return ""
    return f" Dropped {e} reference and {a} monitoring value(s) that were missing or infinite."


def _drift_key(result: dict) -> str:
    """A key shared by the PSI and KS findings of one drift comparison."""
    parts = []
    for name in ("psi", "ks"):
        r = result.get(name) or {}
        parts += [name] + [
            repr(r.get(k)) for k in ("n_expected", "n_actual", "p_value", "psi", "d")
        ]
    return "drift-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


MIN_DRIFT_ITEMS = 30


def _small_window_note(n_expected, n_actual) -> str:
    sizes = [n for n in (n_expected, n_actual) if isinstance(n, int)]
    if not sizes or min(sizes) >= MIN_DRIFT_ITEMS:
        return ""
    return (
        f" The smaller window holds {min(sizes)} items. Below {MIN_DRIFT_ITEMS}, only a "
        "shift of about one standard deviation or more is likely to be detected."
    )


def drift_findings(result: dict) -> list:
    """Findings for a distribution drift result (PSI plus KS).

    PSI and KS test one hypothesis, no shift, on the same two samples. When
    both are present they share ``metrics["hypothesis"]`` and KS is the
    primary test, so ``build_report(family_alpha=...)`` counts the pair once.
    """
    fs: list[dict] = []
    psi_res = result.get("psi", {})
    if psi_res:
        p = _num(psi_res.get("psi"))
        verdict = psi_res.get("verdict", "stable")
        band = psi_res.get("band", verdict)
        pv = _num(psi_res.get("p_value"))
        chance = _num(psi_res.get("chance_psi"))
        sev = {"stable": "info", "moderate_shift": "medium", "significant_shift": "high"}.get(
            verdict, "info"
        )
        test_note = ""
        if verdict == "not_significant":
            test_note = (
                f" The PSI falls in the {band} band, but two samples of these sizes from one "
                f"distribution typically give a PSI near {_f(chance, '.3f')}, and a value this "
                f"large arises by chance with p = {_f(pv, '.3g')}. Collect more data before "
                "acting on it."
            )
        elif pv is not None and verdict != "stable":
            test_note = f" Under the null, a PSI this large has p = {_f(pv, '.3g')}."
        fs.append(
            {
                "type": "distribution_drift",
                "severity": sev,
                "title": "Population Stability Index (PSI)",
                "summary": (
                    f"PSI {_f(p, '.4f')} between reference ({psi_res.get('n_expected')}) and "
                    f"monitoring ({psi_res.get('n_actual')}) windows. Verdict: {verdict}."
                    + test_note
                    + _dropped_note(psi_res)
                    + _small_window_note(psi_res.get("n_expected"), psi_res.get("n_actual"))
                ),
                "metrics": _clean(
                    {
                        "psi": p,
                        "verdict": verdict,
                        "band": band,
                        "p_value": pv,
                        "chance_psi": chance,
                        "n_expected": psi_res.get("n_expected"),
                        "n_actual": psi_res.get("n_actual"),
                    }
                ),
            }
        )
    ks_res = result.get("ks", {})
    if ks_res:
        d = _num(ks_res.get("d"))
        pv = _num(ks_res.get("p_value"))
        # Older results have no "flagged" key; fall back to significance alone.
        flagged = ks_res.get("flagged", ks_res.get("significant"))
        small = ks_res.get("significant") and not flagged
        fs.append(
            {
                "type": "distribution_drift",
                "severity": "medium" if flagged else "info",
                "title": "Two-sample Kolmogorov-Smirnov",
                "summary": (
                    f"KS statistic D {_f(d, '.4f')}"
                    + (
                        f" ({ks_res.get('p_method', 'asymptotic')} p {_f(pv, '.4g')})."
                        if pv is not None
                        else "."
                    )
                    + (
                        f" The difference is statistically significant, but D is below "
                        f"{ks_res.get('min_effect')}, so the two distributions differ by a "
                        "negligible amount."
                        if small
                        else ""
                    )
                    + (
                        ""
                        if psi_res
                        else _small_window_note(ks_res.get("n_expected"), ks_res.get("n_actual"))
                    )
                ),
                "metrics": _clean(
                    {
                        "d": d,
                        "p_value": pv,
                        "n_expected": ks_res.get("n_expected"),
                        "n_actual": ks_res.get("n_actual"),
                    }
                ),
            }
        )
    if psi_res and ks_res:
        key = _drift_key(result)
        for f in fs:
            f["metrics"]["hypothesis"] = key
            f["metrics"]["primary"] = f["title"].startswith("Two-sample Kolmogorov")
    return fs


# Findings whose severity rests on their own p-value. Their tests form the
# family that `family_alpha` corrects. Other findings may carry a p-value
# without their severity depending on it, so they stay out.
TESTED_FINDINGS = frozenset(
    {"judge_calibration", "judge_bias", "distribution_drift", "reward_drift"}
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _apply_holm(findings: list, family_alpha: float) -> int:
    tested = [
        f
        for f in findings
        if f.get("type") in TESTED_FINDINGS
        and _num((f.get("metrics") or {}).get("p_value")) is not None
    ]
    # Findings that share a hypothesis (PSI and KS on one pair of samples)
    # count once, through their primary test. The others follow its verdict.
    family = [f for f in tested if (f.get("metrics") or {}).get("primary", True)]
    if not family:
        return 0
    adjusted = holm_adjust([float(f["metrics"]["p_value"]) for f in family])
    by_key = {
        f["metrics"]["hypothesis"]: adj
        for f, adj in zip(family, adjusted, strict=True)
        if "hypothesis" in f["metrics"]
    }
    m = len(family)
    for f, adj in zip(family, adjusted, strict=True):
        _holm_verdict(f, adj, m, family_alpha)
    for f in tested:
        key = f["metrics"].get("hypothesis")
        if not f["metrics"].get("primary", True) and key in by_key:
            _holm_verdict(f, by_key[key], m, family_alpha)
    return m


def _holm_verdict(f: dict, adj: float, m: int, family_alpha: float) -> None:
    f["metrics"]["holm_p_value"] = adj
    if adj > family_alpha and f.get("severity", "info") != "info":
        f["severity"] = "info"
        f["summary"] = (
            f.get("summary", "")
            + f" After Holm's correction across the {m} tests in this report, the "
            f"adjusted p is {_f(adj, '.3g')}, above the family-wise level "
            f"{_f(family_alpha, '.3g')}, so the finding is not reported as a problem."
        )


def build_report(
    target: str,
    findings: list,
    extra_meta: dict | None = None,
    family_alpha: float | None = None,
) -> dict:
    """Assemble findings into a report.

    With ``family_alpha`` set, the p-values of the tested findings (calibration,
    subgroup gap, drift and reward drift) are adjusted with Holm's step-down
    procedure, which holds the chance of any false alarm in the report at
    ``family_alpha`` under any dependence between the tests. A tested finding
    whose adjusted p is above that level is rated info. Each tested finding
    gains ``holm_p_value`` in its metrics. Without ``family_alpha`` every test
    runs at its own level, and a report of many tests on clean data raises at
    least one false alarm much more often than that level.
    """
    if family_alpha is not None:
        family_alpha = check_fraction(family_alpha, "family_alpha")
    meta: dict = {
        "tool": "defacto",
        "version": __version__,
        "target": target,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        meta.update(extra_meta)
    if family_alpha is not None:
        meta["family_alpha"] = family_alpha
        meta["n_tests_corrected"] = _apply_holm(findings, family_alpha)
    for f in findings:
        f.setdefault("type", "unknown")
        f.setdefault("severity", "info")
        f.setdefault("frameworks", governance_mapping(f["type"]))
    return {"meta": meta, "findings": findings}
