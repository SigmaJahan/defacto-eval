"""Command-line interface for DeFacto."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys

from . import __version__
from ._validate import InputError
from .hack import detect_hacking
from .io import column, load_list, load_numbers, load_records
from .judge import analyze_judge
from .leakage import identity_probe, ngram_containment
from .monitoring import distribution_drift
from .report import (
    build_report,
    contamination_findings,
    drift_findings,
    findings_table,
    hacking_findings,
    judge_findings,
    probe_findings,
    render_markdown,
    to_json,
)


def _emit(report: dict, fmt: str, output: str | None) -> None:
    if fmt == "json":
        text = to_json(report)
    elif fmt == "csv":
        _emit_csv(report, output)
        return
    else:
        text = render_markdown(report)
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote {output}", file=sys.stderr)
    else:
        print(text)


def _emit_csv(report: dict, output: str | None) -> None:
    rows = findings_table(report)
    fieldnames = sorted({k for r in rows for k in r})
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    if output:
        with open(output, "w", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
        print(f"wrote {output}", file=sys.stderr)
    else:
        print(buf.getvalue(), end="")


def _save_plot(fig, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}", file=sys.stderr)


def _plot_judge(gold, judge, confidence, path: str) -> None:
    from .viz import judge_dashboard

    _save_plot(judge_dashboard(gold, judge, confidence=confidence), path)


def _plot_hack(rewards, successes, path: str) -> None:
    from .viz import reward_success_scatter

    _save_plot(reward_success_scatter(rewards, successes), path)


def _plot_contamination(result, path: str) -> None:
    from .viz import containment_histogram

    vals = [r.get("match_score", r["max_containment"]) for r in result["per_test"]]
    _save_plot(containment_histogram(vals), path)


def _cmd_judge(args) -> int:
    path = args.records
    records = load_records(path)
    if not records:
        raise InputError(f"{path}: no records")
    gold = column(records, "gold", path)
    judge = column(records, "judge", path)
    # Confidence may be left off abstained rows, where the judge gave no answer.
    if any("confidence" in r for r in records):
        confidence = [r.get("confidence") for r in records]
        missing = [
            i for i, r in enumerate(records) if "confidence" not in r and r["judge"] is not None
        ]
        if missing:
            raise InputError(
                f"{path}: {len(missing)} answered record(s) have no 'confidence' field "
                f"({', '.join(map(str, missing[:5]))}{', ...' if len(missing) > 5 else ''})"
            )
    else:
        confidence = None
    groups = column(records, "group", path, required=False)
    clusters = column(records, "cluster", path, required=False)
    result = analyze_judge(
        gold,
        judge,
        confidence=confidence,
        groups=groups,
        clusters=clusters,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        confident_threshold=args.threshold,
    )
    report = build_report(args.records, judge_findings(result))
    _emit(report, args.format, args.output)
    if args.plot:
        _plot_judge(gold, judge, confidence, args.plot)
    return 0


def _cmd_contamination(args) -> int:
    train = load_list(args.train, "text")
    test = load_list(args.test, "text")
    result = ngram_containment(train, test, n=args.n, tokenizer=args.tokenizer)
    report = build_report(f"{args.train} vs {args.test}", contamination_findings(result))
    _emit(report, args.format, args.output)
    if args.plot:
        _plot_contamination(result, args.plot)
    return 0


def _cmd_probe(args) -> int:
    texts = load_list(args.texts, "text")
    groups = load_list(args.groups, "group label")
    clusters = load_list(args.clusters, "cluster id") if args.clusters else None
    result = identity_probe(
        texts=texts,
        groups=groups,
        clusters=clusters,
        n=args.n,
        tokenizer=args.tokenizer,
        n_bootstrap=args.n_bootstrap,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )
    report = build_report(args.texts, probe_findings(result))
    _emit(report, args.format, args.output)
    return 0


def _cmd_hack(args) -> int:
    path = args.records
    records = load_records(path)
    if not records:
        raise InputError(f"{path}: no records")
    rewards = column(records, "reward", path)
    successes = column(records, "success", path)
    steps = column(records, "step", path, required=False)
    groups = column(records, "group", path, required=False)
    result = detect_hacking(
        rewards,
        successes,
        steps=steps,
        groups=groups,
        seed=args.seed,
        n_permutations=args.n_permutations,
        reward_threshold=args.reward_threshold,
        tolerance=args.tolerance,
        nan_policy=args.nan_policy,
    )
    report = build_report(args.records, hacking_findings(result))
    _emit(report, args.format, args.output)
    if args.plot:
        _plot_hack(rewards, successes, args.plot)
    return 0


def _cmd_drift(args) -> int:
    expected = load_numbers(args.expected)
    actual = load_numbers(args.actual)
    result = distribution_drift(
        expected,
        actual,
        bins=args.bins,
        nan_policy=args.nan_policy,
        ks_min_effect=args.ks_min_effect,
        seed=args.seed,
    )
    report = build_report(f"{args.expected} vs {args.actual}", drift_findings(result))
    _emit(report, args.format, args.output)
    return 0


def _cmd_report(args) -> int:
    path = args.findings
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict) or not isinstance(report.get("findings"), list):
        raise InputError(f"{path}: expected a report object with a 'findings' list")
    for i, finding in enumerate(report["findings"]):
        if not isinstance(finding, dict):
            raise InputError(f"{path}: finding {i} is {type(finding).__name__}, expected an object")
    _emit(report, args.format, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="defacto",
        description="Evaluation-integrity and verifier-audit toolkit for LLM systems.",
    )
    p.add_argument("--version", action="version", version=f"defacto {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--output", "-o", default=None, help="output file (default: stdout)")
        sp.add_argument("--format", choices=["markdown", "json", "csv"], default="markdown")

    j = sub.add_parser("judge", help="analyze an LLM judge or reward model vs gold labels")
    j.add_argument("records", help="JSON: list of {gold, judge, confidence?, group?, cluster?}")
    j.add_argument("--threshold", type=float, default=0.8, help="confident-error threshold")
    j.add_argument("--n-bootstrap", type=int, default=2000)
    j.add_argument("--seed", type=int, default=0)
    j.add_argument("--plot", default=None, help="save a dashboard figure to this path")
    common(j)
    j.set_defaults(func=_cmd_judge)

    c = sub.add_parser("contamination", help="n-gram contamination between train and test text")
    c.add_argument("--train", required=True, help="train texts (JSON array or one-per-line)")
    c.add_argument("--test", required=True, help="test texts (JSON array or one-per-line)")
    c.add_argument("--n", type=int, default=13, help="n-gram size")
    c.add_argument("--tokenizer", choices=["word", "char"], default="word")
    c.add_argument("--plot", default=None, help="save a containment histogram to this path")
    common(c)
    c.set_defaults(func=_cmd_contamination)

    pr = sub.add_parser(
        "probe", help="test whether text predicts its group (source, split or program)"
    )
    pr.add_argument("--texts", required=True, help="texts (JSON array or one-per-line)")
    pr.add_argument("--groups", required=True, help="group label per text")
    pr.add_argument("--clusters", default=None, help="optional cluster id per text")
    pr.add_argument("--n", type=int, default=3, help="n-gram size for features")
    pr.add_argument("--tokenizer", choices=["word", "char"], default="word")
    pr.add_argument("--n-bootstrap", type=int, default=2000)
    pr.add_argument("--n-permutations", type=int, default=1000)
    pr.add_argument("--seed", type=int, default=0)
    common(pr)
    pr.set_defaults(func=_cmd_probe)

    h = sub.add_parser("hack", help="detect reward hacking vs verifiable success")
    h.add_argument("records", help="JSON: list of {reward, success, step?, group?}")
    h.add_argument("--n-permutations", type=int, default=1000)
    h.add_argument(
        "--reward-threshold",
        type=float,
        default=0.8,
        help="reward at or above this counts as high (rewards in [0, 1])",
    )
    h.add_argument(
        "--tolerance",
        type=float,
        default=0.1,
        help="largest overestimation of success among high-reward items that passes",
    )
    h.add_argument("--seed", type=int, default=0)
    h.add_argument(
        "--nan-policy",
        choices=["raise", "omit"],
        default="raise",
        help="what to do with null, NaN or infinite values: stop with an error, or drop them",
    )
    h.add_argument("--plot", default=None, help="save a reward-success scatter to this path")
    common(h)
    h.set_defaults(func=_cmd_hack)

    d = sub.add_parser("drift", help="measure distribution drift between two score sets")
    d.add_argument(
        "--expected", required=True, help="reference scores (JSON array or one-per-line)"
    )
    d.add_argument("--actual", required=True, help="monitoring scores (JSON array or one-per-line)")
    d.add_argument("--bins", type=int, default=10, help="PSI bin count")
    d.add_argument(
        "--ks-min-effect",
        type=float,
        default=0.1,
        help="smallest KS statistic D that counts as drift (default 0.1)",
    )
    d.add_argument("--seed", type=int, default=0)
    d.add_argument(
        "--nan-policy",
        choices=["raise", "omit"],
        default="raise",
        help="what to do with null, NaN or infinite values: stop with an error, or drop them",
    )
    common(d)
    d.set_defaults(func=_cmd_drift)

    r = sub.add_parser("report", help="render an existing findings JSON")
    r.add_argument("findings", help="findings JSON file")
    common(r)
    r.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except InputError as exc:
        message = str(exc)
    except FileNotFoundError as exc:
        message = f"file not found: {exc.filename}"
    except (IsADirectoryError, PermissionError, UnicodeDecodeError) as exc:
        message = f"cannot read input: {exc}"
    except json.JSONDecodeError as exc:
        message = f"invalid JSON: {exc}"
    except ImportError as exc:
        message = str(exc)
    print(f"defacto {args.command}: error: {message}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
