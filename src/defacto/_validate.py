"""Input validation shared by every DeFacto entry point.

Each public function validates its inputs here before computing anything, so an
invalid value fails with a message that names the argument and the row. All
validators raise :class:`InputError`, a subclass of ``ValueError``, which the CLI
turns into a one-line error instead of a traceback.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

NAN_POLICIES = ("raise", "omit")


class InputError(ValueError):
    """An input that DeFacto cannot analyze, with a message saying why."""


def _first(indices: np.ndarray, k: int = 5) -> str:
    shown = ", ".join(str(int(i)) for i in indices[:k])
    return shown + (", ..." if indices.size > k else "")


def numeric_array(values, name: str) -> np.ndarray:
    """Convert ``values`` to a 1-D float array, naming the first bad entry on failure."""
    if values is None:
        raise InputError(f"{name} is required")
    if isinstance(values, (str, bytes, dict)) or np.ndim(values) == 0:
        raise InputError(f"{name} must be a sequence of numbers, got {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        for i, v in enumerate(values):
            if v is None or isinstance(v, bool):
                continue
            try:
                float(v)
            except (TypeError, ValueError):
                raise InputError(f"{name}[{i}] is {v!r}, which is not a number") from None
        raise InputError(f"{name} must be a flat sequence of numbers") from None
    if arr.ndim != 1:
        raise InputError(f"{name} must be one-dimensional, got shape {arr.shape}")
    return arr


def nonfinite_mask(*arrays: np.ndarray) -> np.ndarray:
    """Rows where any of ``arrays`` holds NaN or an infinity."""
    mask = np.zeros(arrays[0].shape, dtype=bool)
    for a in arrays:
        mask |= ~np.isfinite(a)
    return mask


def finite_rows(
    arrays: dict[str, np.ndarray], nan_policy: str = "raise"
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Validate named, aligned arrays for NaN and infinity.

    With ``nan_policy="raise"`` any non-finite value raises an error naming the
    array and the first rows. With ``"omit"`` those rows are dropped from every
    array together. Returns the arrays and the indices of the dropped rows.
    """
    check_choice(nan_policy, "nan_policy", NAN_POLICIES)
    names = list(arrays)
    dropped = np.zeros(arrays[names[0]].shape, dtype=bool)
    for name in names:
        bad = ~np.isfinite(arrays[name])
        if bad.any() and nan_policy == "raise":
            idx = np.nonzero(bad)[0]
            raise InputError(
                f"{name} has {idx.size} missing (null or NaN) or infinite value(s) "
                f"at row(s) {_first(idx)}. "
                "Fix or remove them, or pass nan_policy='omit' to drop those rows."
            )
        dropped |= bad
    keep = ~dropped
    return {k: v[keep] for k, v in arrays.items()}, np.nonzero(dropped)[0]


def same_length(**seqs) -> int:
    """Verify that every non-None sequence has the same length and return it."""
    lengths = {k: len(v) for k, v in seqs.items() if v is not None}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={n}" for k, n in lengths.items())
        raise InputError(f"inputs must have equal length, got {detail}")
    return next(iter(lengths.values()), 0)


def check_int(value, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InputError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise InputError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def check_fraction(value, name: str, closed: bool = False) -> float:
    """``value`` must lie in (0, 1), or in [0, 1] when ``closed``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{name} must be a number, got {value!r}") from None
    ok = (0.0 <= v <= 1.0) if closed else (0.0 < v < 1.0)
    if not ok or math.isnan(v):
        rng = "[0, 1]" if closed else "(0, 1)"
        raise InputError(f"{name} must be in {rng}, got {value!r}")
    return v


def check_nonnegative(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{name} must be a number, got {value!r}") from None
    if not v >= 0.0:
        raise InputError(f"{name} must be zero or more, got {value!r}")
    return v


def check_choice(value, name: str, choices: Sequence) -> None:
    if value not in choices:
        raise InputError(f"{name} must be one of {list(choices)}, got {value!r}")


def check_tokenizer(tokenizer) -> None:
    if callable(tokenizer):
        return
    check_choice(tokenizer, "tokenizer", ("word", "char"))


def text_list(texts, name: str) -> list[str]:
    """Verify that ``texts`` is a list of strings."""
    if texts is None:
        raise InputError(f"{name} is required")
    if isinstance(texts, (str, bytes, dict)):
        raise InputError(f"{name} must be a list of strings, got {type(texts).__name__}")
    out = list(texts)
    for i, t in enumerate(out):
        if not isinstance(t, str):
            raise InputError(f"{name}[{i}] is {type(t).__name__}, expected a string")
    return out


def distinct_keys(values: Sequence, name: str) -> None:
    """Refuse keys that differ but print the same, such as ``1`` and ``"1"``.

    DeFacto reports groups and labels by their printed form, so two keys that
    print alike would be merged or shown as duplicates.
    """
    seen: dict[str, object] = {}
    for v in set(values):
        s = str(v)
        if s in seen and seen[s] != v:
            raise InputError(
                f"{name} contains {seen[s]!r} and {v!r}, which print the same. "
                "Convert them to one type first."
            )
        seen[s] = v


def label_warnings(gold: Sequence, judge: Sequence) -> list[str]:
    """Warnings about label sets that point to a mapping mistake.

    Returns an empty list when the labels look consistent. Abstentions
    (``None``) are ignored.
    """
    g = {x for x in gold if x is not None}
    j = {x for x in judge if x is not None}
    out: list[str] = []
    only_judge = j - g
    only_gold = g - j
    if only_judge:
        out.append(f"judge uses label(s) {sorted(map(repr, only_judge))} that never appear in gold")
    if only_gold and only_judge:
        out.append(
            f"gold uses label(s) {sorted(map(repr, only_gold))} that the judge never predicts"
        )

    def norm(x) -> str:
        return str(x).strip().casefold()

    by_norm: dict[str, set] = {}
    for x in g | j:
        by_norm.setdefault(norm(x), set()).add(x)
    clashes = [sorted(map(repr, v)) for v in by_norm.values() if len(v) > 1]
    for c in clashes:
        out.append(f"labels {c} differ only in case, spacing or type")
    return out
