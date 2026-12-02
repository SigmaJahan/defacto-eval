"""Loading helpers shared by the CLI and library users.

Every loader raises :class:`~defacto._validate.InputError` with a message that
names the file and the record when the content has the wrong shape.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal, overload

from ._validate import InputError


def load(path: str) -> Any:
    """Load a JSON file, or a newline-delimited text file when JSON parsing fails."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [line.rstrip("\n") for line in text.splitlines() if line.strip()]


def load_list(path: str, what: str) -> list:
    """Load a JSON array or a one-per-line text file as a list."""
    data = load(path)
    if not isinstance(data, list):
        raise InputError(
            f"{path}: expected a JSON array or one {what} per line, got {type(data).__name__}"
        )
    return data


def load_numbers(path: str) -> list:
    """Load numbers from a JSON array or a one-per-line text file.

    ``null`` and ``NaN`` become NaN, so the analysis can report or drop them.
    Anything else that is not a number raises an error naming the item.
    """
    out = []
    for i, v in enumerate(load_list(path, "number")):
        if v is None:
            out.append(math.nan)
            continue
        if isinstance(v, (bool, list, dict)):
            raise InputError(f"{path}: item {i} is {v!r}, which is not a number")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            raise InputError(f"{path}: item {i} is {v!r}, which is not a number") from None
    if not out:
        raise InputError(f"{path}: no values found")
    return out


def load_records(path: str) -> list:
    """Load a list of record dicts, or a dict-of-columns, into a list of dicts."""
    data = load(path)
    if isinstance(data, list):
        for i, r in enumerate(data):
            if not isinstance(r, dict):
                raise InputError(
                    f"{path}: record {i} is {type(r).__name__}, expected an object "
                    "with named fields"
                )
        return [dict(r) for r in data]
    if isinstance(data, dict):
        keys = list(data.keys())
        if not keys:
            return []
        for k in keys:
            if not isinstance(data[k], list):
                raise InputError(
                    f"{path}: column {k!r} is {type(data[k]).__name__}, expected a list"
                )
        lengths = {k: len(data[k]) for k in keys}
        if len(set(lengths.values())) > 1:
            detail = ", ".join(f"{k}={n}" for k, n in lengths.items())
            raise InputError(f"{path}: columns have different lengths ({detail})")
        n = lengths[keys[0]]
        return [{k: data[k][i] for k in keys} for i in range(n)]
    raise InputError(f"{path}: expected a JSON list or dict of columns, got {type(data).__name__}")


@overload
def column(records: list, key: str, path: str, required: Literal[True] = True) -> list: ...


@overload
def column(records: list, key: str, path: str, required: bool) -> list | None: ...


def column(records: list, key: str, path: str, required: bool = True) -> list | None:
    """One field from every record.

    A required field must be on every record. An optional field must be on
    every record or on none, and ``None`` is returned when it is on none.
    """
    missing = [i for i, r in enumerate(records) if key not in r]
    if not missing:
        return [r[key] for r in records]
    if not required and len(missing) == len(records):
        return None
    shown = ", ".join(map(str, missing[:5])) + (", ..." if len(missing) > 5 else "")
    if required:
        raise InputError(f"{path}: {len(missing)} record(s) have no {key!r} field ({shown})")
    raise InputError(
        f"{path}: {key!r} is on {len(records) - len(missing)} of {len(records)} records. "
        f"Give it on every record or on none (missing at {shown})."
    )
