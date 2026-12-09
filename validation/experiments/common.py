"""Shared helpers for the simulation and case-study scripts in this folder.

Every rate comes with a Wilson 95% interval and the number of
Monte Carlo seeds behind it. Seeds are derived from a base seed and the cell
index, so any single cell can be rerun on its own.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATION = os.path.dirname(HERE)
ROOT = os.path.dirname(VALIDATION)
RESULTS = os.path.join(VALIDATION, "results", "study")
# Saved predictions and data from the verifier study. Set DEFACTO_VERIFIER_DIR
# when the verifier repository is not next to this one.
VERIFIER = os.environ.get(
    "DEFACTO_VERIFIER_DIR", os.path.join(os.path.dirname(ROOT), "defacto-verifier")
)
N_PROC = max(1, (os.cpu_count() or 2) - 1)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate_cell(flags) -> dict:
    flags = [bool(f) for f in flags]
    k, n = sum(flags), len(flags)
    lo, hi = wilson(k, n)
    return {"rate": k / n if n else float("nan"), "lo": lo, "hi": hi, "k": k, "n_seeds": n}


def cell_seed(base: int, *index: int) -> int:
    """Deterministic seed for one Monte Carlo cell and replicate."""
    return int(np.random.SeedSequence([base, *index]).generate_state(1)[0])


def git_rev(path: str = ROOT) -> str:
    """Commit of this repository, marked -dirty when the library or the study
    scripts differ from it, staged or not."""
    try:
        rev = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "--short", "HEAD"], text=True
        )
        paths = ["--", "src", "validation/experiments"]
        dirty = (
            subprocess.call(["git", "-C", path, "diff", "--quiet", *paths]) != 0
            or subprocess.call(["git", "-C", path, "diff", "--cached", "--quiet", *paths]) != 0
        )
        return rev.strip() + ("-dirty" if dirty else "")
    except Exception:  # pragma: no cover
        return "unknown"


def meta(extra: dict | None = None) -> dict:
    import defacto

    source = "repo" if "site-packages" not in defacto.__file__ else "installed"
    out = {
        "defacto_version": getattr(defacto, "__version__", "unknown"),
        "defacto_source": source,
        # An installed release does not run the repository code, so only the
        # scripts' commit applies to it.
        "defacto_git": git_rev() if source == "repo" else None,
        "scripts_git": git_rev(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out.update(extra or {})
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(name: str, obj: dict) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    return path
