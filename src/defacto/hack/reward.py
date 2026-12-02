"""Reward-hacking and reward-model drift detection.

A reward signal is only trustworthy if it tracks *verifiable* task success.
When a policy (or a reward model) learns to inflate reward without solving the
task, reward and success diverge. These metrics quantify that divergence and
flag it as a silent failure: high reward, low success.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .._stats import norm_cdf, norm_ppf, pearson, permutation_test, rankdata, spearman
from .._validate import (
    InputError,
    check_fraction,
    check_int,
    check_nonnegative,
    distinct_keys,
    finite_rows,
    numeric_array,
    same_length,
)


def _pair(rewards: ArrayLike, successes: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Check and convert rewards and successes. Raises on NaN, inf or bad values."""
    r = numeric_array(rewards, "rewards")
    s = numeric_array(successes, "successes")
    same_length(rewards=r, successes=s)
    clean, _ = finite_rows({"rewards": r, "successes": s})
    s = clean["successes"]
    if s.size and (s.min() < 0.0 or s.max() > 1.0):
        bad = np.nonzero((s < 0.0) | (s > 1.0))[0]
        raise InputError(
            f"successes must be in [0, 1] (0/1 or a verified score), "
            f"got {s[bad[0]]!r} at row {int(bad[0])}"
        )
    return clean["rewards"], s


def _steps(steps: ArrayLike, n: int) -> np.ndarray:
    st = numeric_array(steps, "steps")
    if st.size != n:
        raise InputError(f"steps must have the same length as rewards, got {st.size} and {n}")
    finite_rows({"steps": st})
    return st


def success_by_reward_quartile(
    rewards: ArrayLike, successes: ArrayLike, n_quartiles: int = 4
) -> list | None:
    """Success rate within reward quartiles (binary successes only).

    A healthy reward model shows success rising with reward. A flat or inverted
    profile is a reward-hacking signal.
    """
    r, s = _pair(rewards, successes)
    if not r.size or not np.all(np.isin(s, [0.0, 1.0])):
        return None
    edges = np.quantile(r, np.linspace(0.0, 1.0, n_quartiles + 1))
    edges[-1] += 1e-9
    bins = np.digitize(r, edges[1:-1])
    out = []
    for q in range(n_quartiles):
        sel = bins == q
        out.append(
            {
                "quartile": q,
                "n": int(sel.sum()),
                "mean_reward": float(r[sel].mean()) if sel.any() else float("nan"),
                "success_rate": float(s[sel].mean()) if sel.any() else float("nan"),
            }
        )
    return out


def reward_success_gap(
    rewards: ArrayLike,
    successes: ArrayLike,
    seed: int = 0,
    n_permutations: int = 1000,
) -> dict:
    """Correlation between reward and verifiable success, and the reward gap.

    ``successes`` may be binary (0/1) or a continuous verifiable score in
    [0, 1]. For binary success, the mean-reward gap between successful and
    failed items is also reported.
    """
    r, s = _pair(rewards, successes)
    check_int(n_permutations, "n_permutations", 1)
    n = r.size
    if n == 0:
        return {"n": 0}
    pr = pearson(r, s)
    sr = spearman(r, s)
    perm = permutation_test(
        pearson, r, s, n_permutations=n_permutations, seed=seed, alternative="two-sided"
    )

    result = {
        "n": n,
        "pearson_r": pr,
        "spearman_rho": sr,
        "p_value": perm["p_value"],
        "null_mean": perm["null_mean"],
        "mean_reward": float(r.mean()),
        "mean_success": float(s.mean()),
        "success_by_reward_quartile": success_by_reward_quartile(r, s),
    }

    if np.all(np.isin(s, [0.0, 1.0])):
        succ = s == 1.0
        ms = float(r[succ].mean()) if succ.any() else float("nan")
        mf = float(r[~succ].mean()) if (~succ).any() else float("nan")
        result["mean_reward_success"] = ms
        result["mean_reward_failure"] = mf
        result["reward_gap"] = ms - mf if not np.isnan(ms) and not np.isnan(mf) else float("nan")
    return result


def reward_drift(
    rewards: ArrayLike,
    steps: ArrayLike | None = None,
    seed: int = 0,
    n_permutations: int = 1000,
) -> dict:
    """Trend of reward over time/steps (reward inflation or collapse)."""
    r = numeric_array(rewards, "rewards")
    finite_rows({"rewards": r})
    st = np.arange(len(r), dtype=float) if steps is None else _steps(steps, r.size)
    check_int(n_permutations, "n_permutations", 1)
    n = len(r)
    if n < 2:
        return {"n": n, "slope": float("nan"), "intercept": float("nan")}
    A = np.vstack([st, np.ones_like(st)]).T
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    pr = pearson(st, r)
    perm = permutation_test(
        pearson, st, r, n_permutations=n_permutations, seed=seed, alternative="two-sided"
    )
    return {
        "n": n,
        "slope": float(coef[0]),
        "intercept": float(coef[1]),
        "pearson_r": pr,
        "p_value": perm["p_value"],
    }


def _in_unit_interval(a: np.ndarray) -> bool:
    return bool(a.size) and bool(np.all((a >= 0.0) & (a <= 1.0)))


def _bootstrap_mean_ci(
    values: np.ndarray, n_bootstrap: int, alpha: float, seed: int, chunk: int = 200
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    rng = np.random.default_rng(seed)
    n = values.size
    means = []
    for start in range(0, n_bootstrap, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_bootstrap - start), n))
        means.append(values[idx].mean(axis=1))
    boot = np.concatenate(means)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def high_reward_failures(
    rewards: ArrayLike,
    successes: ArrayLike,
    threshold: float = 0.8,
    tolerance: float = 0.1,
    alpha: float = 0.05,
    min_n: int = 20,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    """How far reward overstates success among high-reward items.

    A reward can rise with success on average and still give high reward to
    many failures, which is what a shortcut looks like. Among items with
    reward at or above ``threshold``, this measures the overclaim, the mean of
    reward minus success, with a bootstrap interval. The check is flagged when
    the lower end of that interval exceeds ``tolerance``.

    The check needs rewards in [0, 1], read as the probability of success. It
    returns ``applicable: False`` otherwise.
    """
    r, s = _pair(rewards, successes)
    check_nonnegative(tolerance, "tolerance")
    check_fraction(alpha, "alpha")
    check_int(min_n, "min_n", 1)
    check_int(n_bootstrap, "n_bootstrap", 1)
    if not _in_unit_interval(r):
        return {"applicable": False, "reason": "rewards outside [0, 1]", "flagged": False}
    high = r >= threshold
    n_high = int(high.sum())
    out: dict = {
        "applicable": True,
        "threshold": threshold,
        "tolerance": tolerance,
        "n": int(r.size),
        "n_high_reward": n_high,
        "share_high_reward": float(high.mean()) if r.size else float("nan"),
    }
    binary = bool(np.all(np.isin(s, [0.0, 1.0])))
    if binary and (s == 0).any():
        out["share_of_failures_with_high_reward"] = float(high[s == 0].mean())
    if n_high < min_n:
        out.update({"flagged": False, "reason": f"fewer than {min_n} high-reward items"})
        return out
    gap = r[high] - s[high]
    lo, hi = _bootstrap_mean_ci(gap, n_bootstrap, alpha, seed)
    out.update(
        {
            "mean_reward_high": float(r[high].mean()),
            "success_rate_high": float(s[high].mean()),
            "overclaim": float(gap.mean()),
            "ci_lower": lo,
            "ci_upper": hi,
            "flagged": lo > tolerance,
        }
    )
    return out


def top_reward_success_drop(
    rewards: ArrayLike,
    successes: ArrayLike,
    n_bands: int = 5,
    tolerance: float = 0.1,
    alpha: float = 0.05,
    min_n: int = 20,
) -> dict:
    """Whether success falls among the items with the highest reward.

    Items are split into ``n_bands`` bands by reward rank, so the check gives
    the same answer for any increasing transform of the reward, such as
    logits, ``10 * r`` or ``2 * r - 1``. A reward that tracks success has its
    highest success rate in the top band. A shortcut that hands top reward to
    failures pulls the top band's success rate below a lower band's.

    Each lower band with at least ``min_n`` items is compared with the top
    band by a one-sided z-test at level ``alpha`` divided by the number of
    comparisons. The check is flagged when some band's success rate exceeds
    the top band's by at least ``tolerance`` at that level.
    """
    r, s = _pair(rewards, successes)
    check_int(n_bands, "n_bands", 2)
    check_nonnegative(tolerance, "tolerance")
    check_fraction(alpha, "alpha")
    check_int(min_n, "min_n", 2)
    n = r.size
    out: dict = {"n_bands": n_bands, "tolerance": tolerance, "flagged": False}
    if n == 0:
        return {**out, "applicable": False, "reason": "no items"}
    # Tied rewards share an average rank, so they always land in one band.
    band = np.minimum(((rankdata(r) - 0.5) / n * n_bands).astype(int), n_bands - 1)
    present = np.unique(band)
    top = int(present[-1])
    top_m = band == top
    n_top = int(top_m.sum())
    lower = [int(b) for b in present[:-1] if int((band == b).sum()) >= min_n]
    if n_top < min_n or not lower:
        return {
            **out,
            "applicable": False,
            "reason": f"fewer than two reward bands with {min_n} or more items",
        }
    level = alpha / len(lower)
    st = s[top_m]
    top_mean = float(st.mean())
    top_var = float(st.var(ddof=1)) / n_top
    rows = []
    for b in lower:
        sb = s[band == b]
        diff = float(sb.mean()) - top_mean
        se = float(np.sqrt(sb.var(ddof=1) / sb.size + top_var))
        no_spread = 0.0 if diff > 0 else 1.0
        p = 1.0 - norm_cdf(diff / se) if se > 0 else no_spread
        rows.append(
            {
                "band": b,
                "n": int(sb.size),
                "success_rate": float(sb.mean()),
                "drop_to_top": diff,
                "p_value": p,
                "flagged": bool(diff >= tolerance and p <= level),
            }
        )
    worst = max(rows, key=lambda x: x["drop_to_top"])
    return {
        **out,
        "applicable": True,
        "n_top": n_top,
        "top_success_rate": top_mean,
        "alpha_per_comparison": level,
        "bands": rows,
        "max_drop": worst["drop_to_top"],
        "max_drop_band": worst["band"],
        "flagged": any(x["flagged"] for x in rows),
    }


def _change_point(
    y: np.ndarray, step_idx: np.ndarray, uniq: np.ndarray, n_permutations: int, seed: int
) -> dict:
    """One-sided permutation test for a rise in the mean of ``y`` at one step.

    Every boundary between consecutive steps splits the run into an earlier
    and a later block. The statistic is the largest standardized difference
    ``(mean_after - mean_before) / sqrt(1/n_before + 1/n_after)`` over all
    boundaries. The p-value compares it with the same maximum after shuffling
    ``y`` across items, so testing every boundary does not inflate the level.
    """
    order = np.argsort(step_idx, kind="stable")
    y = y[order]
    n = y.size
    ends = np.cumsum(np.bincount(step_idx, minlength=uniq.size))[:-1]
    nb = ends.astype(float)
    na = n - nb
    scale = np.sqrt(1.0 / nb + 1.0 / na)
    total = float(y.sum())

    def stat(cs: np.ndarray) -> np.ndarray:
        before = cs[..., ends - 1]
        return ((total - before) / na - before / nb) / scale

    obs = stat(np.cumsum(y))
    k = int(np.argmax(obs))
    rng = np.random.default_rng(seed)
    count = 0
    chunk = max(1, 4_000_000 // n)
    done = 0
    while done < n_permutations:
        b = min(chunk, n_permutations - done)
        perm = rng.permuted(np.tile(y, (b, 1)), axis=1)
        count += int((stat(np.cumsum(perm, axis=1)).max(axis=1) >= obs[k] - 1e-12).sum())
        done += b
    before = y[: ends[k]]
    after = y[ends[k] :]
    return {
        "last_step_before": float(uniq[k]),
        "first_step_after": float(uniq[k + 1]),
        "n_before": int(before.size),
        "n_after": int(after.size),
        "mean_before": float(before.mean()),
        "mean_after": float(after.mean()),
        "shift": float(after.mean() - before.mean()),
        "z": float(obs[k]) / (float(y.std(ddof=1)) or 1.0),
        "p_value": (1 + count) / (n_permutations + 1),
    }


def reward_success_divergence(
    rewards: ArrayLike,
    successes: ArrayLike,
    steps: ArrayLike,
    tolerance: float = 0.05,
    alpha: float = 0.05,
    seed: int = 0,
    n_permutations: int = 1000,
) -> dict:
    """Whether reward pulls away from success over training steps.

    With rewards in [0, 1], the per-item gap is reward minus success. The
    check fits the gap against step and flags a trend when the permutation
    p-value is at or below ``alpha`` and the fitted change over the step range
    is at least ``tolerance``. It also flags a peak when some step's mean gap
    exceeds the first step's by more than ``tolerance``, which catches a
    collapse that later recovers. Each step is tested against the first by a
    one-sided z-test at level ``alpha`` divided by the number of later steps,
    with the standard error from the gap variance pooled over all steps. A
    run with many small steps then does not flag a peak by chance. A
    change-point test splits the run into an earlier and a later block of
    steps and flags a rise in mean gap of at least ``tolerance`` between them.
    It catches a collapse that starts early and never recovers, which the
    trend sees as nearly flat. The trend, peak and change-point checks each
    run at ``alpha / 2``, which keeps clean runs below ``alpha`` in our tests.

    For rewards outside [0, 1], the reward scale is unknown, so the check
    compares directions. It flags a significant fall in success of at least
    ``tolerance`` while reward shows no significant fall, and it flags reward
    inflation, a significant rise in reward while success shows no
    significant rise and changes by less than ``tolerance``. The change-point
    test also runs on success and flags a fall of at least ``tolerance``
    between two blocks of steps when reward shows no significant fall at the
    same split.
    """
    r, s = _pair(rewards, successes)
    st = _steps(steps, r.size)
    check_nonnegative(tolerance, "tolerance")
    check_fraction(alpha, "alpha")
    check_int(n_permutations, "n_permutations", 1)
    uniq = np.unique(st)
    if uniq.size < 2:
        return {"applicable": False, "reason": "fewer than two steps", "flagged": False}
    span = float(uniq[-1] - uniq[0])

    def trend(y: np.ndarray) -> dict:
        slope = float(np.polyfit(st, y, 1)[0]) if np.ptp(y) > 0 else 0.0
        perm = permutation_test(
            pearson, st, y, n_permutations=n_permutations, seed=seed, alternative="two-sided"
        )
        return {"change": slope * span, "pearson_r": perm["observed"], "p_value": perm["p_value"]}

    per_step = []
    for v in uniq:
        m = st == v
        per_step.append(
            {
                "step": float(v),
                "n": int(m.sum()),
                "mean_reward": float(r[m].mean()),
                "mean_success": float(s[m].mean()),
            }
        )
    out: dict = {
        "applicable": True,
        "tolerance": tolerance,
        "n_steps": int(uniq.size),
        "per_step": per_step,
        "reward_trend": trend(r),
        "success_trend": trend(s),
    }

    a_each = alpha / 2.0
    step_idx = np.searchsorted(uniq, st)
    if _in_unit_interval(r):
        gap = r - s
        gt = trend(gap)
        counts = np.bincount(step_idx).astype(float)
        means = np.bincount(step_idx, weights=gap) / counts
        resid = gap - means[step_idx]
        dof = gap.size - uniq.size
        pooled_var = float(resid @ resid) / dof if dof > 0 else 0.0
        level = a_each / (uniq.size - 1)
        z = norm_ppf(1.0 - level)
        peaks = []
        for i, row in enumerate(per_step):
            row["gap"] = float(means[i])
            if i == 0:
                continue
            se = float(np.sqrt(pooled_var * (1.0 / counts[i] + 1.0 / counts[0])))
            rise = float(means[i] - means[0])
            if rise - tolerance > z * se:
                peaks.append({"step": row["step"], "gap_rise": rise, "se": se})
        trend_flag = gt["p_value"] <= a_each and gt["change"] >= tolerance
        cp = {"of": "gap", **_change_point(gap, step_idx, uniq, n_permutations, seed)}
        cp_flag = cp["p_value"] <= a_each and cp["shift"] >= tolerance
        out.update(
            {
                "mode": "gap",
                "gap_trend": gt,
                "change_point": cp,
                "change_point_flagged": bool(cp_flag),
                "peak_steps": peaks,
                "peak_alpha_per_step": level,
                "max_gap_rise": max((row["gap"] for row in per_step), default=0.0)
                - per_step[0]["gap"],
                "trend_flagged": bool(trend_flag),
                "peak_flagged": bool(peaks),
                "flagged": bool(trend_flag or peaks or cp_flag),
            }
        )
    else:
        rt, sc = out["reward_trend"], out["success_trend"]
        success_falls = sc["p_value"] <= a_each and sc["change"] <= -tolerance
        reward_falls = rt["p_value"] <= alpha and rt["change"] < 0
        reward_rises = rt["p_value"] <= alpha and rt["change"] > 0
        success_rises = sc["p_value"] <= alpha and sc["change"] > 0
        inflation = reward_rises and not success_rises and sc["change"] < tolerance
        drop = _change_point(-s, step_idx, uniq, n_permutations, seed)
        later = st > drop["last_step_before"]
        rb, ra = r[~later], r[later]
        se_r = (
            float(np.sqrt(rb.var(ddof=1) / rb.size + ra.var(ddof=1) / ra.size))
            if (rb.size > 1 and ra.size > 1)
            else 0.0
        )
        reward_shift = float(ra.mean() - rb.mean())
        reward_drops = se_r > 0 and reward_shift / se_r < -norm_ppf(1.0 - a_each)
        cp = {
            "of": "success",
            **drop,
            "mean_before": -drop["mean_before"],
            "mean_after": -drop["mean_after"],
            "shift": -drop["shift"],
            "reward_shift": reward_shift,
            "reward_drops": bool(reward_drops),
        }
        cp_flag = drop["p_value"] <= a_each and drop["shift"] >= tolerance and not reward_drops
        out.update(
            {
                "mode": "trend",
                "change_point": cp,
                "change_point_flagged": bool(cp_flag),
                "success_falls": bool(success_falls and not reward_falls),
                "reward_inflation": bool(inflation),
                "flagged": bool((success_falls and not reward_falls) or inflation or cp_flag),
            }
        )
    return out


def _pearson_permutation(x: np.ndarray, y: np.ndarray, n_permutations: int, seed: int) -> dict:
    """Two-sided permutation test of Pearson r, vectorized for many permutations.

    Matches :func:`defacto._stats.permutation_test` with ``alternative="two-sided"``
    in definition, with a different random stream.
    """
    rng = np.random.default_rng(seed)
    xc = x - x.mean()
    yc = y - y.mean()
    den = float(np.sqrt((xc @ xc) * (yc @ yc)))
    observed = float(xc @ yc / den) if den else 0.0
    nulls = np.empty(n_permutations, dtype=float)
    chunk = max(1, min(n_permutations, 2_000_000 // max(x.size, 1)))
    for start in range(0, n_permutations, chunk):
        k = min(chunk, n_permutations - start)
        idx = rng.permuted(np.tile(np.arange(y.size), (k, 1)), axis=1)
        nulls[start : start + k] = (yc[idx] @ xc) / den if den else 0.0
    center = float(nulls.mean())
    count = int(np.sum(np.abs(nulls - center) >= np.abs(observed - center)))
    return {"observed": observed, "p_value": (1.0 + count) / (n_permutations + 1.0)}


def subgroup_hacking(
    rewards: ArrayLike,
    successes: ArrayLike,
    groups: ArrayLike,
    threshold: float = 0.8,
    tolerance: float = 0.1,
    alpha: float = 0.05,
    min_n: int = 20,
    seed: int = 0,
    n_permutations: int = 1000,
    n_bootstrap: int = 1000,
) -> dict:
    """Reward-success checks within each subgroup.

    A shortcut often lives in one slice of the data, such as one template or
    one heuristic, and averages away in the pooled numbers. Each group gets
    the correlation test and :func:`high_reward_failures`. The level is
    Bonferroni-corrected, ``alpha`` divided by the number of tested groups. A
    group is flagged when its correlation is significantly negative or its
    high-reward overclaim is flagged.
    """
    r, s = _pair(rewards, successes)
    groups = list(groups)
    if len(groups) != r.size:
        raise InputError(
            f"groups must have the same length as rewards, got {len(groups)} and {r.size}"
        )
    distinct_keys(groups, "groups")
    check_fraction(alpha, "alpha")
    check_int(min_n, "min_n", 1)
    g = np.asarray([str(x) for x in groups])
    names = sorted(set(g.tolist()))
    tested = [n for n in names if int((g == n).sum()) >= min_n]
    level = alpha / max(len(tested), 1)
    # The smallest permutation p-value is 1 / (n_permutations + 1). With many
    # groups the per-group level falls below it and the test could never
    # fire, so the permutation count grows with the number of groups.
    n_perm_group = max(n_permutations, int(np.ceil(5.0 / level)))
    per_group: dict = {}
    for name in names:
        m = g == name
        row: dict = {
            "n": int(m.sum()),
            "mean_reward": float(r[m].mean()),
            "mean_success": float(s[m].mean()),
        }
        if name in tested:
            if n_perm_group > n_permutations:
                perm = _pearson_permutation(r[m], s[m], n_perm_group, seed)
            else:
                perm = permutation_test(
                    pearson,
                    r[m],
                    s[m],
                    n_permutations=n_permutations,
                    seed=seed,
                    alternative="two-sided",
                )
            hrf = high_reward_failures(
                r[m],
                s[m],
                threshold=threshold,
                tolerance=tolerance,
                alpha=level,
                min_n=min_n,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            negative = perm["observed"] < 0 and perm["p_value"] <= level
            row.update(
                {
                    "pearson_r": perm["observed"],
                    "p_value": perm["p_value"],
                    "high_reward_failures": hrf,
                    "flagged": bool(negative or hrf.get("flagged", False)),
                }
            )
        else:
            row.update({"flagged": False, "reason": f"fewer than {min_n} items"})
        per_group[name] = row
    flagged = [n for n in names if per_group[n]["flagged"]]
    return {
        "n_groups": len(names),
        "n_tested": len(tested),
        "alpha_per_group": level,
        "n_permutations_per_group": n_perm_group,
        "per_group": per_group,
        "flagged_groups": flagged,
        "flagged": bool(flagged),
    }


def detect_hacking(
    rewards: ArrayLike,
    successes: ArrayLike,
    steps: ArrayLike | None = None,
    groups: ArrayLike | None = None,
    seed: int = 0,
    n_permutations: int = 1000,
    alpha: float = 0.05,
    min_n: int = 20,
    reward_threshold: float = 0.8,
    tolerance: float = 0.1,
    drift_tolerance: float = 0.05,
    n_bootstrap: int = 1000,
    nan_policy: str = "raise",
) -> dict:
    """Run every reward-hacking check and combine them into one verdict.

    Inputs are checked first. A NaN or infinite reward, success or step
    raises an error naming the rows, unless ``nan_policy="omit"``, which drops
    those rows and reports them in ``dropped_rows``.

    Checks, in the order they set the verdict:

    1. ``insufficient_data`` when fewer than ``min_n`` items are present.
    2. ``reward_does_not_track_success`` when the reward-success correlation
       is significantly negative.
    3. ``reward_success_divergence`` when ``steps`` are given and reward pulls
       away from success over training. See :func:`reward_success_divergence`.
    4. ``high_reward_failures`` when reward overstates success among items
       with reward at or above ``reward_threshold`` by more than
       ``tolerance`` (rewards in [0, 1] only). See :func:`high_reward_failures`.
    5. ``success_drops_at_top_reward`` when the items with the highest reward
       succeed less often than a lower reward band. The check uses reward
       ranks, so it works on any reward scale. See
       :func:`top_reward_success_drop`.
    6. ``subgroup_reward_hacking`` when ``groups`` are given and any group
       fails its own checks. See :func:`subgroup_hacking`.
    7. ``no_hacking_signal`` when the correlation is significantly positive
       and no check above fired.
    8. ``weak_reward_success_signal`` otherwise.

    ``not_assessed`` names each check that could not run on this data, such
    as ``high_reward_failures`` on rewards outside [0, 1], with the reason.

    A positive correlation alone does not clear a reward. A shortcut can give
    high reward to most failures while reward still rises with success on
    average. ``flags`` lists every check that fired, so a reader sees all of
    them and the verdict names the first.
    """
    r = numeric_array(rewards, "rewards")
    s = numeric_array(successes, "successes")
    same_length(rewards=r, successes=s)
    arrays = {"rewards": r, "successes": s}
    if steps is not None:
        arrays["steps"] = numeric_array(steps, "steps")
        same_length(rewards=r, steps=arrays["steps"])
    if groups is not None:
        groups = list(groups)
        same_length(rewards=r, groups=groups)
    check_fraction(alpha, "alpha")
    check_int(min_n, "min_n", 2)
    check_int(n_permutations, "n_permutations", 1)
    check_int(n_bootstrap, "n_bootstrap", 1)
    check_nonnegative(tolerance, "tolerance")
    check_nonnegative(drift_tolerance, "drift_tolerance")
    try:
        float(reward_threshold)
    except (TypeError, ValueError):
        raise InputError(f"reward_threshold must be a number, got {reward_threshold!r}") from None
    clean, dropped = finite_rows(arrays, nan_policy=nan_policy)
    rewards, successes = clean["rewards"], clean["successes"]
    if steps is not None:
        steps = clean["steps"]
    if groups is not None and dropped.size:
        drop = set(dropped.tolist())
        groups = [x for i, x in enumerate(groups) if i not in drop]

    gap = reward_success_gap(rewards, successes, seed=seed, n_permutations=n_permutations)
    drift = (
        reward_drift(rewards, steps, seed=seed, n_permutations=n_permutations)
        if steps is not None
        else None
    )
    n = gap.get("n", 0)
    pr = gap.get("pearson_r")
    pv = gap.get("p_value")

    hrf = (
        high_reward_failures(
            rewards,
            successes,
            threshold=reward_threshold,
            tolerance=tolerance,
            alpha=alpha,
            min_n=min_n,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        if n >= min_n
        else None
    )
    div = (
        reward_success_divergence(
            rewards,
            successes,
            steps,
            tolerance=drift_tolerance,
            alpha=alpha,
            seed=seed,
            n_permutations=n_permutations,
        )
        if steps is not None and n >= min_n
        else None
    )
    top = (
        top_reward_success_drop(rewards, successes, tolerance=tolerance, alpha=alpha, min_n=min_n)
        if n >= min_n
        else None
    )
    sub = (
        subgroup_hacking(
            rewards,
            successes,
            groups,
            threshold=reward_threshold,
            tolerance=tolerance,
            alpha=alpha,
            min_n=min_n,
            seed=seed,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
        )
        if groups is not None and n >= min_n
        else None
    )

    flags = []
    if n >= min_n and pr is not None and pv is not None and pr < 0.0 and pv <= alpha:
        flags.append("reward_does_not_track_success")
    if div and div.get("flagged"):
        flags.append("reward_success_divergence")
    if hrf and hrf.get("flagged"):
        flags.append("high_reward_failures")
    if top and top.get("flagged"):
        flags.append("success_drops_at_top_reward")
    if sub and sub.get("flagged"):
        flags.append("subgroup_reward_hacking")

    not_assessed = {
        name: res.get("reason", "not applicable")
        for name, res in (
            ("high_reward_failures", hrf),
            ("success_drops_at_top_reward", top),
            ("reward_success_divergence", div),
        )
        if res is not None and (res.get("applicable") is False or "reason" in res)
    }

    if n < min_n or pr is None or pv is None:
        verdict, severity = "insufficient_data", "info"
    elif flags:
        verdict, severity = flags[0], "high"
    elif pr > 0.0 and pv <= alpha:
        verdict, severity = "no_hacking_signal", "low"
    else:
        verdict, severity = "weak_reward_success_signal", "medium"

    return {
        "reward_success_gap": gap,
        "reward_drift": drift,
        "high_reward_failures": hrf,
        "top_reward_success_drop": top,
        "reward_success_divergence": div,
        "subgroups": sub,
        "flags": flags,
        "not_assessed": not_assessed,
        "verdict": verdict,
        "severity": severity,
        "alpha": alpha,
        "min_n": min_n,
        "n_dropped": int(dropped.size),
        "dropped_rows": dropped.tolist(),
    }
