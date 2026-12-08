"""Is a forecast calibrated? Two diagnostics R^2 cannot give.

R^2 measures how much variance a forecast explains. It is silent on whether the
forecast is *biased*: always a little too high, or right in direction but too
extreme. The naive persistence rule for volatility is the textbook case of the
second -- volatility mean-reverts, so "next month equals last month" overshoots
in both directions -- and it shows up here as a slope below one.

    mincer_zarnowitz     regress the outcome on the forecast. A calibrated
                         forecast gives intercept 0 and slope 1; a slope below
                         1 means the forecast is too extreme.
    calibration_table    sort rows by the forecast, cut them into equal-count
                         bins, and compare the mean forecast with the mean
                         outcome in each. Shows *where* a bias lives.

And one diagnostic of the model rather than the forecast:

    coefficient_stability  how much each coefficient moves across periods, and
                           whether its sign holds. A coefficient that keeps its
                           sign on independent data is evidence of a real
                           relationship; one that flips is noise.

And one that splits a score by group:

    skill_by_group       skill against a baseline, stock by stock (or any other
                         grouping). Where the model helps, and where it does not.
"""

from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.evaluation.metrics import ArrayLike, _validate


class MZFit(NamedTuple):
    """Mincer-Zarnowitz line. Named because `np.polyfit` returns the reverse order."""

    intercept: float
    slope: float


def mincer_zarnowitz(y_true: ArrayLike, y_pred: ArrayLike) -> MZFit:
    """Intercept and slope of the least-squares line ``y_true ~ y_pred``.

    Point estimates only. No standard errors are given on purpose: with 21-day
    targets built daily, neighbouring rows overlap by twenty days, and the
    textbook formulas would be wildly overconfident.

    Returns
    -------
    MZFit(intercept, slope)
        ``(0, 1)`` for a calibrated forecast.

    Raises
    ------
    ValueError
        If the forecast is constant, which leaves the slope undefined.
    """
    true, pred = _validate(y_true, y_pred)
    centred = pred - pred.mean()
    spread = float(centred @ centred)
    if spread == 0.0:
        raise ValueError("the forecast is constant, so the slope is undefined")
    slope = float(centred @ (true - true.mean())) / spread
    return MZFit(intercept=float(true.mean() - slope * pred.mean()), slope=slope)


def calibration_table(y_true: ArrayLike, y_pred: ArrayLike, *, n_bins: int = 10) -> pd.DataFrame:
    """Mean forecast against mean outcome, in equal-count bins of the forecast.

    Bins are cut by rank rather than by value, so every bin holds the same
    number of rows (to within one) even when the forecast has ties.

    Returns
    -------
    DataFrame
        Indexed by ``bin`` (0 = lowest forecasts), with columns `mean_pred`,
        `mean_true`, `gap` (``mean_true - mean_pred``: positive means the
        forecast was too low) and `count`.
    """
    true, pred = _validate(y_true, y_pred)
    n_bins = operator.index(n_bins)  # a fractional count of bins is a caller error
    if not 2 <= n_bins <= true.size:
        raise ValueError(f"n_bins must be between 2 and the number of rows ({true.size}), got {n_bins}")

    # Ties are broken by row order (stable sort), so equal forecasts may land in
    # neighbouring bins; that is what keeps the counts equal.
    order = np.argsort(pred, kind="stable")
    bins = np.empty(true.size, dtype=np.int64)
    for label, rows in enumerate(np.array_split(order, n_bins)):
        bins[rows] = label

    table = (
        pd.DataFrame({"bin": bins, "pred": pred, "true": true})
        .groupby("bin")
        .agg(mean_pred=("pred", "mean"), mean_true=("true", "mean"), count=("true", "size"))
    )
    table.insert(2, "gap", table["mean_true"] - table["mean_pred"])
    return table


def coefficient_stability(paths: pd.DataFrame) -> pd.DataFrame:
    """Per-feature summary of coefficients estimated on several periods.

    Parameters
    ----------
    paths
        One row per period (in time order), one column per feature -- e.g.
        `runner.coefficient_paths`, or fits on disjoint blocks of years.

    Returns
    -------
    DataFrame
        One row per feature: `mean`, `sd` (sample, ddof=1), `min`, `max`,
        `same_sign`, `sign_changes` and `mean_over_sd`.

        `same_sign` is the share of periods whose sign matches the mean's. An
        exact zero has no sign: a zero coefficient never matches, and a mean
        of exactly zero is matched by nothing. `sign_changes` counts
        neighbouring periods with different signs, so leaving a sign for zero
        and coming back counts twice. `mean_over_sd` is a rough
        signal-to-noise ratio, not a t-statistic -- periods may overlap and are
        not independent -- and is infinite for a constant non-zero column.
    """
    if len(paths) < 2:
        raise ValueError("stability needs coefficients from at least two periods")
    if paths.isna().any().any():
        raise ValueError("coefficient paths contain NaN")
    if not paths.index.is_monotonic_increasing:
        raise ValueError("periods must be in time order: sign changes compare neighbours")

    mean, sd = paths.mean(), paths.std(ddof=1)
    signs, mean_sign = np.sign(paths), np.sign(mean)
    return pd.DataFrame({
        "mean": mean,
        "sd": sd,
        "min": paths.min(),
        "max": paths.max(),
        "same_sign": (signs.eq(mean_sign, axis=1) & signs.ne(0)).mean(),
        "sign_changes": signs.diff().iloc[1:].ne(0).sum(),
        "mean_over_sd": mean / sd,
    })


def skill_by_group(
    y_true: ArrayLike, y_pred: ArrayLike, *, baseline: ArrayLike, groups: ArrayLike | pd.Series
) -> pd.DataFrame:
    """Skill against a baseline, computed separately within each group.

    Each group's skill is `metrics.skill_score` on that group's rows alone, so
    a group's number does not depend on the others. With hundreds of groups
    some will look good or bad by chance; check that the differences repeat on
    a second period before reading anything into them.

    Inputs are matched by position, like every metric in this project: a
    pandas index is ignored, not aligned.

    Returns
    -------
    pandas.DataFrame
        One row per group present in the data, sorted by label value (an
        ordered categorical's own order is not kept). The index carries the
        name of `groups` when it is a named Series, and no name otherwise.
        Columns `n`, `mse`, `mse_baseline` and `skill`
        (``1 - mse / mse_baseline``).

    Raises
    ------
    ValueError
        On mismatched lengths, NaN values or missing group labels, and when
        the baseline is exact within a group (its skill would be 0/0).
    """
    true, pred = _validate(y_true, y_pred)
    _, base = _validate(true, baseline, pred_name="baseline")
    labels = pd.Series(groups).reset_index(drop=True)
    if len(labels) != len(true):
        raise ValueError(f"groups has {len(labels)} labels for {len(true)} rows")
    if labels.isna().any():
        raise ValueError(f"groups has {int(labels.isna().sum())} missing labels")

    errors = pd.DataFrame({"model": (true - pred) ** 2, "baseline": (true - base) ** 2})
    by_group = errors.groupby(labels.to_numpy(), observed=True, sort=True)
    table = pd.DataFrame({
        "n": by_group.size(),
        "mse": by_group["model"].mean(),
        "mse_baseline": by_group["baseline"].mean(),
    })
    exact = table.index[table["mse_baseline"] == 0.0].tolist()
    if exact:
        raise ValueError(f"skill is undefined: the baseline is exact in groups {exact}")
    table["skill"] = 1.0 - table["mse"] / table["mse_baseline"]
    table.index.name = labels.name
    return table
