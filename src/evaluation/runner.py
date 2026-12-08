"""The walk-forward loop every experiment shares.

For each fold: fit a scaler on the training rows, fit every candidate, predict
the test year, score it. One loop for every experiment, so the protocol cannot
drift between them, and the notebooks stay thin.

Three promises live here rather than in any model, because no model can keep
them for itself:

1. **Training rows only.** The scaler and the model are built fresh for each
   fold and see nothing from the test year. The embargo that separates the two
   is the splitter's job (`splitters.py`).
2. **The out-of-sample R^2 is measured against the training mean**, never the
   test mean (see `metrics.r_squared`).
3. **Every candidate is scored on exactly the same rows**, so a model and its
   baseline are compared like for like.

A candidate is anything with ``fit(X, y)`` and ``predict(X)``: the estimators in
`src.models`, and the persistence baselines given a single feature column.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_scores
from src.evaluation.splitters import WalkForwardSplitter
from src.models.scaler import StandardScaler


class Estimator(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...

    def predict(self, X: Any) -> np.ndarray: ...


@dataclass(frozen=True)
class Candidate:
    """One competitor in a walk-forward comparison.

    Parameters
    ----------
    name
        Label in the results. Must be unique within a comparison.
    features
        Columns of the frame the candidate sees.
    make
        Zero-argument factory returning a fresh, unfitted estimator. A class
        works (``LinearRegression``); so does ``lambda: RidgeRegression(10.0)``.
    scale
        Standardise the features with a scaler fitted on the training rows.
        Turn it off for baselines that return a feature as their prediction
        (persistence would otherwise predict a z-score).
    """

    name: str
    features: tuple[str, ...]
    make: Callable[[], Estimator]
    scale: bool = True

    def __post_init__(self) -> None:
        if not self.features:
            raise ValueError(f"candidate {self.name!r} has no features")


def _validate(frame: pd.DataFrame, target: str, candidates: Sequence[Candidate]) -> None:
    """Refuse inputs that would run but answer a different question."""
    if not frame.index.is_unique:
        # Predictions are keyed by index label; a repeated label would make
        # `frame.loc[result.index]` fetch rows that were never predicted.
        raise ValueError("frame index must be unique; use reset_index(drop=True)")
    if not candidates:
        raise ValueError("at least one candidate is required")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"candidate names must be unique, got {names}")
    needed = {target, *(f for c in candidates for f in c.features)}
    missing = sorted(needed - set(frame.columns))
    if missing:
        raise ValueError(f"columns missing from the frame: {missing}")


@dataclass(frozen=True, eq=False)
class _FoldFit:
    """One candidate fitted on one fold, with its test-year predictions.

    `y_test` is shared by every candidate of a fold, so both arrays are
    read-only: a consumer that edited one in place would change what the next
    candidate is scored against.
    """

    year: int
    candidate: str
    n_train: int
    n_test: int
    train_mean: float
    test_index: pd.Index
    y_test: np.ndarray
    y_pred: np.ndarray
    model: Estimator


def _fit_predict(
    candidate: Candidate, train: pd.DataFrame, test: pd.DataFrame, y_train: np.ndarray
) -> tuple[Any, np.ndarray]:
    """Fit a fresh candidate on the training rows and predict the test rows."""
    columns = list(candidate.features)
    X_train, X_test = train[columns], test[columns]
    if candidate.scale:
        scaler = StandardScaler().fit(X_train)
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    model = candidate.make().fit(X_train, y_train)
    return model, _frozen(model.predict(X_test))


def _frozen(values: Any) -> np.ndarray:
    """A read-only float copy, detached from any frame it may have viewed."""
    array = np.array(values, dtype=float).ravel()
    array.setflags(write=False)
    return array


def _run(
    frame: pd.DataFrame,
    target: str,
    candidates: Sequence[Candidate],
    splitter: WalkForwardSplitter,
) -> Iterator[_FoldFit]:
    """The loop itself, shared by `walk_forward` and `predict_walk_forward`.

    Validates before returning, so a bad input fails at the call rather than
    at the first `next()` on the generator.
    """
    _validate(frame, target, candidates)
    return _iterate(frame, target, candidates, splitter)


def _iterate(
    frame: pd.DataFrame,
    target: str,
    candidates: Sequence[Candidate],
    splitter: WalkForwardSplitter,
) -> Iterator[_FoldFit]:
    produced = False
    for fold in splitter.split(frame):
        train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]
        y_train = train[target].to_numpy(dtype=float)
        y_test = _frozen(test[target])
        for candidate in candidates:
            model, y_pred = _fit_predict(candidate, train, test, y_train)
            produced = True
            yield _FoldFit(
                year=fold.year, candidate=candidate.name, n_train=fold.n_train,
                n_test=fold.n_test, train_mean=float(y_train.mean()),
                test_index=test.index, y_test=y_test, y_pred=y_pred, model=model,
            )

    if not produced:
        raise ValueError("no fold qualified: check the splitter's years and minimum sizes")


def _score(fit: _FoldFit) -> dict[str, Any]:
    """Scores and coefficients for one fitted fold."""
    scores = regression_scores(fit.y_test, fit.y_pred, reference=fit.train_mean)
    coef = getattr(fit.model, "coef_", None)
    intercept = getattr(fit.model, "intercept_", None)
    return {
        "rmse": scores.rmse,
        "mae": scores.mae,
        "median_ae": scores.median_ae,
        "r2_oos": scores.r2_oos,
        "r2_self": scores.r2_self,
        "coef": () if coef is None else tuple(float(c) for c in np.ravel(coef)),
        "intercept": np.nan if intercept is None else float(intercept),
    }


def walk_forward(
    frame: pd.DataFrame,
    *,
    target: str,
    candidates: Sequence[Candidate],
    splitter: WalkForwardSplitter,
) -> pd.DataFrame:
    """Run every candidate through every fold.

    Parameters
    ----------
    frame
        Rows with `date`, `ticker`, the target and every candidate's features,
        sorted by (ticker, date), with no missing values.
    target
        Column to predict.
    candidates
        The competitors, scored on identical rows.
    splitter
        Produces the folds, embargo included. Its `horizon` should match the
        target's reach.

    Returns
    -------
    DataFrame
        One row per (fold, candidate): `year`, `candidate`, `n_train`,
        `n_test`, `rmse`, `mae`, `median_ae`, `r2_oos`, `r2_self`, `coef`
        (tuple, empty for models without coefficients) and `intercept`.

        For a candidate with ``scale=True``, `coef` and `intercept` are in
        **standardised units**: per training standard deviation of each
        feature, using that fold's scaler. They show direction and relative
        size, but a change across folds can come from the scaler as well as
        the model. Use ``scale=False`` when original units matter, as in
        Experiment 0, where least squares is unaffected by scaling anyway.
    """
    return pd.DataFrame([
        {"year": fit.year, "candidate": fit.candidate, "n_train": fit.n_train,
         "n_test": fit.n_test, **_score(fit)}
        for fit in _run(frame, target, candidates, splitter)
    ])


def predict_walk_forward(
    frame: pd.DataFrame,
    *,
    target: str,
    candidates: Sequence[Candidate],
    splitter: WalkForwardSplitter,
) -> pd.DataFrame:
    """The same loop as `walk_forward`, returning predictions instead of scores.

    Fold averages answer "how good?"; residual analysis needs the predictions
    themselves -- error over time, error against the price level, the same
    forecast re-expressed as a return. Arguments are those of `walk_forward`.
    Rescoring this output per (year, candidate) reproduces its `rmse`, `mae`
    and `median_ae`; `r2_oos` needs each fold's training mean, which is not
    carried here.

    Returns
    -------
    DataFrame
        Long format, one row per (test row, candidate): `year`, `candidate`,
        `y_true`, `y_pred`. The index, named ``row``, is the frame's index
        label of each test row, so ``frame.loc[result.index]`` recovers the
        date, ticker and features.
    """
    parts = [
        pd.DataFrame(
            {"year": fit.year, "candidate": fit.candidate,
             "y_true": fit.y_test, "y_pred": fit.y_pred},
            index=fit.test_index,
        )
        for fit in _run(frame, target, candidates, splitter)
    ]
    result = pd.concat(parts)
    result.index.name = "row"
    return result


def coefficient_paths(results: pd.DataFrame, candidate: Candidate) -> pd.DataFrame:
    """One candidate's coefficients, fold by fold: a year x feature table.

    Units follow the candidate's `scale` setting (see `walk_forward`). Under the
    expanding walk-forward, neighbouring folds share almost all their training
    rows, so these paths understate how much a coefficient really moves; fit
    on disjoint periods to test stability.
    """
    rows = results[results["candidate"] == candidate.name].sort_values("year")
    if rows.empty:
        raise ValueError(f"no results for candidate {candidate.name!r}")
    repeated = sorted(set(rows.loc[rows["year"].duplicated(), "year"]))
    if repeated:
        raise ValueError(f"candidate {candidate.name!r} has repeated years {repeated}")

    expected = len(candidate.features)
    lengths = {len(c) for c in rows["coef"]}
    if lengths == {0}:
        raise ValueError(f"candidate {candidate.name!r} has no coefficients (no coef_)")
    if lengths != {expected}:
        raise ValueError(
            f"candidate {candidate.name!r}: got {sorted(lengths)} coefficients, expected {expected}"
        )
    return pd.DataFrame(rows["coef"].tolist(), columns=list(candidate.features),
                        index=pd.Index(rows["year"].to_numpy(), name="year"))


def summarize(results: pd.DataFrame, *, baseline: str) -> pd.DataFrame:
    """One line per candidate, judged against a named baseline.

    Columns: `folds`; `r2_mean`, `r2_median` and `r2_worst` (out-of-sample);
    `rmse_mean`; `rmse_ratio`, the mean per-fold RMSE relative to the
    baseline's; and `wins`, the folds where the candidate's RMSE is strictly
    lower than the baseline's (NaN for the baseline itself).

    Wins and ratios are computed fold by fold, never from the averages, so a
    single crisis year cannot hide a model that loses most of the time.
    """
    if baseline not in set(results["candidate"]):
        raise ValueError(f"baseline {baseline!r} is not among the candidates")

    order = list(dict.fromkeys(results["candidate"]))
    rmse = results.pivot(index="year", columns="candidate", values="rmse")[order]
    r2 = results.pivot(index="year", columns="candidate", values="r2_oos")[order]

    # A year missing for any candidate would count as a loss for it and quietly
    # shrink everyone else's ratio. `walk_forward` never leaves gaps; filtered
    # or hand-built results can, so they are refused rather than half-scored.
    gaps = rmse.index[rmse.isna().any(axis=1)].tolist()
    if gaps:
        raise ValueError(f"some candidates have no result for years {gaps}")
    reference = rmse[baseline]

    table = pd.DataFrame({
        "folds": rmse.count(),
        "r2_mean": r2.mean(),
        "r2_median": r2.median(),
        "r2_worst": r2.min(),
        "rmse_mean": rmse.mean(),
        "rmse_ratio": rmse.div(reference, axis=0).mean(),
        "wins": rmse.lt(reference, axis=0).sum().astype(float),
    })
    table.loc[baseline, "wins"] = np.nan
    table.index.name = "candidate"
    return table
