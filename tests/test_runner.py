"""Tests for `src.evaluation.runner`, the walk-forward loop every experiment shares.

The runner owns three promises that no individual model can keep for itself:
each fold's scaler and model see training rows only; the out-of-sample R^2 is
measured against the training mean; and every candidate in a comparison is
scored on exactly the same rows. These tests pin those down with spies and
synthetic data, so a failure points at the loop rather than at a model.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import r2_score as sklearn_r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as SklearnScaler

from src.evaluation.baselines import FittedPersistenceBaseline, PersistenceBaseline
from src.evaluation.metrics import r_squared
from src.evaluation.runner import (
    Candidate,
    coefficient_paths,
    predict_walk_forward,
    summarize,
    walk_forward,
)
from src.evaluation.splitters import WalkForwardSplitter
from src.models.linear_regression import LinearRegression


@pytest.fixture
def frame():
    """Two tickers, 2000-2004, a target that is 2x a feature plus noise."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2000-01-03", "2004-12-31")
    parts = []
    for ticker, level in (("AAA", 10.0), ("BBB", 50.0)):
        x = level + rng.normal(0.0, 1.0, len(dates)).cumsum()
        parts.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "x": x,
            "noise": rng.normal(size=len(dates)),
            "y": 2.0 * x + rng.normal(0.0, 0.5, len(dates)),
        }))
    out = pd.concat(parts, ignore_index=True)
    out["ticker"] = out["ticker"].astype("category")
    return out


@pytest.fixture
def splitter():
    return WalkForwardSplitter(horizon=1, first_test_year=2002, last_test_year=2004,
                               min_train_rows=10, min_test_rows=10)


class Spy:
    """Records what it was fitted on and predicts the training mean."""

    instances: list["Spy"] = []

    def __init__(self):
        Spy.instances.append(self)
        self.X_train = None
        self.X_test = None

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        self.X_test = np.asarray(X, dtype=float)
        return np.full(len(self.X_test), self.mean_)


@pytest.fixture(autouse=True)
def reset_spy():
    Spy.instances = []


class TestOutputShape:
    def test_one_row_per_fold_and_candidate(self, frame, splitter):
        candidates = [
            Candidate("ols", ("x",), LinearRegression),
            Candidate("persistence", ("x",), PersistenceBaseline, scale=False),
        ]
        results = walk_forward(frame, target="y", candidates=candidates, splitter=splitter)
        assert len(results) == 3 * 2
        assert set(results["candidate"]) == {"ols", "persistence"}
        assert sorted(results["year"].unique()) == [2002, 2003, 2004]

    def test_reports_every_metric(self, frame, splitter):
        results = walk_forward(frame, target="y", splitter=splitter,
                               candidates=[Candidate("ols", ("x",), LinearRegression)])
        for column in ("year", "candidate", "n_train", "n_test", "rmse", "mae",
                       "median_ae", "r2_oos", "r2_self", "coef", "intercept"):
            assert column in results.columns

    def test_records_coefficients_when_the_model_has_them(self, frame, splitter):
        results = walk_forward(frame, target="y", splitter=splitter, candidates=[
            Candidate("ols", ("x",), LinearRegression, scale=False),
            Candidate("persistence", ("x",), PersistenceBaseline, scale=False),
        ])
        ols = results[results["candidate"] == "ols"]
        assert all(c[0] == pytest.approx(2.0, rel=0.05) for c in ols["coef"])
        persistence = results[results["candidate"] == "persistence"]
        assert all(c == () for c in persistence["coef"])
        assert persistence["intercept"].isna().all()


class TestFoldDiscipline:
    def test_scaler_is_fitted_on_training_rows_only(self, frame, splitter):
        walk_forward(frame, target="y", splitter=splitter,
                     candidates=[Candidate("spy", ("x",), Spy, scale=True)])
        for spy in Spy.instances:
            assert spy.X_train.mean() == pytest.approx(0.0, abs=1e-9)
            assert spy.X_train.std() == pytest.approx(1.0, rel=1e-9)
            # Test rows use the training yardstick, so they are not re-centred.
            assert abs(spy.X_test.mean()) > 1e-3

    def test_unscaled_candidates_see_raw_values(self, frame, splitter):
        walk_forward(frame, target="y", splitter=splitter,
                     candidates=[Candidate("spy", ("x",), Spy, scale=False)])
        assert Spy.instances[0].X_train.mean() > 5.0

    def test_a_fresh_model_is_built_for_every_fold(self, frame, splitter):
        walk_forward(frame, target="y", splitter=splitter,
                     candidates=[Candidate("spy", ("x",), Spy)])
        assert len(Spy.instances) == 3
        assert len({id(s) for s in Spy.instances}) == 3

    def test_r2_oos_uses_the_training_mean(self, frame, splitter):
        results = walk_forward(frame, target="y", splitter=splitter,
                               candidates=[Candidate("ols", ("x",), LinearRegression)])
        fold = next(iter(splitter.split(frame)))
        train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]
        model = LinearRegression().fit(
            (train[["x"]] - train["x"].mean()) / train["x"].std(ddof=0), train["y"])
        pred = model.predict((test[["x"]] - train["x"].mean()) / train["x"].std(ddof=0))
        expected = r_squared(test["y"], pred, reference=float(train["y"].mean()))
        first = results[results["year"] == fold.year].iloc[0]
        assert first["r2_oos"] == pytest.approx(expected, rel=1e-12)

    def test_mean_predictor_scores_exactly_zero_oos(self, frame, splitter):
        """The spy predicts the training mean: R^2(oos) must be 0 by definition."""
        results = walk_forward(frame, target="y", splitter=splitter,
                               candidates=[Candidate("spy", ("x",), Spy)])
        assert results["r2_oos"].to_numpy() == pytest.approx(np.zeros(3), abs=1e-12)

    def test_all_candidates_are_scored_on_the_same_rows(self, frame, splitter):
        """Checked on what each candidate actually received, not on fold metadata.

        Two spies with different feature sets, one scaled and one not: per fold
        they must see the same number of rows and the very same targets.
        """
        walk_forward(frame, target="y", splitter=splitter, candidates=[
            Candidate("a", ("x", "noise"), Spy, scale=True),
            Candidate("b", ("noise",), Spy, scale=False),
        ])
        pairs = list(zip(Spy.instances[0::2], Spy.instances[1::2]))
        assert len(pairs) == 3
        for first, second in pairs:
            assert len(first.X_train) == len(second.X_train)
            assert len(first.X_test) == len(second.X_test)
            np.testing.assert_array_equal(first.y_train, second.y_train)

    def test_baseline_with_a_single_feature_runs_alongside_a_wider_model(self, frame, splitter):
        results = walk_forward(frame, target="y", splitter=splitter, candidates=[
            Candidate("ols", ("x", "noise"), LinearRegression),
            Candidate("fitted", ("x",), FittedPersistenceBaseline, scale=False),
        ])
        assert results.groupby("year").size().eq(2).all()


class TestValidation:
    def test_rejects_a_missing_feature(self, frame, splitter):
        with pytest.raises(ValueError, match="missing"):
            walk_forward(frame, target="y", splitter=splitter,
                         candidates=[Candidate("ols", ("absent",), LinearRegression)])

    def test_rejects_a_missing_target(self, frame, splitter):
        with pytest.raises(ValueError, match="missing"):
            walk_forward(frame, target="absent", splitter=splitter,
                         candidates=[Candidate("ols", ("x",), LinearRegression)])

    def test_rejects_duplicate_candidate_names(self, frame, splitter):
        with pytest.raises(ValueError, match="unique"):
            walk_forward(frame, target="y", splitter=splitter, candidates=[
                Candidate("same", ("x",), LinearRegression),
                Candidate("same", ("x",), PersistenceBaseline, scale=False),
            ])

    def test_rejects_an_empty_candidate_list(self, frame, splitter):
        with pytest.raises(ValueError, match="candidate"):
            walk_forward(frame, target="y", splitter=splitter, candidates=[])

    def test_rejects_a_candidate_without_features(self):
        with pytest.raises(ValueError, match="feature"):
            Candidate("empty", (), LinearRegression)

    def test_rejects_missing_values(self, frame, splitter):
        """Raised by the scaler or estimator input checks, never scored silently."""
        holed = frame.copy()
        holed.loc[5, "x"] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            walk_forward(holed, target="y", splitter=splitter,
                         candidates=[Candidate("ols", ("x",), LinearRegression)])

    def test_raises_when_no_fold_qualifies(self, frame):
        strict = WalkForwardSplitter(horizon=1, first_test_year=2002, last_test_year=2004,
                                     min_train_rows=10**9)
        with pytest.raises(ValueError, match="no fold"):
            walk_forward(frame, target="y", splitter=strict,
                         candidates=[Candidate("ols", ("x",), LinearRegression)])


class TestSummarize:
    @pytest.fixture
    def results(self):
        return pd.DataFrame({
            "year": [2001, 2001, 2002, 2002, 2003, 2003],
            "candidate": ["model", "base"] * 3,
            "rmse": [1.0, 2.0, 3.0, 2.5, 1.0, 1.5],
            "mae": [0.8, 1.6, 2.0, 2.0, 0.7, 1.2],
            "r2_oos": [0.6, 0.2, 0.1, 0.3, 0.7, 0.5],
        })

    def test_counts_folds_won_against_the_baseline(self, results):
        table = summarize(results, baseline="base")
        assert table.loc["model", "wins"] == 2
        assert table.loc["model", "folds"] == 3

    def test_baseline_has_no_win_count(self, results):
        assert np.isnan(summarize(results, baseline="base").loc["base", "wins"])

    def test_reports_mean_median_and_worst_r2(self, results):
        row = summarize(results, baseline="base").loc["model"]
        assert row["r2_mean"] == pytest.approx(np.mean([0.6, 0.1, 0.7]))
        assert row["r2_median"] == pytest.approx(0.6)
        assert row["r2_worst"] == pytest.approx(0.1)
        assert row["rmse_ratio"] == pytest.approx(np.mean([1.0 / 2.0, 3.0 / 2.5, 1.0 / 1.5]))

    def test_rejects_an_unknown_baseline(self, results):
        with pytest.raises(ValueError, match="baseline"):
            summarize(results, baseline="absent")

    def test_rejects_results_with_a_missing_fold(self, results):
        """Found in review: a gap used to count as a loss and shrink the ratio."""
        gapped = results.drop(index=3)  # the baseline's 2002 row
        with pytest.raises(ValueError, match="2002"):
            summarize(gapped, baseline="base")

    def test_keeps_the_candidates_in_their_original_order(self, results):
        assert list(summarize(results, baseline="base").index) == ["model", "base"]

    def test_a_tie_is_not_a_win(self, results):
        tied = results.copy()
        tied.loc[0, "rmse"] = 2.0  # model equals baseline in 2001
        assert summarize(tied, baseline="base").loc["model", "wins"] == 1


class TestPredictions:
    """`predict_walk_forward`: the same loop, keeping every out-of-sample prediction.

    Experiment 0 cannot be taken apart from fold averages: residuals over time
    and error against price level need the predictions row by row.
    """

    @pytest.fixture
    def candidates(self):
        return [
            Candidate("ols", ("x", "noise"), LinearRegression),
            Candidate("persistence", ("x",), PersistenceBaseline, scale=False),
        ]

    def test_one_row_per_test_row_and_candidate(self, frame, splitter, candidates):
        preds = predict_walk_forward(frame, target="y", candidates=candidates,
                                     splitter=splitter)
        n_test = sum(f.n_test for f in splitter.split(frame))
        assert len(preds) == 2 * n_test
        assert list(preds.columns) == ["year", "candidate", "y_true", "y_pred"]

    def test_index_points_back_to_the_frame(self, frame, splitter, candidates):
        preds = predict_walk_forward(frame, target="y", candidates=candidates,
                                     splitter=splitter)
        assert preds.index.name == "row"
        np.testing.assert_array_equal(preds["y_true"], frame.loc[preds.index, "y"])
        persistence = preds[preds["candidate"] == "persistence"]
        np.testing.assert_array_equal(persistence["y_pred"],
                                      frame.loc[persistence.index, "x"])

    def test_index_labels_survive_a_frame_that_is_not_numbered_from_zero(
            self, frame, splitter, candidates):
        """Found in review: on a 0..n-1 index, label and position coincide and a
        mix-up would pass. Labels here are neither positions nor in order."""
        relabelled = frame.set_axis(np.random.default_rng(3).permutation(len(frame)) * 3 + 7)
        preds = predict_walk_forward(relabelled, target="y", candidates=candidates,
                                     splitter=splitter)
        assert preds.index.isin(relabelled.index).all()
        np.testing.assert_array_equal(preds["y_true"], relabelled.loc[preds.index, "y"])
        years = relabelled.loc[preds.index, "date"].dt.year
        np.testing.assert_array_equal(preds["year"], years)

    def test_rejects_a_frame_with_repeated_index_labels(self, frame, splitter, candidates):
        """Found in review: `frame.loc[result.index]` would then fetch the wrong rows."""
        repeated = frame.set_axis(np.arange(len(frame)) % 100)
        with pytest.raises(ValueError, match="index must be unique"):
            predict_walk_forward(repeated, target="y", candidates=candidates,
                                 splitter=splitter)
        with pytest.raises(ValueError, match="index must be unique"):
            walk_forward(repeated, target="y", candidates=candidates, splitter=splitter)

    def test_rescores_to_exactly_what_walk_forward_reports(self, frame, splitter, candidates):
        """One loop behind both functions: the two outputs cannot disagree."""
        kwargs = dict(target="y", candidates=candidates, splitter=splitter)
        preds = predict_walk_forward(frame, **kwargs)
        results = walk_forward(frame, **kwargs).set_index(["year", "candidate"])
        for (year, name), group in preds.groupby(["year", "candidate"], sort=False):
            rmse = np.sqrt(np.mean((group["y_true"] - group["y_pred"]) ** 2))
            assert rmse == pytest.approx(results.loc[(year, name), "rmse"], rel=1e-12)

    def test_keeps_the_years_apart(self, frame, splitter, candidates):
        preds = predict_walk_forward(frame, target="y", candidates=candidates,
                                     splitter=splitter)
        years = frame.loc[preds.index, "date"].dt.year
        np.testing.assert_array_equal(preds["year"], years)

    def test_validates_like_walk_forward(self, frame, splitter):
        with pytest.raises(ValueError, match="missing"):
            predict_walk_forward(frame, target="y", splitter=splitter,
                                 candidates=[Candidate("ols", ("absent",), LinearRegression)])

    def test_raises_when_no_fold_qualifies(self, frame):
        strict = WalkForwardSplitter(horizon=1, first_test_year=2002, last_test_year=2004,
                                     min_train_rows=10**9, min_test_rows=10)
        with pytest.raises(ValueError, match="no fold"):
            predict_walk_forward(frame, target="y", splitter=strict,
                                 candidates=[Candidate("ols", ("x",), LinearRegression)])


class TestCoefficientPaths:
    """The `coef` tuples of one candidate, as a year x feature table."""

    @pytest.fixture
    def ols(self):
        return Candidate("ols", ("x", "noise"), LinearRegression, scale=False)

    def test_one_row_per_fold_one_column_per_feature(self, frame, splitter, ols):
        results = walk_forward(frame, target="y", candidates=[ols], splitter=splitter)
        paths = coefficient_paths(results, ols)
        assert list(paths.columns) == ["x", "noise"]
        assert paths.index.name == "year"
        assert paths.index.tolist() == [2002, 2003, 2004]

    def test_values_are_the_fitted_coefficients(self, frame, splitter, ols):
        results = walk_forward(frame, target="y", candidates=[ols], splitter=splitter)
        paths = coefficient_paths(results, ols)
        assert paths["x"].to_numpy() == pytest.approx(np.full(3, 2.0), rel=0.05)
        assert paths["noise"].abs().max() < 0.1

    def test_picks_the_named_candidate_only(self, frame, splitter, ols):
        other = Candidate("other", ("noise",), LinearRegression, scale=False)
        results = walk_forward(frame, target="y", candidates=[ols, other], splitter=splitter)
        assert list(coefficient_paths(results, other).columns) == ["noise"]

    def test_rejects_an_unknown_candidate(self, frame, splitter, ols):
        results = walk_forward(frame, target="y", candidates=[ols], splitter=splitter)
        with pytest.raises(ValueError, match="no results"):
            coefficient_paths(results, Candidate("absent", ("x",), LinearRegression))

    @pytest.fixture
    def hand_built(self):
        return pd.DataFrame({
            "year": [2003, 2002, 2004],
            "candidate": ["ols"] * 3,
            "coef": [(2.0, 0.1), (1.9, 0.0), (2.1, -0.1)],
        })

    def test_sorts_the_years(self, hand_built, ols):
        paths = coefficient_paths(hand_built, ols)
        assert paths.index.tolist() == [2002, 2003, 2004]
        assert paths["x"].tolist() == [1.9, 2.0, 2.1]

    def test_rejects_a_repeated_year(self, hand_built, ols):
        twice = pd.concat([hand_built, hand_built.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="2003"):
            coefficient_paths(twice, ols)

    def test_rejects_the_wrong_number_of_coefficients(self, hand_built):
        wider = Candidate("ols", ("x", "noise", "extra"), LinearRegression)
        with pytest.raises(ValueError, match="expected 3"):
            coefficient_paths(hand_built, wider)

    def test_rejects_a_candidate_without_coefficients(self, frame, splitter):
        rule = Candidate("rule", ("x",), PersistenceBaseline, scale=False)
        results = walk_forward(frame, target="y", candidates=[rule], splitter=splitter)
        with pytest.raises(ValueError, match="coefficients"):
            coefficient_paths(results, rule)


class TestEndToEnd:
    def test_persistence_ties_ols_when_the_answer_is_the_last_value(self):
        """Experiment 0 in miniature: target = tomorrow's value of a random walk.

        With today's value as a feature, least squares can only rediscover
        "tomorrow equals today". It should neither clearly win nor clearly lose.
        """
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2000-01-03", "2004-12-31")
        parts = []
        for ticker in ("AAA", "BBB", "CCC"):
            walk = 100.0 + rng.normal(0.0, 1.0, len(dates) + 1).cumsum()
            parts.append(pd.DataFrame({"date": dates, "ticker": ticker,
                                       "today": walk[:-1], "y": walk[1:]}))
        frame = pd.concat(parts, ignore_index=True)
        frame["ticker"] = frame["ticker"].astype("category")
        splitter = WalkForwardSplitter(horizon=1, first_test_year=2002, last_test_year=2004,
                                       min_train_rows=10, min_test_rows=10)

        results = walk_forward(frame, target="y", splitter=splitter, candidates=[
            Candidate("ols", ("today",), LinearRegression, scale=False),
            Candidate("persistence", ("today",), PersistenceBaseline, scale=False),
        ])
        table = summarize(results, baseline="persistence")
        assert table.loc["ols", "rmse_ratio"] == pytest.approx(1.0, abs=0.02)
        assert all(c[0] == pytest.approx(1.0, abs=0.02)
                   for c in results.loc[results["candidate"] == "ols", "coef"])


class TestSklearnEstimators:
    """The runner only needs `fit`/`predict`, so sklearn models run through it as is.

    This is how Experiment 1 is checked against sklearn fold by fold: same
    folds, same rows, an sklearn pipeline in place of the from-scratch scaler
    and model.
    """

    @pytest.fixture
    def pair(self):
        return [
            Candidate("scratch", ("x", "noise"), LinearRegression),
            Candidate("sklearn", ("x", "noise"),
                      lambda: make_pipeline(SklearnScaler(), SklearnLinearRegression()),
                      scale=False),
        ]

    def test_an_sklearn_pipeline_reproduces_the_scratch_predictions(self, frame, splitter, pair):
        """Shows the loop runs sklearn objects unchanged. It cannot check the scaling:
        least-squares predictions do not change when the features are rescaled."""
        preds = predict_walk_forward(frame, target="y", candidates=pair, splitter=splitter)
        wide = preds.pivot_table(index=preds.index, columns="candidate", values="y_pred")

        np.testing.assert_allclose(wide["sklearn"], wide["scratch"], rtol=0, atol=1e-10)

    def test_both_get_the_same_out_of_sample_r2(self, frame, splitter, pair):
        results = walk_forward(frame, target="y", candidates=pair, splitter=splitter)
        r2 = results.pivot(index="year", columns="candidate", values="r2_oos")

        np.testing.assert_allclose(r2["sklearn"], r2["scratch"], rtol=0, atol=1e-12)

    def test_r2_self_is_what_sklearn_r2_score_reports(self, frame, splitter, pair):
        """`r2_score` uses the test-year mean: `r2_self`, not the headline `r2_oos`."""
        results = walk_forward(frame, target="y", candidates=pair[:1], splitter=splitter)
        preds = predict_walk_forward(frame, target="y", candidates=pair[:1], splitter=splitter)
        expected = preds.groupby("year").apply(
            lambda g: sklearn_r2_score(g["y_true"], g["y_pred"]), include_groups=False)

        by_year = results.set_index("year")
        np.testing.assert_allclose(by_year["r2_self"], expected, rtol=1e-12)
        assert (by_year["r2_oos"] > by_year["r2_self"]).all()  # the training mean is never a better reference

    def test_a_pipeline_exposes_no_coefficients(self, frame, splitter, pair):
        """`coef_` lives on the pipeline's last step, so the runner records none."""
        results = walk_forward(frame, target="y", candidates=pair[1:], splitter=splitter)

        assert set(results["coef"]) == {()}
        with pytest.raises(ValueError, match="no coefficients"):
            coefficient_paths(results, pair[1])
