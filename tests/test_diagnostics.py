"""Tests for `src.evaluation.diagnostics`: is a forecast calibrated?

R^2 says how much variance a forecast explains; it does not say whether the
forecast is *biased* -- systematically too high, or too extreme. These two
diagnostics answer that, and each is checked against a hand-computable case
and against numpy's own least squares.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import (
    calibration_table,
    coefficient_stability,
    mincer_zarnowitz,
    skill_by_group,
)
from src.evaluation.metrics import skill_score


@pytest.fixture
def noisy():
    rng = np.random.default_rng(7)
    pred = rng.normal(-1.3, 0.4, 5_000)
    return 0.1 + 0.8 * pred + rng.normal(0, 0.3, 5_000), pred


class TestMincerZarnowitz:
    """Regress the outcome on the forecast: a calibrated forecast gives (0, 1)."""

    def test_a_perfect_forecast_gives_zero_and_one(self, noisy):
        _, pred = noisy
        intercept, slope = mincer_zarnowitz(pred, pred)
        assert intercept == pytest.approx(0.0, abs=1e-12)
        assert slope == pytest.approx(1.0, rel=1e-12)

    def test_recovers_an_exact_line(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        intercept, slope = mincer_zarnowitz(2.0 + 0.5 * pred, pred)
        assert (intercept, slope) == pytest.approx((2.0, 0.5))

    def test_matches_numpy_least_squares(self, noisy):
        y, pred = noisy
        slope, intercept = np.polyfit(pred, y, 1)
        assert mincer_zarnowitz(y, pred) == pytest.approx((intercept, slope), rel=1e-10)

    def test_a_too_extreme_forecast_has_a_slope_below_one(self, noisy):
        """The naive persistence rule's failure mode: right direction, too far."""
        y, pred = noisy
        assert mincer_zarnowitz(y, pred)[1] < 1.0

    def test_fields_are_named(self, noisy):
        """np.polyfit returns (slope, intercept); naming the fields prevents a swap."""
        y, pred = noisy
        fit = mincer_zarnowitz(y, pred)
        assert (fit.intercept, fit.slope) == tuple(fit)

    def test_rejects_a_constant_forecast(self):
        with pytest.raises(ValueError, match="constant"):
            mincer_zarnowitz([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            mincer_zarnowitz([1.0, 2.0, 3.0], [1.0, 2.0])


class TestCalibrationTable:
    def test_one_row_per_bin_and_every_row_counted(self, noisy):
        y, pred = noisy
        table = calibration_table(y, pred, n_bins=10)
        assert len(table) == 10
        assert table["count"].sum() == len(y)
        assert list(table.columns) == ["mean_pred", "mean_true", "gap", "count"]

    def test_bins_are_ordered_by_the_forecast(self, noisy):
        y, pred = noisy
        assert calibration_table(y, pred, n_bins=10)["mean_pred"].is_monotonic_increasing

    def test_a_perfect_forecast_has_no_gap(self, noisy):
        _, pred = noisy
        table = calibration_table(pred, pred, n_bins=5)
        np.testing.assert_allclose(table["gap"], 0.0, atol=1e-12)

    def test_gap_is_outcome_minus_forecast(self, noisy):
        y, pred = noisy
        table = calibration_table(y, pred, n_bins=4)
        np.testing.assert_allclose(table["gap"], table["mean_true"] - table["mean_pred"])

    def test_hand_computed(self):
        table = calibration_table([0.0, 2.0, 10.0, 14.0], [1.0, 2.0, 11.0, 12.0], n_bins=2)
        assert table["mean_pred"].tolist() == [1.5, 11.5]
        assert table["mean_true"].tolist() == [1.0, 12.0]
        assert table["count"].tolist() == [2, 2]

    def test_hand_computed_on_a_shuffled_forecast(self):
        """Found in review: a sorted forecast cannot catch rows mis-assigned to bins."""
        table = calibration_table([14.0, 0.0, 10.0, 2.0], [12.0, 1.0, 11.0, 2.0], n_bins=2)
        assert table["mean_pred"].tolist() == [1.5, 11.5]
        assert table["mean_true"].tolist() == [1.0, 12.0]
        assert table["gap"].tolist() == [-0.5, 0.5]

    def test_matches_an_independent_sort_and_split(self, noisy):
        y, pred = noisy
        order = np.argsort(pred, kind="stable")
        expected = [y[chunk].mean() for chunk in np.array_split(order, 7)]
        np.testing.assert_allclose(calibration_table(y, pred, n_bins=7)["mean_true"], expected)

    def test_tied_forecasts_still_fill_equal_bins(self):
        table = calibration_table(np.arange(10.0), np.full(10, 3.0), n_bins=2)
        assert table["count"].tolist() == [5, 5]
        assert table["mean_pred"].tolist() == [3.0, 3.0]

    def test_one_row_per_bin_at_the_limit(self):
        table = calibration_table([3.0, 1.0, 2.0], [30.0, 10.0, 20.0], n_bins=3)
        assert table["count"].tolist() == [1, 1, 1]
        assert table["mean_true"].tolist() == [1.0, 2.0, 3.0]

    def test_rejects_a_fractional_number_of_bins(self):
        with pytest.raises(TypeError):
            calibration_table([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], n_bins=2.5)

    def test_bins_hold_equal_counts(self, noisy):
        y, pred = noisy
        counts = calibration_table(y, pred, n_bins=10)["count"]
        assert counts.max() - counts.min() <= 1

    @pytest.mark.parametrize("n_bins", [1, 0, 6])
    def test_rejects_an_impossible_number_of_bins(self, n_bins):
        with pytest.raises(ValueError, match="n_bins"):
            calibration_table([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0], n_bins=n_bins)

    def test_rejects_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            calibration_table([1.0, np.nan, 3.0], [1.0, 2.0, 3.0], n_bins=2)

    def test_returns_a_frame_indexed_by_bin(self, noisy):
        y, pred = noisy
        table = calibration_table(y, pred, n_bins=3)
        assert isinstance(table, pd.DataFrame)
        assert table.index.name == "bin"
        assert table.index.tolist() == [0, 1, 2]


class TestCoefficientStability:
    """One row per feature: how much its coefficient moves, and whether its sign holds."""

    @pytest.fixture
    def paths(self):
        return pd.DataFrame({
            "steady": [1.0, 1.2, 0.8, 1.0],
            "flipping": [0.5, -0.5, 0.5, -0.5],
            "mostly_negative": [-1.0, -2.0, 0.5, -1.5],
        }, index=pd.Index([2001, 2002, 2003, 2004], name="year"))

    def test_one_row_per_feature(self, paths):
        table = coefficient_stability(paths)
        assert table.index.tolist() == ["steady", "flipping", "mostly_negative"]
        assert list(table.columns) == ["mean", "sd", "min", "max", "same_sign", "sign_changes",
                                       "mean_over_sd"]

    def test_hand_computed(self, paths):
        row = coefficient_stability(paths).loc["steady"]
        assert row["mean"] == pytest.approx(1.0)
        assert row["sd"] == pytest.approx(np.std([1.0, 1.2, 0.8, 1.0], ddof=1))
        assert (row["min"], row["max"]) == (0.8, 1.2)
        assert row["mean_over_sd"] == pytest.approx(1.0 / row["sd"])

    def test_same_sign_is_the_share_agreeing_with_the_mean(self, paths):
        table = coefficient_stability(paths)
        assert table.loc["steady", "same_sign"] == 1.0
        assert table.loc["mostly_negative", "same_sign"] == 0.75

    def test_counts_sign_changes_between_consecutive_rows(self, paths):
        table = coefficient_stability(paths)
        assert table.loc["steady", "sign_changes"] == 0
        assert table.loc["flipping", "sign_changes"] == 3
        assert table.loc["mostly_negative", "sign_changes"] == 2

    def test_a_zero_mean_agrees_with_no_one(self, paths):
        """'flipping' averages exactly zero: no sign to agree with."""
        assert coefficient_stability(paths).loc["flipping", "same_sign"] == 0.0

    def test_a_zero_coefficient_never_holds_a_sign(self):
        """Found in review: sign(0) == sign(0) made an all-zero column 'perfectly stable'."""
        paths = pd.DataFrame({"dropped": [0.0, 0.0, 0.0], "balanced": [1.0, -1.0, 0.0]})
        table = coefficient_stability(paths)
        assert table.loc["dropped", "same_sign"] == 0.0
        assert table.loc["balanced", "same_sign"] == 0.0

    @pytest.mark.parametrize("path, changes", [
        ([1.0, 0.0, 1.0], 2),    # leaving the sign and coming back counts twice
        ([1.0, 0.0, -1.0], 2),
        ([0.0, 0.0, 0.0], 0),
        ([1.0, 2.0, 3.0], 0),
    ])
    def test_moves_to_and_from_zero_count_as_sign_changes(self, path, changes):
        assert coefficient_stability(pd.DataFrame({"c": path}))["sign_changes"].iloc[0] == changes

    def test_rejects_periods_out_of_order(self, paths):
        """Sign changes are counted between neighbours, so the order must be time."""
        with pytest.raises(ValueError, match="order"):
            coefficient_stability(paths.iloc[[1, 0, 2, 3]])

    def test_rejects_a_single_row(self, paths):
        with pytest.raises(ValueError, match="at least two"):
            coefficient_stability(paths.iloc[:1])

    def test_rejects_missing_values(self, paths):
        with pytest.raises(ValueError, match="NaN"):
            coefficient_stability(paths.mask(paths > 1.1))


class TestSkillByGroup:
    """Skill against a baseline, computed separately for each group (e.g. each stock)."""

    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(11)
        n = 3_000
        groups = rng.choice(["AAA", "BBB", "CCC"], n)
        y = rng.normal(size=n)
        baseline = y + rng.normal(0, 1.0, n)
        pred = y + rng.normal(0, 0.6, n) * np.where(groups == "AAA", 1.5, 1.0)
        return y, pred, baseline, groups

    def test_each_group_matches_skill_score_on_its_own_rows(self, data):
        y, pred, baseline, groups = data
        table = skill_by_group(y, pred, baseline=baseline, groups=groups)

        for name in ("AAA", "BBB", "CCC"):
            rows = groups == name
            assert table.loc[name, "skill"] == pytest.approx(
                skill_score(y[rows], pred[rows], baseline=baseline[rows]), rel=1e-12)

    def test_counts_and_mean_squared_errors(self, data):
        y, pred, baseline, groups = data
        table = skill_by_group(y, pred, baseline=baseline, groups=groups)

        rows = groups == "BBB"
        assert table.loc["BBB", "n"] == rows.sum()
        assert table.loc["BBB", "mse"] == pytest.approx(np.mean((y[rows] - pred[rows]) ** 2))
        assert table.loc["BBB", "mse_baseline"] == pytest.approx(np.mean((y[rows] - baseline[rows]) ** 2))
        assert table["n"].sum() == len(y)

    def test_skill_follows_the_definition_from_the_mse_columns(self, data):
        table = skill_by_group(*data[:2], baseline=data[2], groups=data[3])

        np.testing.assert_allclose(table["skill"], 1 - table["mse"] / table["mse_baseline"])

    def test_row_order_does_not_matter(self, data):
        y, pred, baseline, groups = data
        order = np.random.default_rng(0).permutation(len(y))
        a = skill_by_group(y, pred, baseline=baseline, groups=groups)
        b = skill_by_group(y[order], pred[order], baseline=baseline[order], groups=groups[order])

        pd.testing.assert_frame_equal(a, b)

    def test_index_is_sorted_and_named_after_the_groups(self, data):
        y, pred, baseline, groups = data
        table = skill_by_group(y, pred, baseline=baseline,
                               groups=pd.Series(groups, name="ticker"))

        assert list(table.index) == ["AAA", "BBB", "CCC"]
        assert table.index.name == "ticker"
        assert list(table.columns) == ["n", "mse", "mse_baseline", "skill"]

    def test_unused_categories_are_left_out(self, data):
        y, pred, baseline, groups = data
        categorical = pd.Categorical(groups, categories=["AAA", "BBB", "CCC", "ZZZ"])
        table = skill_by_group(y, pred, baseline=baseline, groups=categorical)

        assert list(table.index) == ["AAA", "BBB", "CCC"]

    def test_a_hand_computed_case(self):
        """Group a: model errors 1, 1 vs baseline 2, 2 -> skill 1 - 1/4. Group b: 0 vs 1 -> 1."""
        y = np.zeros(3)
        table = skill_by_group(y, [1.0, -1.0, 0.0], baseline=[2.0, -2.0, 1.0], groups=["a", "a", "b"])

        assert table["n"].tolist() == [2, 1]
        assert table["mse"].tolist() == [1.0, 0.0]
        assert table["mse_baseline"].tolist() == [4.0, 1.0]
        assert table["skill"].tolist() == [0.75, 1.0]

    def test_integer_groups_keep_an_integer_index(self, data):
        y, pred, baseline, _ = data
        years = np.repeat([2019, 2020, 2021], len(y) // 3)
        table = skill_by_group(y, pred, baseline=baseline, groups=years)

        assert table.index.dtype.kind == "i"
        assert list(table.index) == [2019, 2020, 2021]

    @pytest.mark.parametrize("broken", ["nan", "short"])
    def test_a_broken_baseline_is_refused(self, data, broken):
        y, pred, baseline, groups = data
        baseline = baseline.copy()
        if broken == "nan":
            baseline[3] = np.nan
        else:
            baseline = baseline[:-1]
        with pytest.raises(ValueError, match="baseline"):
            skill_by_group(y, pred, baseline=baseline, groups=groups)

    def test_series_are_matched_by_position_not_by_index(self, data):
        """Like every metric here: aligned by position, the way arrays are."""
        y, pred, baseline, groups = data
        shuffled_index = np.random.default_rng(1).permutation(len(y))
        as_series = skill_by_group(pd.Series(y, index=shuffled_index), pred,
                                   baseline=baseline, groups=groups)

        pd.testing.assert_frame_equal(as_series, skill_by_group(y, pred, baseline=baseline, groups=groups))

    def test_groups_of_the_wrong_length_are_refused(self, data):
        y, pred, baseline, groups = data
        with pytest.raises(ValueError, match="groups"):
            skill_by_group(y, pred, baseline=baseline, groups=groups[:-1])

    def test_missing_group_labels_are_refused(self, data):
        y, pred, baseline, groups = data
        labels = groups.astype(object)
        labels[5] = None
        with pytest.raises(ValueError, match="missing"):
            skill_by_group(y, pred, baseline=baseline, groups=labels)

    def test_nan_predictions_are_refused(self, data):
        y, pred, baseline, groups = data
        pred = pred.copy()
        pred[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            skill_by_group(y, pred, baseline=baseline, groups=groups)

    def test_a_group_where_the_baseline_is_exact_is_named(self, data):
        y, pred, baseline, groups = data
        baseline = np.where(groups == "CCC", y, baseline)
        with pytest.raises(ValueError, match="CCC"):
            skill_by_group(y, pred, baseline=baseline, groups=groups)
