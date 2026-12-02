"""Tests for `src.models.scaler`.

Beyond the usual parity checks, two tests here encode a measured finding rather
than a rule of thumb.

`test_ols_predictions_are_unchanged_by_scaling` and its ridge counterpart pin
down *when* scaler leakage actually costs anything. Closed-form least squares is
equivariant to affine rescaling of its features, so fitting the scaler on the
full dataset changes its predictions by exactly nothing -- measured at 1e-16 on
the real data, which is floating-point noise. Ridge is a different story,
because the penalty is stated in the coefficients' own units.

Keeping both facts in tests stops the project from either ignoring the rule or
overselling it.
"""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler as SklearnScaler

from src.models.scaler import StandardScaler


@pytest.fixture
def matrix():
    """Columns on deliberately different scales, as the real features are."""
    rng = np.random.default_rng(42)
    return np.column_stack([
        rng.normal(-1.3, 0.5, 2_000),      # log volatility
        rng.normal(0.0, 0.02, 2_000),      # daily return
        rng.normal(0.0, 1.0, 2_000),       # volume z-score
        rng.normal(500.0, 120.0, 2_000),   # something large
    ])


def ols_predict(X_train, y_train, X_test):
    design = np.column_stack([np.ones(len(X_train)), X_train])
    query = np.column_stack([np.ones(len(X_test)), X_test])
    coefficients, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return query @ coefficients


def ridge_predict(X_train, y_train, X_test, penalty):
    design = np.column_stack([np.ones(len(X_train)), X_train])
    query = np.column_stack([np.ones(len(X_test)), X_test])
    regulariser = np.eye(design.shape[1]) * penalty
    regulariser[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + regulariser, design.T @ y_train)
    return query @ coefficients


class TestParityWithSklearn:
    def test_learned_statistics_match(self, matrix):
        ours = StandardScaler().fit(matrix)
        theirs = SklearnScaler().fit(matrix)
        assert ours.mean_ == pytest.approx(theirs.mean_, rel=1e-12)
        assert ours.scale_ == pytest.approx(theirs.scale_, rel=1e-12)

    def test_transformed_values_match(self, matrix):
        ours = StandardScaler().fit_transform(matrix)
        theirs = SklearnScaler().fit_transform(matrix)
        assert ours == pytest.approx(theirs, rel=1e-12, abs=1e-12)

    def test_inverse_transform_matches(self, matrix):
        ours = StandardScaler().fit(matrix)
        theirs = SklearnScaler().fit(matrix)
        scaled = ours.transform(matrix)
        assert ours.inverse_transform(scaled) == pytest.approx(
            theirs.inverse_transform(scaled), rel=1e-12
        )

    def test_constant_column_is_handled_the_same_way(self):
        data = np.column_stack([np.full(100, 7.0), np.arange(100.0)])
        ours = StandardScaler().fit(data)
        theirs = SklearnScaler().fit(data)
        assert ours.scale_[0] == 1.0 == theirs.scale_[0]
        assert ours.transform(data) == pytest.approx(theirs.transform(data))


class TestDefinition:
    def test_output_has_zero_mean_and_unit_variance(self, matrix):
        scaled = StandardScaler().fit_transform(matrix)
        assert scaled.mean(axis=0) == pytest.approx(np.zeros(matrix.shape[1]), abs=1e-12)
        assert scaled.std(axis=0, ddof=0) == pytest.approx(np.ones(matrix.shape[1]))

    def test_uses_population_standard_deviation(self, matrix):
        """ddof=0, matching sklearn -- not pandas' ddof=1.

        The two differ by sqrt(n/(n-1)). On 2,000 rows that is 1.00025: far too
        small to notice by eye, and far too large to pass a 1e-12 comparison.
        """
        scaler = StandardScaler().fit(matrix)
        assert scaler.scale_ == pytest.approx(matrix.std(axis=0, ddof=0), rel=1e-12)
        assert scaler.scale_ != pytest.approx(matrix.std(axis=0, ddof=1), rel=1e-12)

    def test_round_trips_through_inverse_transform(self, matrix):
        scaler = StandardScaler().fit(matrix)
        assert scaler.inverse_transform(scaler.transform(matrix)) == pytest.approx(
            matrix, rel=1e-10
        )

    def test_accepts_a_single_column(self):
        scaled = StandardScaler().fit_transform(np.arange(10.0))
        assert scaled.shape == (10, 1)
        assert scaled.mean() == pytest.approx(0.0, abs=1e-12)


class TestTheFittingRule:
    def test_transform_reuses_the_fitted_statistics(self, matrix):
        """The behaviour the whole class exists for.

        Statistics come from `fit` and are never recomputed, so a test set with
        a wildly different distribution is measured against the training
        yardstick -- not its own.
        """
        scaler = StandardScaler().fit(matrix)
        shifted = matrix + 100.0
        scaled = scaler.transform(shifted)
        assert scaled.mean(axis=0) == pytest.approx(100.0 / scaler.scale_, rel=1e-9)

    def test_fitting_on_train_differs_from_fitting_on_everything(self):
        """The leak is real: the statistics genuinely change.

        Whether that changes any prediction is a separate question, answered
        below.
        """
        rng = np.random.default_rng(0)
        train = rng.normal(0, 1, (1_000, 3))
        test = rng.normal(2, 3, (1_000, 3))
        everything = np.vstack([train, test])
        assert not np.allclose(
            StandardScaler().fit(train).mean_, StandardScaler().fit(everything).mean_
        )

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            StandardScaler().transform(np.ones((3, 2)))

    def test_inverse_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            StandardScaler().inverse_transform(np.ones((3, 2)))

    def test_rejects_a_different_number_of_features(self, matrix):
        scaler = StandardScaler().fit(matrix)
        with pytest.raises(ValueError, match="expected 4 features"):
            scaler.transform(np.ones((10, 2)))


class TestWhenScalingMatters:
    """Measured facts, not rules of thumb."""

    @pytest.fixture
    def split(self):
        rng = np.random.default_rng(7)
        n, p = 4_000, 4
        X = np.column_stack([
            rng.normal(-1.3, 0.5, n),
            rng.normal(0.0, 0.02, n),
            rng.normal(0.0, 1.0, n),
            rng.normal(500.0, 120.0, n),
        ])
        y = X @ np.array([0.6, 2.0, 0.05, 0.001]) + rng.normal(0, 0.3, n)
        return X[:3_000], y[:3_000], X[3_000:], y[3_000:]

    def test_ols_predictions_are_unchanged_by_scaling(self, split):
        """Closed-form least squares is equivariant to affine rescaling.

        The coefficients absorb the change exactly, so predictions are identical
        whether the features were standardised or not. On the real dataset the
        walk-forward R^2 agrees to 1e-16 across all three variants.

        Which means: for this project's main estimator, scaler leakage costs
        nothing at all. The rule is still followed -- it is free, and the
        discipline carries to models where it is not free -- but claiming it
        rescues the headline number would be false.
        """
        X_train, y_train, X_test, _ = split
        scaler = StandardScaler().fit(X_train)

        raw = ols_predict(X_train, y_train, X_test)
        scaled = ols_predict(scaler.transform(X_train), y_train, scaler.transform(X_test))
        assert raw == pytest.approx(scaled, rel=1e-8)

    def test_ols_is_also_unchanged_by_leaking_the_scaler(self, split):
        """The same equivariance, applied to the leak itself."""
        X_train, y_train, X_test, _ = split
        honest = StandardScaler().fit(X_train)
        leaky = StandardScaler().fit(np.vstack([X_train, X_test]))

        a = ols_predict(honest.transform(X_train), y_train, honest.transform(X_test))
        b = ols_predict(leaky.transform(X_train), y_train, leaky.transform(X_test))
        assert a == pytest.approx(b, rel=1e-8)

    def test_ridge_is_not_scale_invariant(self, split):
        """Why the scaler is not optional once a penalty appears.

        `lambda * sum(beta^2)` treats coefficients as comparable. They are not:
        a feature measured in units a thousand times smaller carries a
        coefficient a thousand times larger and absorbs the entire penalty.
        """
        X_train, y_train, X_test, _ = split
        scaler = StandardScaler().fit(X_train)

        raw = ridge_predict(X_train, y_train, X_test, penalty=1_000.0)
        scaled = ridge_predict(
            scaler.transform(X_train), y_train, scaler.transform(X_test), penalty=1_000.0
        )
        assert not np.allclose(raw, scaled, rtol=1e-6)

    def test_ridge_leakage_peaks_at_a_moderate_penalty(self, split):
        """The damage is an inverted U in lambda, not a rising line.

        Both ends cancel it, for different reasons. With a weak penalty ridge
        converges on ordinary least squares, which is scale-equivariant, so the
        leak has nothing to act on. With an overwhelming penalty every
        coefficient is crushed toward zero and both models just predict the
        intercept, so they agree again. Only in between -- where the penalty is
        strong enough to bind but not to dominate -- does it matter which
        yardstick the features were measured against.

        Measured on the real dataset, one fold, maximum prediction gap:

            lambda    1e-2     1e3      1e5      1e8      1e12
            gap       1.1e-08  1.1e-03  2.5e-02  5.7e-03  6.5e-07
                                        ^ peak

        The practical reading: a leaked scaler is harmless for this project's
        headline model and worth a few thousandths of R^2 for a heavily
        regularised one. The rule is still followed -- it costs nothing -- but
        it does not rescue the result, and saying otherwise would be false.
        """
        X_train, y_train, X_test, _ = split
        honest = StandardScaler().fit(X_train)
        leaky = StandardScaler().fit(np.vstack([X_train, X_test]))

        def gap(penalty: float) -> float:
            a = ridge_predict(
                honest.transform(X_train), y_train, honest.transform(X_test), penalty
            )
            b = ridge_predict(
                leaky.transform(X_train), y_train, leaky.transform(X_test), penalty
            )
            return float(np.max(np.abs(a - b)))

        penalties = [1e-2, 1e0, 1e2, 1e4, 1e6, 1e8, 1e10]
        gaps = [gap(p) for p in penalties]
        peak = int(np.argmax(gaps))
        assert 0 < peak < len(penalties) - 1, "the damage should peak in the interior"
        assert gaps[peak] > gaps[0] * 100
        assert gaps[peak] > gaps[-1] * 100


class TestValidation:
    def test_rejects_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            StandardScaler().fit(np.array([[1.0, np.nan]]))

    def test_rejects_infinity(self):
        with pytest.raises(ValueError, match="infinity"):
            StandardScaler().fit(np.array([[1.0, np.inf]]))

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="empty"):
            StandardScaler().fit(np.empty((0, 3)))

    def test_rejects_three_dimensional_input(self):
        with pytest.raises(ValueError, match="2-dimensional"):
            StandardScaler().fit(np.ones((2, 3, 4)))
