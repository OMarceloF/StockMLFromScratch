"""Tests for `src.models.linear_regression` (normal equation).

Parity with scikit-learn comes first, then properties that must hold for any
least-squares solution whoever computes it, then the collinearity guard.

The guard tests matter most. Exact collinearity does not make `np.linalg.solve`
fail, because it silently returns one of infinitely many solutions. Phase 2
found this with ``vol_ratio``. These tests make sure that failure mode now
raises an error that names the culprits.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import Ridge as SklearnRidge

from src.models.linear_regression import (
    MAX_CONDITION,
    CollinearityError,
    ConvergenceWarning,
    DivergenceError,
    GradientDescentRegression,
    LinearRegression,
    RidgeRegression,
    hessian_top_eigenvalue,
)


def make_problem(n=2_000, scales=(0.5, 0.02, 1.0, 120.0), seed=42, noise=0.3):
    """Features on very different scales and offsets, as the real ones are."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.normal(-1.3 if i == 0 else 0.0, s, n) for i, s in enumerate(scales)
    ])
    beta = rng.normal(0.0, 1.0, X.shape[1]) / np.asarray(scales)
    y = 0.7 + X @ beta + rng.normal(0.0, noise, n)
    return X, y, beta


@pytest.fixture
def problem():
    return make_problem()


class TestParityWithSklearn:
    @pytest.mark.parametrize("n, scales, seed", [
        (50, (1.0, 1.0), 0),
        (500, (0.5, 0.02, 1.0, 120.0), 1),
        (2_000, (1e-3, 1.0, 1e3), 2),
        (20_000, tuple([1.0] * 13), 3),
    ])
    def test_coefficients_and_intercept_match(self, n, scales, seed):
        X, y, _ = make_problem(n=n, scales=scales, seed=seed)
        ours = LinearRegression().fit(X, y)
        theirs = SklearnLinearRegression().fit(X, y)
        assert ours.coef_ == pytest.approx(theirs.coef_, rel=1e-10)
        assert ours.intercept_ == pytest.approx(theirs.intercept_, rel=1e-10)

    def test_predictions_match(self, problem):
        X, y, _ = problem
        ours = LinearRegression().fit(X, y).predict(X)
        theirs = SklearnLinearRegression().fit(X, y).predict(X)
        # abs too: a few predictions sit near 0.0004, where relative error is
        # meaningless (measured gap there: 1e-12 absolute, 3e-9 relative).
        assert ours == pytest.approx(theirs, rel=1e-10, abs=1e-10)

    def test_without_intercept_matches(self, problem):
        X, y, _ = problem
        ours = LinearRegression(fit_intercept=False).fit(X, y)
        theirs = SklearnLinearRegression(fit_intercept=False).fit(X, y)
        assert ours.coef_ == pytest.approx(theirs.coef_, rel=1e-10)
        assert ours.intercept_ == 0.0


class TestLeastSquaresProperties:
    def test_recovers_exact_coefficients_without_noise(self):
        X, y, beta = make_problem(noise=0.0)
        model = LinearRegression().fit(X, y)
        assert model.coef_ == pytest.approx(beta, rel=1e-9)
        assert model.intercept_ == pytest.approx(0.7, rel=1e-9)

    def test_single_feature_is_covariance_over_variance(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=300)
        y = 2.0 - 3.0 * x + rng.normal(size=300)
        model = LinearRegression().fit(x, y)
        slope = np.cov(x, y, ddof=0)[0, 1] / np.var(x)
        assert model.coef_[0] == pytest.approx(slope, rel=1e-12)
        assert model.intercept_ == pytest.approx(y.mean() - slope * x.mean(), rel=1e-12)

    def test_residuals_are_orthogonal_to_every_feature(self, problem):
        """The normal equation, read literally: X^T (y - X beta) = 0."""
        X, y, _ = problem
        residuals = y - LinearRegression().fit(X, y).predict(X)
        assert residuals.mean() == pytest.approx(0.0, abs=1e-12)
        centred = X - X.mean(axis=0)
        assert centred.T @ residuals == pytest.approx(np.zeros(X.shape[1]), abs=1e-8)

    def test_centring_equals_the_ones_column_formula(self, problem):
        """Centring is an implementation choice, not a different model."""
        X, y, _ = problem
        design = np.column_stack([np.ones(len(X)), X])
        textbook = np.linalg.solve(design.T @ design, design.T @ y)
        model = LinearRegression().fit(X, y)
        assert model.intercept_ == pytest.approx(textbook[0], rel=1e-9)
        assert model.coef_ == pytest.approx(textbook[1:], rel=1e-9)

    def test_matches_lstsq(self, problem):
        X, y, _ = problem
        design = np.column_stack([np.ones(len(X)), X])
        reference, *_ = np.linalg.lstsq(design, y, rcond=None)
        model = LinearRegression().fit(X, y)
        assert model.coef_ == pytest.approx(reference[1:], rel=1e-10)

    def test_predictions_are_invariant_to_affine_rescaling(self, problem):
        """Why the scaler leak costs OLS exactly nothing (see test_scaler.py)."""
        X, y, _ = problem
        rescaled = X * np.array([1e3, -2.0, 1e-4, 7.0]) + np.array([5.0, -1.0, 0.0, 1e4])
        original = LinearRegression().fit(X, y).predict(X)
        transformed = LinearRegression().fit(rescaled, y).predict(rescaled)
        assert transformed == pytest.approx(original, rel=1e-9)

    def test_solution_satisfies_normal_equation_when_ill_conditioned(self):
        """`solve` is backward stable: its answer solves the system it was given.

        At correlation-condition ~1e8, the returned coefficients satisfy
        ``X^T X beta = X^T y`` to machine precision. They are *not* that close
        to the true coefficients -- no solver can be, since the data only pins
        them down to about cond * epsilon -- but they are an exact answer to the
        question asked. `inv` would not even manage that.
        """
        rng = np.random.default_rng(0)
        x1 = rng.normal(size=5_000)
        X = np.column_stack([x1, x1 + 1e-4 * rng.normal(size=5_000), rng.normal(size=5_000)])
        y = X @ np.array([1.0, -0.5, 2.0])
        model = LinearRegression().fit(X, y)
        assert 1e6 < model.condition_number_ < MAX_CONDITION

        centred = X - X.mean(axis=0)
        gram, moment = centred.T @ centred, centred.T @ (y - y.mean())
        residual = np.linalg.norm(gram @ model.coef_ - moment)
        relative = residual / (np.linalg.norm(gram, 2) * np.linalg.norm(model.coef_))
        assert relative < 1e-15


class TestCollinearityGuard:
    def test_exact_linear_combination_raises_and_names_the_culprits(self):
        """The vol_ratio case from item 2.3, rebuilt synthetically."""
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({
            "log_vol_5": rng.normal(-1.5, 0.5, 1_000),
            "log_vol_21": rng.normal(-1.3, 0.4, 1_000),
            "ret_21": rng.normal(0.0, 0.08, 1_000),
        })
        frame["vol_ratio"] = frame["log_vol_5"] - frame["log_vol_21"]
        y = rng.normal(size=1_000)

        with pytest.raises(CollinearityError) as caught:
            LinearRegression().fit(frame, y)
        message = str(caught.value)
        for culprit in ("log_vol_5", "log_vol_21", "vol_ratio"):
            assert culprit in message
        assert "ret_21" not in message

    def test_plain_solve_would_have_returned_silently(self):
        """The reason the guard exists: numpy does not object."""
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=1_000), rng.normal(size=1_000)
        X = np.column_stack([a, b, a - b])
        X -= X.mean(axis=0)
        y = rng.normal(size=1_000)
        try:
            coefficients = np.linalg.solve(X.T @ X, X.T @ y)
        except np.linalg.LinAlgError:
            pytest.skip("this BLAS happened to detect the singularity")
        assert np.isfinite(coefficients).all()
        with pytest.raises(CollinearityError):
            LinearRegression().fit(X, y)

    def test_constant_feature_raises(self):
        X = np.column_stack([np.arange(100.0), np.full(100, 3.0)])
        with pytest.raises(CollinearityError, match="x1"):
            LinearRegression().fit(X, np.arange(100.0))

    def test_is_a_linalg_error(self):
        assert issubclass(CollinearityError, np.linalg.LinAlgError)

    def test_highly_correlated_but_legitimate_features_pass(self):
        """Experiment 0's lagged prices correlate at 0.9998 and must still fit."""
        rng = np.random.default_rng(2)
        price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 3_000)))
        X = np.column_stack([price[2:-1], price[1:-2], price[:-3]])
        model = LinearRegression().fit(X, price[3:])
        assert np.corrcoef(X.T).min() > 0.99
        assert model.condition_number_ < MAX_CONDITION

    def test_bad_units_are_not_mistaken_for_collinearity(self):
        """The check is on correlations, so 1e-6 vs 1e6 scales are harmless."""
        rng = np.random.default_rng(3)
        X = rng.normal(size=(1_000, 3)) * np.array([1e-6, 1.0, 1e6])
        model = LinearRegression().fit(X, rng.normal(size=1_000))
        assert model.condition_number_ < 2.0

    def test_condition_number_is_scale_invariant(self, problem):
        X, y, _ = problem
        a = LinearRegression().fit(X, y).condition_number_
        b = LinearRegression().fit(X * np.array([1e5, 1e-5, 3.0, 1.0]), y).condition_number_
        assert a == pytest.approx(b, rel=1e-8)

    def test_threshold_is_configurable(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=500)
        X = np.column_stack([x, x + 0.01 * rng.normal(size=500)])
        y = rng.normal(size=500)
        assert LinearRegression().fit(X, y).condition_number_ > 100
        with pytest.raises(CollinearityError):
            LinearRegression(max_condition=100).fit(X, y)


class TestInputHandling:
    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            LinearRegression().predict(np.ones((3, 2)))

    def test_rejects_nan(self, problem):
        X, y, _ = problem
        X = X.copy()
        X[5, 1] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            LinearRegression().fit(X, y)

    def test_rejects_length_mismatch(self, problem):
        X, y, _ = problem
        with pytest.raises(ValueError, match="rows"):
            LinearRegression().fit(X, y[:-1])

    def test_rejects_too_few_rows(self):
        with pytest.raises(ValueError, match="cannot determine"):
            LinearRegression().fit(np.ones((2, 2)), np.ones(2))

    def test_rejects_wrong_feature_count_at_predict(self, problem):
        X, y, _ = problem
        model = LinearRegression().fit(X, y)
        with pytest.raises(ValueError, match="expected 4 features"):
            model.predict(X[:, :3])

    def test_reordered_dataframe_columns_fail_loudly(self, problem):
        """A silent column swap would multiply features by the wrong betas."""
        X, y, _ = problem
        frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        model = LinearRegression().fit(frame, y)
        assert model.feature_names_ == ["a", "b", "c", "d"]
        with pytest.raises(ValueError, match="do not match"):
            model.predict(frame[["b", "a", "c", "d"]])

    def test_accepts_series_and_column_vector_targets(self, problem):
        X, y, _ = problem
        reference = LinearRegression().fit(X, y).coef_
        assert LinearRegression().fit(X, pd.Series(y)).coef_ == pytest.approx(reference)
        assert LinearRegression().fit(X, y.reshape(-1, 1)).coef_ == pytest.approx(reference)

    def test_rejects_non_positive_threshold(self):
        with pytest.raises(ValueError, match="max_condition"):
            LinearRegression(max_condition=1.0)

    def test_fit_does_not_modify_inputs(self, problem):
        X, y, _ = problem
        X_before, y_before = X.copy(), y.copy()
        LinearRegression().fit(X, y)
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)


# ---------------------------------------------------------------------------
# Gradient descent
# ---------------------------------------------------------------------------


def standardised(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def make_spectrum_problem(eigenvalues, n=400, seed=11):
    """Features whose Hessian has exactly the given eigenvalues.

    Centred, mutually orthogonal columns with ``||x_j||^2 = n * lambda_j``
    make ``A^T A / n`` diagonal: 1 for the intercept, then `eigenvalues`.
    That lets a test compare gradient descent against closed-form theory.
    """
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, len(eigenvalues)))
    raw -= raw.mean(axis=0)
    basis, _ = np.linalg.qr(raw)
    X = basis * np.sqrt(n * np.asarray(eigenvalues))
    y = 0.3 + X @ rng.normal(size=len(eigenvalues)) + rng.normal(0.0, 0.5, n)
    return X, y


def hessian(X, fit_intercept=True):
    A = np.column_stack([np.ones(len(X)), X]) if fit_intercept else X
    return A.T @ A / len(X)


class TestGradientDescentAgreement:
    def test_matches_normal_equation_on_standardised_features(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        exact = LinearRegression().fit(Xs, y)
        model = GradientDescentRegression().fit(Xs, y)
        assert model.converged_
        assert model.coef_ == pytest.approx(exact.coef_, abs=1e-5)
        assert model.intercept_ == pytest.approx(exact.intercept_, abs=1e-5)

    def test_tighter_tolerance_gets_closer(self, problem):
        """GD approaches the exact answer, but how close depends on `tol`."""
        X, y, _ = problem
        Xs = standardised(X)
        exact = LinearRegression().fit(Xs, y).coef_
        gaps = [
            np.abs(GradientDescentRegression(tol=tol).fit(Xs, y).coef_ - exact).max()
            for tol in (1e-3, 1e-6, 1e-10)
        ]
        assert gaps[0] > gaps[1] > gaps[2]
        assert gaps[2] < 1e-8

    def test_predictions_match_sklearn(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        ours = GradientDescentRegression(tol=1e-10).fit(Xs, y).predict(Xs)
        theirs = SklearnLinearRegression().fit(Xs, y).predict(Xs)
        assert ours == pytest.approx(theirs, rel=1e-8, abs=1e-8)

    def test_without_intercept_matches_normal_equation(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        exact = LinearRegression(fit_intercept=False).fit(Xs, y)
        model = GradientDescentRegression(fit_intercept=False, tol=1e-10).fit(Xs, y)
        assert model.coef_ == pytest.approx(exact.coef_, abs=1e-8)
        assert model.intercept_ == 0.0


class TestGradientDescentTheory:
    """The learning-rate behaviour of least squares is fully predictable."""

    @pytest.mark.parametrize("fit_intercept", [True, False])
    def test_power_iteration_finds_the_top_eigenvalue(self, problem, fit_intercept):
        X, _, _ = problem
        exact = np.linalg.eigvalsh(hessian(X, fit_intercept))[-1]
        estimate = hessian_top_eigenvalue(X, fit_intercept=fit_intercept)
        assert estimate == pytest.approx(exact, rel=1e-5)

    def test_auto_learning_rate_is_one_over_l(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        model = GradientDescentRegression().fit(Xs, y)
        top = np.linalg.eigvalsh(hessian(Xs))[-1]
        assert model.learning_rate_ == pytest.approx(1.0 / top, rel=1e-5)

    def test_cost_never_rises_below_the_limit(self, problem):
        X, y, _ = problem
        history = GradientDescentRegression().fit(standardised(X), y).cost_history_
        assert np.all(np.diff(history) <= 1e-15 * history[:-1])

    def test_divergence_threshold_is_exactly_two_over_l(self):
        """Just under 2/L converges; just over it diverges. Nothing in between."""
        X, y = make_spectrum_problem([0.5, 1.0, 2.0])
        limit = 2.0 / 2.0  # L = 2.0, the largest eigenvalue
        below = GradientDescentRegression(learning_rate=0.98 * limit).fit(X, y)
        assert below.converged_
        with pytest.raises(DivergenceError, match=r"2/L = 1(\.0+)?\b"):
            GradientDescentRegression(learning_rate=1.02 * limit).fit(X, y)

    def test_convergence_rate_matches_theory(self):
        """With step 1/L the cost gap shrinks by (1 - mu/L)^2 per iteration.

        mu is the smallest eigenvalue. Here mu/L = 0.02, so over 100 late
        iterations the gap must fall by 0.98^200 = 0.0176. If it does not, the
        implementation is not plain gradient descent on this cost.
        """
        X, y = make_spectrum_problem([0.04, 0.6, 1.0, 2.0])
        exact = LinearRegression().fit(X, y)
        J_star = np.mean((y - exact.predict(X)) ** 2) / 2

        with pytest.warns(ConvergenceWarning):
            model = GradientDescentRegression(tol=1e-15, max_iter=200).fit(X, y)
        gap = model.cost_history_ - J_star
        assert gap[200] / gap[100] == pytest.approx(0.98 ** 200, rel=1e-3)

    def test_raw_features_need_far_more_iterations(self, problem):
        """The measured reason `scaler.py` exists, at test scale."""
        X, y, _ = problem
        fast = GradientDescentRegression().fit(standardised(X), y)
        assert fast.converged_
        with pytest.warns(ConvergenceWarning):
            slow = GradientDescentRegression(max_iter=20 * fast.n_iter_).fit(X, y)
        assert not slow.converged_


class TestGradientDescentBehaviour:
    def test_starts_from_zero(self, problem):
        X, y, _ = problem
        model = GradientDescentRegression().fit(standardised(X), y)
        assert model.cost_history_[0] == pytest.approx(np.mean(y ** 2) / 2)

    def test_history_has_one_entry_per_update_plus_the_start(self, problem):
        X, y, _ = problem
        model = GradientDescentRegression().fit(standardised(X), y)
        assert len(model.cost_history_) == model.n_iter_ + 1

    def test_hitting_max_iter_warns_and_reports_it(self, problem):
        X, y, _ = problem
        with pytest.warns(ConvergenceWarning, match="max_iter=5"):
            model = GradientDescentRegression(max_iter=5).fit(standardised(X), y)
        assert not model.converged_
        assert model.n_iter_ == 5
        assert len(model.cost_history_) == 6

    def test_already_optimal_start_needs_no_updates(self):
        X = standardised(np.random.default_rng(5).normal(size=(100, 3)))
        model = GradientDescentRegression().fit(X, np.zeros(100))
        assert model.converged_ and model.n_iter_ == 0
        assert model.coef_ == pytest.approx(np.zeros(3))

    def test_divergence_message_names_the_limit(self, problem):
        X, y, _ = problem
        with pytest.raises(DivergenceError, match="stable limit 2/L"):
            GradientDescentRegression(learning_rate=10.0).fit(standardised(X), y)

    @pytest.mark.parametrize("kwargs", [
        {"learning_rate": 0.0},
        {"learning_rate": -0.1},
        {"learning_rate": "fast"},
        {"tol": 0.0},
        {"max_iter": 0},
    ])
    def test_rejects_invalid_settings(self, kwargs):
        with pytest.raises(ValueError):
            GradientDescentRegression(**kwargs)

    def test_shares_the_column_order_check(self, problem):
        X, y, _ = problem
        frame = pd.DataFrame(standardised(X), columns=["a", "b", "c", "d"])
        model = GradientDescentRegression().fit(frame, y)
        with pytest.raises(ValueError, match="do not match"):
            model.predict(frame[["d", "c", "b", "a"]])


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------


class TestRidgeParityWithSklearn:
    @pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0, 1e5])
    def test_coefficients_and_intercept_match(self, problem, alpha):
        X, y, _ = problem
        Xs = standardised(X)
        ours = RidgeRegression(alpha).fit(Xs, y)
        theirs = SklearnRidge(alpha=alpha).fit(Xs, y)
        assert ours.coef_ == pytest.approx(theirs.coef_, rel=1e-9)
        assert ours.intercept_ == pytest.approx(theirs.intercept_, rel=1e-9)

    def test_matches_on_unstandardised_features_too(self, problem):
        """Same objective, same answer -- even where using it is a bad idea."""
        X, y, _ = problem
        ours = RidgeRegression(10.0).fit(X, y)
        theirs = SklearnRidge(alpha=10.0).fit(X, y)
        assert ours.coef_ == pytest.approx(theirs.coef_, rel=1e-9)

    def test_without_intercept_matches(self, problem):
        X, y, _ = problem
        ours = RidgeRegression(5.0, fit_intercept=False).fit(X, y)
        theirs = SklearnRidge(alpha=5.0, fit_intercept=False).fit(X, y)
        assert ours.coef_ == pytest.approx(theirs.coef_, rel=1e-9)
        assert ours.intercept_ == 0.0


class TestRidgeGeometry:
    def test_alpha_zero_is_ordinary_least_squares(self, problem):
        X, y, _ = problem
        ridge = RidgeRegression(0.0).fit(X, y)
        ols = LinearRegression().fit(X, y)
        np.testing.assert_array_equal(ridge.coef_, ols.coef_)
        assert ridge.intercept_ == ols.intercept_

    def test_each_direction_shrinks_by_d_over_d_plus_alpha(self):
        """The geometric claim, checked literally.

        With orthogonal centred columns, the eigen-directions of X^T X are the
        features themselves, with eigenvalues d_j = n * lambda_j. Ridge must
        multiply each OLS coefficient by exactly d_j / (d_j + alpha): weakly
        determined directions shrink a lot, firmly determined ones barely.
        """
        eigenvalues = np.array([0.01, 0.1, 1.0, 10.0])
        X, y = make_spectrum_problem(eigenvalues, n=400)
        alpha = 40.0
        d = len(X) * eigenvalues

        ols = LinearRegression().fit(X, y).coef_
        ridge = RidgeRegression(alpha).fit(X, y).coef_
        assert ridge / ols == pytest.approx(d / (d + alpha), rel=1e-10)
        assert (ridge / ols)[0] < 0.1 < 0.99 < (ridge / ols)[-1]

    def test_intercept_is_not_penalised(self, problem):
        """An overwhelming penalty predicts the mean of y, not zero."""
        X, y, _ = problem
        model = RidgeRegression(1e15).fit(standardised(X), y)
        assert np.abs(model.coef_).max() < 1e-9
        assert model.intercept_ == pytest.approx(y.mean(), rel=1e-9)

    def test_shifting_the_target_only_moves_the_intercept(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        base = RidgeRegression(50.0).fit(Xs, y)
        shifted = RidgeRegression(50.0).fit(Xs, y + 1_000.0)
        assert shifted.coef_ == pytest.approx(base.coef_, rel=1e-9)
        assert shifted.intercept_ == pytest.approx(base.intercept_ + 1_000.0, rel=1e-12)

    def test_coefficient_norm_falls_as_alpha_grows(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        norms = [np.linalg.norm(RidgeRegression(a).fit(Xs, y).coef_)
                 for a in (0.0, 1.0, 100.0, 1e4, 1e6)]
        assert all(a > b for a, b in zip(norms, norms[1:]))

    def test_unlike_ols_ridge_depends_on_feature_scale(self, problem):
        """Why ridge needs the scaler and OLS does not."""
        X, y, _ = problem
        rescaled = X * np.array([1e3, 1.0, 1.0, 1.0])
        ols_gap = np.abs(LinearRegression().fit(X, y).predict(X)
                         - LinearRegression().fit(rescaled, y).predict(rescaled)).max()
        ridge_gap = np.abs(RidgeRegression(500.0).fit(X, y).predict(X)
                           - RidgeRegression(500.0).fit(rescaled, y).predict(rescaled)).max()
        assert ols_gap < 1e-9
        assert ridge_gap > 1e-3


class TestRidgeEffectiveDegreesOfFreedom:
    def test_equals_feature_count_without_penalty(self, problem):
        X, y, _ = problem
        assert RidgeRegression(0.0).fit(X, y).effective_dof_ == 4

    def test_matches_closed_form(self):
        eigenvalues = np.array([0.01, 0.1, 1.0, 10.0])
        X, y = make_spectrum_problem(eigenvalues, n=400)
        d = len(X) * eigenvalues
        model = RidgeRegression(40.0).fit(X, y)
        assert model.effective_dof_ == pytest.approx(np.sum(d / (d + 40.0)), rel=1e-10)

    def test_falls_from_p_toward_zero(self, problem):
        X, y, _ = problem
        Xs = standardised(X)
        dofs = [RidgeRegression(a).fit(Xs, y).effective_dof_ for a in (1e-3, 1e2, 1e4, 1e8)]
        assert dofs[0] == pytest.approx(4.0, rel=1e-5)
        assert all(a > b for a, b in zip(dofs, dofs[1:]))
        assert dofs[-1] < 0.01


class TestRidgeAndCollinearity:
    def test_penalty_makes_an_exactly_collinear_set_solvable(self):
        """The vol_ratio case: OLS refuses, ridge returns the unique answer."""
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=1_000), rng.normal(size=1_000)
        X = np.column_stack([a, b, a - b])
        y = a + 0.5 * b + rng.normal(0.0, 0.1, 1_000)
        with pytest.raises(CollinearityError):
            LinearRegression().fit(X, y)
        model = RidgeRegression(1.0).fit(X, y)
        assert np.isfinite(model.coef_).all()

    def test_duplicated_feature_gets_its_weight_split_evenly(self):
        """With two identical columns, ridge picks the symmetric solution.

        OLS has infinitely many answers (any split of the weight). Among them
        the penalty prefers the one with the smallest norm: half each.
        """
        rng = np.random.default_rng(2)
        x, z = rng.normal(size=2_000), rng.normal(size=2_000)
        y = 3.0 * x - z + rng.normal(0.0, 0.1, 2_000)
        model = RidgeRegression(1e-3).fit(np.column_stack([x, x, z]), y)
        single = LinearRegression().fit(np.column_stack([x, z]), y)
        assert model.coef_[0] == pytest.approx(model.coef_[1], rel=1e-9)
        assert model.coef_[0] + model.coef_[1] == pytest.approx(single.coef_[0], rel=1e-5)

    def test_a_negligible_penalty_does_not_rescue_collinearity(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=1_000), rng.normal(size=1_000)
        X = np.column_stack([a, b, a - b])
        with pytest.raises(CollinearityError):
            RidgeRegression(1e-12).fit(X, rng.normal(size=1_000))

    @pytest.mark.parametrize("alpha", [-1.0, np.nan, np.inf])
    def test_rejects_invalid_alpha(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            RidgeRegression(alpha)
