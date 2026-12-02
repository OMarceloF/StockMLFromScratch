"""Audit-driven tests for `src.models` (item 4.5).

`test_linear_regression.py` and `test_scaler.py` were written alongside each
estimator, mostly against one fixture each. This file fills the gaps an audit of
those tests found:

1. **One fixture per estimator.** Nothing guaranteed behaviour at other sizes,
   widths, scales, offsets or correlation levels. -> `TestParitySweep` runs
   every estimator against scikit-learn over 15 configurations.
2. **No explanation of the GD tolerance.** The closed forms match sklearn to
   ~1e-12; gradient descent does not, and the tests only said "looser". ->
   `TestGradientDescentErrorBound` derives the bound from the stopping rule:
   for a quadratic with smallest Hessian eigenvalue mu, ``||theta - theta*||
   <= ||gradient|| / mu``, and the rule caps every gradient component at
   `tol`. No tolerance in that test is tuned by hand.
3. **No mathematical invariants.** Agreeing with sklearn cannot catch both
   being wrong the same way. -> `TestInvariants`.
4. **Two real defects, found by probing rather than reading:**
   - a model fitted on an array refused a DataFrame at predict time, with a
     message comparing real columns to placeholder names it had invented;
   - `StandardScaler` accepted a DataFrame with reordered columns and centred
     each one with another column's mean, silently.
   Both fixed; `TestColumnHandling` pins them.
5. **Nothing stopped a new public estimator from shipping untested.** ->
   `TestCoverageGuard`.

And one finding about the reference itself: on badly scaled features,
sklearn's default `LinearRegression` silently truncates rank and returns a
worse fit than ours. -> `TestSklearnDefaultTruncation`.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler as SklearnScaler

import src.models.linear_regression as linear_module
import src.models.scaler as scaler_module
from src.models.linear_regression import (
    GradientDescentRegression,
    LinearRegression,
    RidgeRegression,
    hessian_top_eigenvalue,
)
from src.models.scaler import StandardScaler

# (n, p, scale_spread, offset, noise, correlation, fit_intercept)
CONFIGS = [
    (30, 1, 1.0, 0.0, 0.1, 0.0, True),
    (40, 2, 1e2, 0.0, 1.0, 0.5, True),
    (60, 5, 1.0, 10.0, 0.0, 0.0, True),
    (100, 3, 1e4, 0.0, 0.5, 0.9, True),
    (150, 8, 1e6, 0.0, 0.2, 0.3, True),
    (200, 4, 1.0, 1e6, 1.0, 0.0, True),
    (300, 13, 1e2, -50.0, 0.3, 0.7, True),
    (500, 2, 1.0, 0.0, 5.0, 0.99, True),
    (800, 6, 1e3, 1e3, 0.1, 0.5, True),
    (1_000, 13, 1.0, 0.0, 0.3, 0.95, True),
    (2_000, 3, 1e-3, 0.0, 1.0, 0.2, True),
    (5_000, 10, 1e2, 1e4, 0.5, 0.6, True),
    (10_000, 13, 1.0, 0.0, 0.3, 0.8, True),
    (400, 5, 1.0, 0.0, 0.5, 0.4, False),
    (3_000, 9, 1e3, 0.0, 1.0, 0.85, False),
]
IDS = [f"n{c[0]}-p{c[1]}-s{c[2]:g}-o{c[3]:g}-r{c[5]:g}-i{int(c[6])}" for c in CONFIGS]


def make_config(n, p, spread, offset, noise, rho, fit_intercept, seed=0):
    """Equicorrelated features (pairwise correlation rho), then rescaled and shifted."""
    rng = np.random.default_rng(seed + 1_000 * p + n)
    common = rng.normal(size=(n, 1))
    X = np.sqrt(1 - rho) * rng.normal(size=(n, p)) + np.sqrt(rho) * common
    scales = np.logspace(-0.5, 0.5, p) ** np.log10(spread) if p > 1 else np.ones(1)
    X = X * scales + offset * scales
    beta = rng.normal(size=p) / scales
    intercept = 1.5 if fit_intercept else 0.0
    y = intercept + X @ beta + noise * rng.normal(size=n)
    return X, y


def normwise_gap(ours, theirs):
    """Largest error, relative to the largest reference value."""
    ours, theirs = np.atleast_1d(ours), np.atleast_1d(theirs)
    return np.abs(ours - theirs).max() / max(np.abs(theirs).max(), 1e-300)


def standardise(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
class TestParitySweep:
    def test_linear_regression(self, config):
        """Against sklearn with rank truncation off -- see `TestSklearnDefaultTruncation`."""
        X, y = make_config(*config)
        ours = LinearRegression(fit_intercept=config[6]).fit(X, y)
        theirs = SklearnLinearRegression(fit_intercept=config[6], tol=1e-15).fit(X, y)
        assert normwise_gap(ours.coef_, theirs.coef_) < 1e-8
        assert normwise_gap(ours.predict(X), theirs.predict(X)) < 1e-10

    @pytest.mark.parametrize("alpha", [1e-2, 1.0, 100.0])
    def test_ridge(self, config, alpha):
        X, y = make_config(*config)
        ours = RidgeRegression(alpha, fit_intercept=config[6]).fit(X, y)
        theirs = SklearnRidge(alpha=alpha, fit_intercept=config[6]).fit(X, y)
        assert normwise_gap(ours.coef_, theirs.coef_) < 1e-8
        assert normwise_gap(ours.predict(X), theirs.predict(X)) < 1e-10

    def test_scaler(self, config):
        X, _ = make_config(*config)
        ours = StandardScaler().fit(X)
        theirs = SklearnScaler().fit(X)
        assert ours.mean_ == pytest.approx(theirs.mean_, rel=1e-12, abs=1e-12)
        assert ours.scale_ == pytest.approx(theirs.scale_, rel=1e-10)
        assert normwise_gap(ours.transform(X), theirs.transform(X)) < 1e-9

    def test_gradient_descent_reaches_sklearn(self, config):
        X, y = make_config(*config)
        Xs = standardise(X)
        ours = GradientDescentRegression(fit_intercept=config[6], tol=1e-9,
                                         max_iter=200_000).fit(Xs, y)
        theirs = SklearnLinearRegression(fit_intercept=config[6]).fit(Xs, y)
        assert ours.converged_
        assert normwise_gap(ours.predict(Xs), theirs.predict(Xs)) < 1e-6


class TestSklearnDefaultTruncation:
    """Found by the sweep: here the reference is the one that is wrong.

    `sklearn.linear_model.LinearRegression` defaults to ``tol=1e-6`` (changed
    in 1.9), which it passes to `scipy.linalg.lstsq` as ``cond``: singular
    values below 1e-6 of the largest are discarded. That cutoff depends on the
    features' *units*. Columns with standard deviations from 0.0009 to 987 --
    a perfectly well-posed problem, correlation-matrix condition 7.9 -- have
    a smallest singular value of 9.2e-3 against a cutoff of 1.2e-2, so sklearn
    silently fits rank 7 instead of 8 and returns a non-minimiser.

    The arbiter is the definition, not either implementation: least squares is
    whatever minimises the residual. Ours does; sklearn's default does not.
    The real feature matrix (condition 213) is nowhere near the cutoff, so no
    number in the project changes. With ``tol=1e-15`` sklearn agrees with us,
    which is what `TestParitySweep` compares against.
    """

    def test_default_sklearn_drops_a_direction_and_fits_worse(self):
        X, y = make_config(150, 8, 1e6, 0.0, 0.2, 0.3, True)
        ours = LinearRegression().fit(X, y)
        default = SklearnLinearRegression().fit(X, y)
        untruncated = SklearnLinearRegression(tol=1e-15).fit(X, y)

        assert default.rank_ == 7 and untruncated.rank_ == 8
        assert ours.condition_number_ < 10  # our scale-free guard: well posed

        residual = lambda m: np.sum((y - m.predict(X)) ** 2)  # noqa: E731
        assert residual(ours) < 0.9 * residual(default)
        assert normwise_gap(ours.coef_, untruncated.coef_) < 1e-8


class TestGradientDescentErrorBound:
    """Why GD is compared with a looser tolerance -- derived, not chosen.

    The cost is quadratic with Hessian H. Near the optimum theta*, the
    gradient is ``H (theta - theta*)``, so ``||theta - theta*|| <= ||g|| / mu``
    with mu the smallest eigenvalue of H. The stopping rule caps each of the
    ``p + 1`` gradient components at `tol`, so ``||g|| <= sqrt(p+1) * tol``.

    The closed forms carry only rounding error (~1e-12). Gradient descent
    carries *optimisation* error, by design, and this is its exact size.
    """

    @pytest.mark.parametrize("config", CONFIGS, ids=IDS)
    @pytest.mark.parametrize("tol", [1e-3, 1e-6])
    def test_coefficient_error_respects_the_bound(self, config, tol):
        X, y = make_config(*config)
        Xs = standardise(X)
        fit_intercept = config[6]

        exact = LinearRegression(fit_intercept=fit_intercept).fit(Xs, y)
        model = GradientDescentRegression(fit_intercept=fit_intercept, tol=tol,
                                          max_iter=200_000).fit(Xs, y)
        assert model.converged_

        design = np.column_stack([np.ones(len(Xs)), Xs]) if fit_intercept else Xs
        mu = np.linalg.eigvalsh(design.T @ design / len(Xs))[0]
        bound = np.sqrt(design.shape[1]) * tol / mu

        error = np.linalg.norm(np.r_[model.intercept_ - exact.intercept_,
                                     model.coef_ - exact.coef_])
        assert error <= bound


class TestInvariants:
    """Properties of least squares itself, whoever computes it."""

    @pytest.mark.parametrize("estimator", [LinearRegression(), RidgeRegression(10.0)],
                             ids=["ols", "ridge"])
    def test_coefficients_are_linear_in_the_target(self, estimator):
        """Both are linear smoothers: beta(a y1 + b y2) = a beta(y1) + b beta(y2)."""
        X, y1 = make_config(500, 4, 10.0, 2.0, 0.5, 0.3, True, seed=1)
        _, y2 = make_config(500, 4, 10.0, 2.0, 0.5, 0.3, True, seed=2)
        combined = estimator.fit(X, 2.0 * y1 - 3.0 * y2).coef_.copy()
        parts = 2.0 * estimator.fit(X, y1).coef_ - 3.0 * estimator.fit(X, y2).coef_
        assert normwise_gap(combined, parts) < 1e-10

    @pytest.mark.parametrize("estimator", [LinearRegression(), RidgeRegression(10.0)],
                             ids=["ols", "ridge"])
    def test_row_order_does_not_matter(self, estimator):
        X, y = make_config(800, 6, 1e2, 5.0, 0.5, 0.5, True)
        order = np.random.default_rng(3).permutation(len(y))
        original = estimator.fit(X, y).coef_.copy()
        shuffled = estimator.fit(X[order], y[order]).coef_
        assert normwise_gap(shuffled, original) < 1e-10

    def test_duplicating_every_row_leaves_ols_unchanged(self):
        X, y = make_config(300, 5, 1.0, 0.0, 0.5, 0.3, True)
        once = LinearRegression().fit(X, y).coef_
        twice = LinearRegression().fit(np.vstack([X, X]), np.r_[y, y]).coef_
        assert normwise_gap(twice, once) < 1e-10

    def test_duplicating_every_row_halves_the_ridge_penalty(self):
        """The 'alpha is in units of rows' claim, made exact.

        Doubling the data doubles the squared-error sum but not the penalty, so
        ridge(alpha) on the doubled data is ridge(alpha / 2) on the original.
        """
        X, y = make_config(300, 5, 1.0, 0.0, 0.5, 0.3, True)
        doubled = RidgeRegression(80.0).fit(np.vstack([X, X]), np.r_[y, y]).coef_
        halved = RidgeRegression(40.0).fit(X, y).coef_
        unchanged = RidgeRegression(80.0).fit(X, y).coef_
        assert normwise_gap(doubled, halved) < 1e-10
        assert normwise_gap(doubled, unchanged) > 1e-4

    def test_three_routes_agree_on_an_ill_posed_problem(self):
        """Duplicated column: OLS has infinitely many answers, three methods pick one.

        Gradient descent from zero never moves along the null space, so it
        converges to the minimum-norm solution -- an implicit regulariser, with
        no penalty anywhere in the code. Ridge with a vanishing penalty and
        the pseudo-inverse land on the same point.
        """
        rng = np.random.default_rng(4)
        x, z = rng.normal(size=2_000), rng.normal(size=2_000)
        X = standardise(np.column_stack([x, x, z]))
        y = 2.0 * X[:, 0] - X[:, 2] + rng.normal(0.0, 0.1, 2_000)

        centred_y = y - y.mean()
        minimum_norm = np.linalg.pinv(X) @ centred_y
        descent = GradientDescentRegression(tol=1e-10).fit(X, y).coef_
        ridge = RidgeRegression(1e-4).fit(X, y).coef_

        assert descent[0] == pytest.approx(descent[1], rel=1e-9)
        assert descent == pytest.approx(minimum_norm, abs=1e-8)
        assert ridge == pytest.approx(minimum_norm, abs=1e-6)


class TestNumericalStability:
    @pytest.mark.parametrize("scale", [1e-8, 1e8])
    def test_coefficients_scale_with_the_target(self, scale):
        X, y = make_config(500, 4, 10.0, 0.0, 0.5, 0.3, True)
        base = LinearRegression().fit(X, y)
        scaled = LinearRegression().fit(X, y * scale)
        assert scaled.coef_ == pytest.approx(base.coef_ * scale, rel=1e-10)
        assert scaled.intercept_ == pytest.approx(base.intercept_ * scale, rel=1e-10)

    @pytest.mark.parametrize("offset", [1e6, 1e9])
    def test_large_offsets_are_absorbed_by_centring(self, offset):
        """Features far from zero, as raw prices are in Experiment 0.

        A ones column would be almost collinear with them. Centring removes the
        offset before the system is formed, so the slopes stay accurate.
        """
        X, y = make_config(500, 3, 1.0, 0.0, 0.5, 0.0, True)
        base = LinearRegression().fit(X, y).coef_
        shifted = LinearRegression().fit(X + offset, y).coef_
        assert normwise_gap(shifted, base) < 1e-6

    def test_power_iteration_with_a_repeated_top_eigenvalue(self):
        """No spectral gap at the top: the Rayleigh quotient is still exact."""
        rng = np.random.default_rng(5)
        raw = rng.normal(size=(500, 3))
        basis, _ = np.linalg.qr(raw - raw.mean(axis=0))
        X = basis * np.sqrt(500)  # every eigenvalue of the Hessian equals 1
        assert hessian_top_eigenvalue(X) == pytest.approx(1.0, rel=1e-12)


class TestStateAndInputs:
    def test_float32_input_is_fitted_in_float64(self):
        X, y = make_config(500, 4, 1.0, 0.0, 0.5, 0.3, True)
        model = LinearRegression().fit(X.astype(np.float32), y.astype(np.float32))
        assert model.coef_.dtype == np.float64

    def test_gradient_descent_is_deterministic(self):
        X, y = make_config(500, 4, 1.0, 0.0, 0.5, 0.3, True)
        Xs = standardise(X)
        a = GradientDescentRegression().fit(Xs, y)
        b = GradientDescentRegression().fit(Xs, y)
        np.testing.assert_array_equal(a.coef_, b.coef_)
        np.testing.assert_array_equal(a.cost_history_, b.cost_history_)

    @pytest.mark.parametrize("estimator", [
        LinearRegression(), RidgeRegression(1.0), GradientDescentRegression(),
    ], ids=["ols", "ridge", "gd"])
    def test_refitting_replaces_all_fitted_state(self, estimator):
        X, y = make_config(500, 4, 1.0, 0.0, 0.5, 0.3, True)
        Xs = standardise(X)
        estimator.fit(pd.DataFrame(Xs, columns=list("abcd")), y)
        estimator.fit(Xs[:, :2], y)
        assert estimator.n_features_ == 2
        assert estimator.feature_names_ == ["x0", "x1"]
        assert estimator.coef_.shape == (2,)
        # Fitted on an array now, so any frame of the right width is accepted.
        estimator.predict(pd.DataFrame(Xs[:, :2], columns=["p", "q"]))


class TestColumnHandling:
    """The two defects the audit found, pinned down."""

    @pytest.mark.parametrize("estimator", [
        LinearRegression(), RidgeRegression(1.0), GradientDescentRegression(),
    ], ids=["ols", "ridge", "gd"])
    def test_fitted_on_array_predicts_on_dataframe(self, estimator):
        """Was a false failure: placeholder names compared with real columns."""
        X, y = make_config(500, 3, 1.0, 0.0, 0.5, 0.3, True)
        Xs = standardise(X)
        estimator.fit(Xs, y)
        frame = pd.DataFrame(Xs, columns=["a", "b", "c"])
        np.testing.assert_allclose(estimator.predict(frame), estimator.predict(Xs))

    def test_fitted_on_dataframe_still_rejects_reordered_columns(self):
        X, y = make_config(500, 3, 1.0, 0.0, 0.5, 0.3, True)
        frame = pd.DataFrame(X, columns=["a", "b", "c"])
        model = LinearRegression().fit(frame, y)
        with pytest.raises(ValueError, match="do not match"):
            model.predict(frame[["c", "a", "b"]])

    def test_scaler_rejects_reordered_columns(self):
        """Was silent: each column centred with another column's mean."""
        X, _ = make_config(500, 3, 1e3, 5.0, 0.5, 0.3, True)
        frame = pd.DataFrame(X, columns=["a", "b", "c"])
        scaler = StandardScaler().fit(frame)
        assert scaler.feature_names_ == ["a", "b", "c"]
        with pytest.raises(ValueError, match="do not match"):
            scaler.transform(frame[["b", "a", "c"]])
        with pytest.raises(ValueError, match="do not match"):
            scaler.inverse_transform(frame[["b", "a", "c"]])

    def test_scaler_accepts_arrays_and_frames_interchangeably(self):
        X, _ = make_config(500, 3, 1.0, 0.0, 0.5, 0.3, True)
        frame = pd.DataFrame(X, columns=["a", "b", "c"])
        from_frame = StandardScaler().fit(frame)
        from_array = StandardScaler().fit(X)
        assert from_array.feature_names_ is None
        # Not bitwise: a frame and an array may sum in different memory orders.
        np.testing.assert_allclose(from_frame.transform(X), from_array.transform(frame),
                                   rtol=1e-12, atol=1e-12)


class TestCoverageGuard:
    """Fails when a public class or function is added to `src.models` unlisted.

    Listing it here is the prompt to add it to the parity sweep above. Verified
    to fail by temporarily defining an extra public function in the module.
    """

    LINEAR = {
        "LinearRegression", "RidgeRegression", "GradientDescentRegression",
        "hessian_top_eigenvalue",
        "CollinearityError", "ConvergenceWarning", "DivergenceError",
    }
    SCALER = {"StandardScaler"}

    @staticmethod
    def public_api(module) -> set[str]:
        return {
            name
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and (inspect.isclass(obj) or inspect.isfunction(obj))
            and obj.__module__ == module.__name__
        }

    def test_linear_regression_module_is_fully_listed(self):
        assert self.public_api(linear_module) == self.LINEAR

    def test_scaler_module_is_fully_listed(self):
        assert self.public_api(scaler_module) == self.SCALER
