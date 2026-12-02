"""Ordinary least squares, solved two ways: the normal equation and gradient descent.

`LinearRegression` solves it exactly. `GradientDescentRegression` (bottom of
the module) walks downhill to the same answer and documents what that costs.

The model is ``y = intercept + X @ coef``, and the coefficients minimise the sum
of squared residuals ``||y - X beta||^2``. Its gradient is ``-2 X^T (y - X beta)``,
and setting it to zero gives the normal equation

    (X^T X) beta = X^T y

-- a ``p x p`` linear system, where ``p`` is the number of features. On this
project's data that is 13 x 13, built from 1.77 million rows.

Three implementation choices, each measured on the real feature matrix rather
than taken on faith.

**The intercept is handled by centring, not by a column of ones.** Prepending a
ones column is the literal textbook formula. Centring ``X`` and ``y`` first,
solving for the slopes, and recovering ``intercept = mean(y) - mean(X) @ coef``
gives the same answer, but the system is better conditioned. The features have
means far from zero (``log_vol_5`` averages -1.49), so the ones column is nearly
collinear with them. Measured condition number of ``X^T X``: 4.9e4 with the ones
column and 5.0e3 after centring, a factor of ten. Centring also isolates the
intercept from the rest of the system, which ridge (item 4.4) needs, because the
intercept must not be penalised.

**`np.linalg.solve`, never `inv`.** The difference is narrower than usually
claimed. ``solve`` is backward stable: the coefficients it returns satisfy the
normal equation to about 1e-17, whatever the conditioning. The residual after
``inv`` grows with the condition number, to 7.8e-6 at cond 4e12. But the
*distance to the true coefficients* came out identical for both at every
conditioning tested (5.5e-4 at cond 4e12). That error is set by the problem
itself, at roughly ``cond * machine epsilon``, and no solver recovers digits the
data does not hold. So ``solve`` is the right call, being exact on its own terms
and also 12x faster, but it does not rescue an ill-conditioned fit. Only the
guard below does.

**The normal equation rather than QR or SVD.** Forming ``X^T X`` squares the
condition number of ``X``, which is the standard argument for ``lstsq``. Here
the squared figure is 5.0e3, leaving about twelve of sixteen significant digits.
Ours and ``np.linalg.lstsq`` agree to 4e-13 on the full matrix, and building
the 13 x 13 system takes 0.05 s against 0.56 s for ``lstsq`` on the
1.77-million-row matrix. For a tall, narrow, well-conditioned problem the normal
equation is the faster choice and still accurate.

The collinearity guard
----------------------
An exactly collinear feature set does not make ``solve`` fail. Rounding keeps
the determinant just off zero, and it returns one of infinitely many coefficient
vectors without complaint. Phase 2 hit exactly this with ``vol_ratio``, which is
``log_vol_5 - log_vol_21`` by construction. ``fit`` therefore checks the
conditioning of the feature *correlation* matrix, which is scale-free and so
measures collinearity rather than units, and refuses above `MAX_CONDITION`:

    real 13-feature set        1.3e2
    Experiment 0 (3 lagged prices, correlation 0.9998)   1.5e4
    real set + vol_ratio       9.3e14 to infinity, depending on rounding

The default of 1e10 sits six orders above the worst legitimate case and at
least five below the broken one. Without the guard, adding ``vol_ratio`` moves
the ``log_vol_5`` coefficient from +0.063 to +0.233 at the same R^2: a
different, equally "valid" answer. When it trips, the error names the features in the
offending linear combination (the eigenvector of the smallest eigenvalue). For
``vol_ratio`` that is ``log_vol_5``, ``log_vol_21`` and ``vol_ratio``: the
exact identity, recovered from the data.
"""

from __future__ import annotations

import warnings
from typing import Literal, Self

import numpy as np

#: Largest correlation-matrix condition number `fit` accepts. Coefficient error
#: grows like ``cond * 2.2e-16``, so 1e10 still leaves about six reliable digits.
MAX_CONDITION = 1e10

#: Minimum absolute loading for a feature to be named in a `CollinearityError`.
_LOADING_THRESHOLD = 0.1


class CollinearityError(np.linalg.LinAlgError):
    """The features are (nearly) linearly dependent, so the fit is not unique."""


def _feature_names(X) -> list[str] | None:
    columns = getattr(X, "columns", None)
    return None if columns is None else [str(c) for c in columns]


def _as_matrix(X, name: str = "X") -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got {matrix.ndim} dimensions")
    if matrix.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return matrix


def _as_vector(y, name: str = "y") -> np.ndarray:
    vector = np.asarray(y, dtype=float)
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector.ravel()
    if vector.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {vector.shape}")
    if vector.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return vector


class _LinearModel:
    """Input handling and prediction shared by both solvers.

    Whatever finds the coefficients, the fitted model is the same object:
    ``intercept_ + X @ coef_``.
    """

    fit_intercept: bool
    coef_: np.ndarray | None
    intercept_: float | None
    n_features_: int | None
    feature_names_: list[str] | None
    #: Whether `feature_names_` came from real DataFrame columns. Placeholder
    #: names (``x0, x1, ...``) are never checked against a frame's columns.
    _fitted_with_names: bool = False

    def _prepare(self, X, y) -> tuple[np.ndarray, np.ndarray]:
        """Validate the training data and record the feature names."""
        names = _feature_names(X)
        matrix = _as_matrix(X)
        target = _as_vector(y)

        n_samples, n_features = matrix.shape
        if len(target) != n_samples:
            raise ValueError(f"X has {n_samples} rows but y has {len(target)}")
        n_parameters = n_features + int(self.fit_intercept)
        if n_samples < n_parameters:
            raise ValueError(
                f"{n_samples} rows cannot determine {n_parameters} parameters"
            )

        self.feature_names_ = names or [f"x{i}" for i in range(n_features)]
        self._fitted_with_names = names is not None
        self.n_features_ = n_features
        return matrix, target

    def predict(self, X) -> np.ndarray:
        """Return ``intercept_ + X @ coef_``."""
        if self.coef_ is None:
            raise RuntimeError("call fit() before predict()")

        # Only real names are compared. A model fitted on an array has no column
        # order to defend, so a frame at predict time is checked by width alone.
        names = _feature_names(X)
        if names is not None and self._fitted_with_names and names != self.feature_names_:
            raise ValueError(
                f"columns {names} do not match the fitted features {self.feature_names_}"
            )
        matrix = _as_matrix(X)
        if matrix.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {matrix.shape[1]}")
        return self.intercept_ + matrix @ self.coef_


class LinearRegression(_LinearModel):
    """Least squares through the normal equation, with a collinearity guard.

    Parameters
    ----------
    fit_intercept
        Fit an unpenalised intercept by centring. Turn it off only when the data
        is already centred or the model must pass through the origin.
    max_condition
        Condition number of the feature correlation matrix above which `fit`
        raises `CollinearityError` instead of returning arbitrary coefficients.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_ : int
    feature_names_ : list of str
        Taken from DataFrame columns, or ``x0, x1, ...`` for arrays. `predict`
        checks DataFrame columns against it, so a reordered frame fails loudly
        instead of being multiplied by the wrong coefficients.
    condition_number_ : float
        Condition number of the feature correlation matrix seen in `fit`.
    """

    def __init__(self, *, fit_intercept: bool = True, max_condition: float = MAX_CONDITION):
        if max_condition <= 1.0:
            raise ValueError("max_condition must be greater than 1")
        self.fit_intercept = fit_intercept
        self.max_condition = max_condition

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_: int | None = None
        self.feature_names_: list[str] | None = None
        self.condition_number_: float | None = None

    def fit(self, X, y) -> Self:
        """Solve ``(X^T X) beta = X^T y`` on centred data."""
        matrix, target = self._prepare(X, y)
        n_features = matrix.shape[1]

        if self.fit_intercept:
            x_mean = matrix.mean(axis=0)
            y_mean = float(target.mean())
            matrix = matrix - x_mean
            target = target - y_mean
        else:
            x_mean = np.zeros(n_features)
            y_mean = 0.0

        gram = matrix.T @ matrix
        moment = matrix.T @ target
        system = gram + self._penalty() * np.eye(n_features)
        self.condition_number_ = self._check_conditioning(system)

        self.coef_ = np.linalg.solve(system, moment)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        self._after_fit(gram)
        return self

    def _penalty(self) -> float:
        """L2 penalty added to the diagonal. Zero here; ridge overrides it."""
        return 0.0

    def _after_fit(self, gram: np.ndarray) -> None:
        """Hook for subclasses that report something about the fitted system."""

    def _check_conditioning(self, gram: np.ndarray) -> float:
        """Return the correlation-matrix condition number, or raise if too large.

        Dividing ``X^T X`` by the column norms turns it into a matrix of
        correlations (cosines, without an intercept). Its conditioning reflects
        only how close the columns are to linear dependence, not the units
        they happen to be measured in.
        """
        diagonal = np.diag(gram)
        constant = np.flatnonzero(diagonal <= 0.0)
        if constant.size:
            named = [self.feature_names_[i] for i in constant]
            raise CollinearityError(
                f"feature(s) {named} are zero after centring: a constant column "
                f"is indistinguishable from the intercept"
            )

        scale = 1.0 / np.sqrt(diagonal)
        correlation = gram * scale[:, None] * scale[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)

        smallest = eigenvalues[0]
        condition = float(eigenvalues[-1] / smallest) if smallest > 0 else float("inf")

        if condition > self.max_condition:
            loadings = eigenvectors[:, 0]
            order = np.argsort(-np.abs(loadings))
            involved = [
                f"{self.feature_names_[i]} ({loadings[i]:+.3f})"
                for i in order
                if abs(loadings[i]) >= _LOADING_THRESHOLD
            ]
            raise CollinearityError(
                f"feature correlation matrix has condition number {condition:.2e} "
                f"(limit {self.max_condition:.0e}): coefficients are not uniquely "
                f"determined. Near-dependent combination: {', '.join(involved)}"
            )
        return condition


class RidgeRegression(LinearRegression):
    """Least squares with an L2 penalty on the coefficients.

    Minimises ``||y - intercept - X beta||^2 + alpha * ||beta||^2``, which has
    the closed form

        (X^T X + alpha I) beta = X^T y        (X and y centred)

    This is the same convention as `sklearn.linear_model.Ridge`, so ``alpha``
    is directly comparable. ``alpha = 0`` is exactly `LinearRegression`.

    **The intercept is not penalised.** Centring removes it from the system
    before the penalty is added, so it is recovered afterwards as
    ``mean(y) - mean(X) @ beta``. Penalising it would shrink predictions toward
    zero rather than toward the mean, and would make the model's output depend
    on where the target's origin happens to sit.

    **What the penalty does, geometrically.** Minimising the penalised loss is
    the same as minimising squared error inside a ball ``||beta|| <= t``. Where
    the data pins a direction down firmly (a large eigenvalue ``d`` of
    ``X^T X``), the solution barely moves. Where the data is vague (a small
    ``d``, a near-collinear direction), the coefficient is shrunk by
    ``d / (d + alpha)``. Ridge removes variance exactly where least squares has
    the most of it.

    **Standardise first.** The penalty treats every coefficient as comparable,
    which only holds when the features share a scale (see `scaler.py`).

    **``alpha`` is in units of rows.** The squared-error term is a *sum* over
    rows, so the same ``alpha`` is a weaker penalty on a larger dataset. On
    standardised features each eigenvalue of ``X^T X`` is roughly ``n`` times
    the correlation matrix's, and with n = 1.77 million, a penalty of 1e3 barely
    registers. ``effective_dof_`` translates ``alpha`` into a scale-free number.

    **On this project's data, ridge does not help -- measured, not assumed.**
    Walk-forward R^2 falls monotonically with ``alpha`` (0.55117 at 0, 0.55061
    at 1e4, 0.54213 at 1e5). The coefficients do not get more stable across
    folds either; their spread rises slightly at moderate ``alpha``. Choosing
    ``alpha`` by nested validation inside each training window *costs* 0.0034
    of R^2, and even choosing it by peeking at the test years picks 0. With
    1.7 million rows for 13 well-conditioned features (condition 133), least
    squares has no variance worth trading bias for. Ridge stays in the project
    because it resolves exact collinearity, where least squares refuses, and
    because the L2 logic carries over to logistic regression.

    Attributes
    ----------
    effective_dof_ : float
        ``sum(d / (d + alpha))`` over the eigenvalues ``d`` of the centred
        ``X^T X``: the number of coefficients the data still effectively
        determines. Equal to ``n_features_`` at ``alpha = 0``, falling to 0 as
        ``alpha`` grows.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        fit_intercept: bool = True,
        max_condition: float = MAX_CONDITION,
    ):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a non-negative finite number")
        super().__init__(fit_intercept=fit_intercept, max_condition=max_condition)
        self.alpha = float(alpha)
        self.effective_dof_: float | None = None

    def _penalty(self) -> float:
        return self.alpha

    def _after_fit(self, gram: np.ndarray) -> None:
        eigenvalues = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
        if self.alpha == 0.0:
            self.effective_dof_ = float(np.count_nonzero(eigenvalues))
        else:
            self.effective_dof_ = float(np.sum(eigenvalues / (eigenvalues + self.alpha)))


# ---------------------------------------------------------------------------
# Gradient descent
# ---------------------------------------------------------------------------


class ConvergenceWarning(UserWarning):
    """Gradient descent hit `max_iter` before the gradient fell below `tol`."""


class DivergenceError(RuntimeError):
    """The cost rose during gradient descent: the learning rate is too large."""


def hessian_top_eigenvalue(
    X, *, fit_intercept: bool = True, rtol: float = 1e-6, max_iter: int = 100
) -> float:
    """Largest eigenvalue of the least-squares Hessian, by power iteration.

    The cost ``J = ||y - intercept - X beta||^2 / (2n)`` has the constant
    Hessian ``H = A^T A / n``, where ``A`` is ``X`` with a ones column prepended
    when an intercept is fitted. Its largest eigenvalue ``L`` is the curvature
    of the steepest direction, and it sets every learning-rate limit:

    - ``alpha < 2 / L``  gradient descent converges; above it, it diverges.
    - ``alpha = 1 / L``  the textbook safe step, used by ``learning_rate="auto"``.

    ``H`` is never formed. Each power-iteration step costs two passes over
    ``X``, the same as one gradient step, so the estimate stays O(n p) like the
    rest of gradient descent. The Rayleigh quotient approaches ``L`` from below.
    """
    matrix = _as_matrix(X)
    n_samples = matrix.shape[0]
    size = matrix.shape[1] + int(fit_intercept)

    # Seeded rather than all-ones: a fixed vector could be orthogonal to the top
    # eigenvector by construction, and a random one almost surely is not.
    vector = np.random.default_rng(0).standard_normal(size)
    vector /= np.linalg.norm(vector)

    estimate = 0.0
    for _ in range(max_iter):
        if fit_intercept:
            image = vector[0] + matrix @ vector[1:]
            product = np.concatenate([[image.mean()], matrix.T @ image / n_samples])
        else:
            product = matrix.T @ (matrix @ vector) / n_samples

        rayleigh = float(vector @ product)
        norm = np.linalg.norm(product)
        if norm == 0.0:
            raise ValueError("the Hessian is zero: every feature is identically zero")
        vector = product / norm

        if abs(rayleigh - estimate) <= rtol * rayleigh:
            return rayleigh
        estimate = rayleigh
    return estimate


class GradientDescentRegression(_LinearModel):
    """The same least-squares model, found by full-batch gradient descent.

    Minimises ``J = ||y - intercept - X beta||^2 / (2n)`` by repeating

        residual   = intercept + X @ coef - y
        coef      -= learning_rate * X^T residual / n
        intercept -= learning_rate * mean(residual)

    from a start at zero. The intercept is learnt like any other parameter.
    Unlike `LinearRegression` there is no centring trick, because what
    gradient descent does to raw features is part of what this class shows.

    Standardise first. On the real features the Hessian's condition number is
    49,050 raw and 133 standardised. With the default step and tolerance that
    is 233,422 iterations against 1,125: 207x, or about 70 minutes against 20
    seconds on the full matrix. This is the measured version of the claim in
    `scaler.py`.

    The fitted coefficients differ from `LinearRegression` by up to ~1e-4
    relative at the default ``tol=1e-6`` (predictions agree to about nine
    digits of R^2). The gap is set by `tol`, not by a defect, and narrows on
    demand: see `test_tighter_tolerance_gets_closer`.

    Parameters
    ----------
    learning_rate
        ``"auto"`` (default) uses ``1 / L``, where ``L`` is the Hessian's
        largest eigenvalue (see `hessian_top_eigenvalue`). A float is used as
        given. Anything at or above ``2 / L`` diverges, and `fit` raises
        `DivergenceError` with the limit in the message.
    tol
        Stop once every component of the gradient is below this in absolute
        value. The gradient is the right thing to test: at the optimum it is
        exactly zero, whereas a small *change in cost* only means progress has
        slowed, which on an ill-conditioned problem happens long before arrival.
    max_iter
        Upper bound on updates. Hitting it emits `ConvergenceWarning` and leaves
        ``converged_`` False. It is never silent.
    fit_intercept
        Learn an intercept alongside the coefficients.

    Attributes
    ----------
    coef_, intercept_, n_features_, feature_names_
        As in `LinearRegression`.
    learning_rate_ : float
        The step actually used, resolved from ``"auto"`` if needed.
    cost_history_ : ndarray
        Cost before the first update and after each one, so ``n_iter_ + 1``
        values.
    n_iter_ : int
        Number of updates performed.
    converged_ : bool
        Whether the gradient fell below `tol`.
    """

    def __init__(
        self,
        *,
        learning_rate: float | Literal["auto"] = "auto",
        tol: float = 1e-6,
        max_iter: int = 10_000,
        fit_intercept: bool = True,
    ):
        if learning_rate != "auto" and not (
            isinstance(learning_rate, (int, float)) and learning_rate > 0
        ):
            raise ValueError("learning_rate must be 'auto' or a positive number")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")

        self.learning_rate = learning_rate
        self.tol = tol
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_: int | None = None
        self.feature_names_: list[str] | None = None
        self.learning_rate_: float | None = None
        self.cost_history_: np.ndarray | None = None
        self.n_iter_: int | None = None
        self.converged_: bool | None = None

    def fit(self, X, y) -> Self:
        """Run gradient descent from zero until the gradient is below `tol`."""
        matrix, target = self._prepare(X, y)
        n_samples, n_features = matrix.shape

        if self.learning_rate == "auto":
            step = 1.0 / hessian_top_eigenvalue(matrix, fit_intercept=self.fit_intercept)
        else:
            step = float(self.learning_rate)

        coef = np.zeros(n_features)
        intercept = 0.0
        residual = -target
        cost = float(residual @ residual) / (2 * n_samples)
        history = [cost]
        converged = False

        for iteration in range(self.max_iter + 1):
            grad_coef = matrix.T @ residual / n_samples
            grad_intercept = float(residual.mean()) if self.fit_intercept else 0.0
            gradient_size = max(float(np.abs(grad_coef).max()), abs(grad_intercept))

            if gradient_size < self.tol:
                converged = True
                break
            if iteration == self.max_iter:
                break

            coef -= step * grad_coef
            intercept -= step * grad_intercept
            residual = intercept + matrix @ coef - target
            new_cost = float(residual @ residual) / (2 * n_samples)

            # Below 2/L every step lowers the cost. Allow only rounding noise.
            if not np.isfinite(new_cost) or new_cost > cost * (1 + 1e-10):
                self._raise_divergence(matrix, step, iteration + 1, cost, new_cost)
            history.append(new_cost)
            cost = new_cost

        self.coef_ = coef
        self.intercept_ = intercept
        self.learning_rate_ = step
        self.cost_history_ = np.asarray(history)
        self.n_iter_ = len(history) - 1
        self.converged_ = converged

        if not converged:
            warnings.warn(
                f"gradient descent stopped at max_iter={self.max_iter} with "
                f"gradient {gradient_size:.2e} (tol {self.tol:.0e}). "
                f"Standardise the features, or raise max_iter.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    def _raise_divergence(self, matrix, step, iteration, before, after) -> None:
        limit = 2.0 / hessian_top_eigenvalue(matrix, fit_intercept=self.fit_intercept)
        raise DivergenceError(
            f"cost rose from {before:.6g} to {after:.6g} at iteration {iteration}: "
            f"learning rate {step:.4g} exceeds the stable limit 2/L = {limit:.4g} "
            f"for this data. Use a smaller step or learning_rate='auto'."
        )
