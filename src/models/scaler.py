"""Feature standardisation, fitted on training data only.

Subtracts each column's mean and divides by its standard deviation, so every
feature arrives at the model centred on 0 with unit spread.

Two reasons this exists in a project whose main estimator would not strictly
need it.

**Gradient descent needs it.** Ordinary least squares solved in closed form is
equivariant to any affine rescaling of the features -- the coefficients absorb
the change and the predictions come out identical. Gradient descent is not. It
takes one shared step size across every coordinate, so a feature measured in
hundreds and a feature measured in hundredths pull the update at wildly
different rates, and the path down the loss surface turns into a zig-zag along
a narrow valley. Standardising turns that valley round. Measured on the real
features (see `GradientDescentRegression`): the Hessian's condition number falls
from 49,050 to 133, and convergence from 233,422 iterations to 1,125.

**Ridge needs it even more.** The L2 penalty is `lambda * sum(beta^2)`, which
treats every coefficient as comparable. Coefficients on unstandardised features
are not comparable: one measured in units a thousand times smaller carries a
coefficient a thousand times larger, and eats essentially the whole penalty
budget. Ridge on unstandardised features silently regularises the wrong things.

The fitting rule
----------------
`fit` sees training rows only, and `transform` applies those frozen statistics
to the test rows. Fitting on the full dataset is the textbook leak: the mean
used to centre 2005 would then carry information from 2020.

How much that leak actually costs was measured rather than assumed, and the
answer is narrower than the rule suggests:

- **Closed-form OLS: exactly nothing.** Walk-forward R^2 agrees to 1e-16 whether
  the scaler was fitted on the training rows, on everything, or not used at all.
  Least squares absorbs any affine rescaling into its coefficients.
- **Ridge: an inverted U in the penalty.** Maximum prediction gap on one real
  fold runs 1.1e-08 at lambda=1e-2, 2.5e-02 at lambda=1e5, and 6.5e-07 at
  lambda=1e12. A weak penalty leaves ridge behaving like OLS; an overwhelming
  one crushes every coefficient to zero. The leak only bites in between.

So the rule is kept because it is free and because the discipline transfers to
models where it is not free -- not because it rescues this project's headline
number. `test_scaler.py` pins both facts down.
"""

from __future__ import annotations

from typing import Self

import numpy as np


class StandardScaler:
    """Centre and rescale each column using statistics fitted once.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Column means learnt from the training data.
    scale_ : ndarray of shape (n_features,)
        Column standard deviations, with zeros replaced by 1.0.
    n_features_ : int
        Column count seen during `fit`, checked on every later `transform`.
    feature_names_ : list of str or None
        Columns of the DataFrame passed to `fit`, or None for an array. When
        set, a DataFrame passed to `transform` must have the same columns in
        the same order -- otherwise each column would be centred with another
        column's mean, silently. Arrays are checked by width only.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_features_: int | None = None
        self.feature_names_: list[str] | None = None

    def _check_columns(self, X) -> None:
        columns = getattr(X, "columns", None)
        if columns is None or self.feature_names_ is None:
            return
        names = [str(c) for c in columns]
        if names != self.feature_names_:
            raise ValueError(
                f"columns {names} do not match the fitted features {self.feature_names_}"
            )

    @staticmethod
    def _validate(X, name: str = "X") -> np.ndarray:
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

    def fit(self, X) -> Self:
        """Learn column means and standard deviations. Training rows only.

        Uses the population standard deviation (``ddof=0``), matching
        scikit-learn. The alternative -- pandas' default ``ddof=1`` -- would
        shift every scaled value by a factor of ``sqrt(n / (n-1))`` and break
        the parity test in `test_scaler.py`. On a million rows the difference is
        invisible and still enough to fail an exact comparison, which is exactly
        the kind of silent discrepancy this project tries to surface.
        """
        matrix = self._validate(X)

        self.mean_ = matrix.mean(axis=0)
        scale = matrix.std(axis=0, ddof=0)

        # A constant column has zero spread and nothing to normalise. Dividing
        # would give inf or NaN; leaving the scale at 1.0 centres the column to
        # exactly zero and passes it through harmlessly. `pipeline.py` already
        # forbids constant features, so this is a guard, not a workaround.
        self.scale_ = np.where(scale == 0.0, 1.0, scale)
        self.n_features_ = matrix.shape[1]
        columns = getattr(X, "columns", None)
        self.feature_names_ = None if columns is None else [str(c) for c in columns]
        return self

    def transform(self, X) -> np.ndarray:
        """Apply the fitted statistics. Never recomputes them."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("call fit() before transform()")

        self._check_columns(X)
        matrix = self._validate(X)
        if matrix.shape[1] != self.n_features_:
            raise ValueError(
                f"expected {self.n_features_} features, got {matrix.shape[1]}"
            )
        return (matrix - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        """Fit and transform in one call.

        Correct only where the argument is the training set. Reaching for this
        on a full dataset before splitting is how scaler leakage usually
        happens, so the walk-forward runner calls `fit` and `transform`
        separately and never this.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X) -> np.ndarray:
        """Return scaled values to their original units.

        Needed when reporting: a coefficient fitted on standardised features
        answers "per standard deviation of this feature", and converting back to
        original units is what makes it interpretable.
        """
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("call fit() before inverse_transform()")

        self._check_columns(X)
        matrix = self._validate(X)
        if matrix.shape[1] != self.n_features_:
            raise ValueError(
                f"expected {self.n_features_} features, got {matrix.shape[1]}"
            )
        return matrix * self.scale_ + self.mean_
