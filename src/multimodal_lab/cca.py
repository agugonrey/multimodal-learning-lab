"""Regularized CCA with observations in rows and training-only preprocessing."""

import numpy as np


def _matrix(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2D matrix")
    return x


def inverse_sqrt(covariance):
    """Symmetric inverse square root; raise rather than silently invert zero variance."""
    covariance = _matrix(covariance, "covariance")
    if covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
    tolerance = np.finfo(float).eps * max(1.0, abs(eigenvalues).max()) * len(eigenvalues)
    if eigenvalues.min() <= tolerance:
        raise ValueError("Covariance is singular or ill-conditioned; increase ridge or reduce rank")
    return (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T


def paired_correlations(u, v):
    """Pearson correlation of fixed, corresponding projected scores; never fit directions."""
    u, v = _matrix(u, "u"), _matrix(v, "v")
    if u.shape != v.shape or len(u) < 2:
        raise ValueError("Scores must have identical shapes and at least two rows")
    u, v = u - u.mean(0), v - v.mean(0)
    denominator = np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0)
    result = np.full(u.shape[1], np.nan)
    np.divide((u * v).sum(0), denominator, out=result, where=denominator > 0)
    return result


class RidgeCCA:
    """CCA solved by SVD of whitened cross-covariance.

    Ridge singular values are regularized objective values, not necessarily
    ordinary Pearson correlations. Use paired_correlations on held-out scores.
    This intentionally operates in feature space; apply train-fitted PCA before
    fitting very wide omics matrices rather than constructing huge covariances.
    """

    def __init__(self, n_components=2, ridge=1e-3, standardize=True):
        self.n_components = n_components
        self.ridge = ridge
        self.standardize = standardize

    def fit(self, x, y):
        x, y = _matrix(x, "x"), _matrix(y, "y")
        if x.shape[0] != y.shape[0] or len(x) < 2:
            raise ValueError("x and y require paired rows and at least two observations")
        if not np.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        if not isinstance(self.n_components, (int, np.integer)) or not 1 <= self.n_components <= min(x.shape[1], y.shape[1], len(x) - 1):
            raise ValueError("n_components exceeds features or centered sample rank")
        self.x_mean_, self.y_mean_ = x.mean(0), y.mean(0)
        self.x_scale_ = x.std(0, ddof=1) if self.standardize else np.ones(x.shape[1])
        self.y_scale_ = y.std(0, ddof=1) if self.standardize else np.ones(y.shape[1])
        self.x_scale_ = np.where(self.x_scale_ > 0, self.x_scale_, 1.0)
        self.y_scale_ = np.where(self.y_scale_ > 0, self.y_scale_, 1.0)
        xc = (x - self.x_mean_) / self.x_scale_
        yc = (y - self.y_mean_) / self.y_scale_
        denominator = len(x) - 1
        sxx = xc.T @ xc / denominator + self.ridge * np.eye(x.shape[1])
        syy = yc.T @ yc / denominator + self.ridge * np.eye(y.shape[1])
        sxy = xc.T @ yc / denominator
        ax, ay = inverse_sqrt(sxx), inverse_sqrt(syy)
        p, singular_values, qt = np.linalg.svd(ax @ sxy @ ay, full_matrices=False)
        self.x_weights_ = ax @ p[:, :self.n_components]
        self.y_weights_ = ay @ qt.T[:, :self.n_components]
        self.regularized_correlations_ = singular_values[:self.n_components]
        return self

    def transform(self, x=None, y=None):
        if not hasattr(self, "x_weights_"):
            raise RuntimeError("Call fit before transform")
        if x is None and y is None:
            raise ValueError("Provide at least one modality")
        scores = []
        for value, mean, scale, weights, name in (
            (x, self.x_mean_, self.x_scale_, self.x_weights_, "x"),
            (y, self.y_mean_, self.y_scale_, self.y_weights_, "y"),
        ):
            if value is None:
                scores.append(None)
            else:
                value = _matrix(value, name)
                if value.shape[1] != len(mean):
                    raise ValueError(f"{name} feature count differs from training")
                scores.append(((value - mean) / scale) @ weights)
        return tuple(scores)
