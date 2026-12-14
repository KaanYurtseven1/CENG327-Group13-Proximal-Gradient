"""Part 3 – Salih: shared numerical helpers.

LASSO objective:
    F(w) = f(w) + g(w)
    f(w) = (1 / (2n)) * ||Xw - y||_2^2   (smooth part)
    g(w) = lambda * ||w||_1              (non-smooth part)
"""

import numpy as np


def gradient(X, y, w):
    """Gradient of the smooth least-squares term f(w).

    grad f(w) = (1 / n) * X^T (Xw - y)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    n_samples = X.shape[0]
    residual = X @ w - y
    return X.T @ residual / n_samples


def soft_threshold(z, threshold):
    """Proximal operator of threshold * ||.||_1 (element-wise).

    S_t(z) = sign(z) * max(|z| - t, 0)
    Values with |z| <= t become exactly zero, which creates sparsity.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    z = np.asarray(z, dtype=float)
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0.0)


def lipschitz_constant(X):
    """Lipschitz constant of grad f.

    The Hessian of f is X^T X / n, so L = sigma_max(X)^2 / n,
    where sigma_max is the largest singular value of X.
    """
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    sigma_max = np.linalg.norm(X, ord=2)
    return float(sigma_max ** 2 / n_samples)
