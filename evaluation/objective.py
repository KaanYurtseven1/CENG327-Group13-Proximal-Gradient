"""Part 1 – Abdullah Kasım: shared LASSO objective."""

from __future__ import annotations

import numpy as np


def objective(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    regularization: float,
) -> float:
    """Compute the LASSO objective value.

    Evaluates:
        F(w) = (1 / (2n)) * ||Xw - y||_2^2 + lambda * ||w||_1

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n_samples, n_features)``.
    y : np.ndarray
        Centered target vector of shape ``(n_samples,)``.
    weights : np.ndarray
        Model weight vector ``w`` of shape ``(n_features,)``.
    regularization : float
        Non-negative L1 regularization parameter ``lambda``.

    Returns
    -------
    float
        Scalar LASSO objective value ``F(w)``.

    Raises
    ------
    ValueError
        If array dimensions are incompatible, ``X`` is empty, or
        ``regularization < 0``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    reg_val = float(regularization)

    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2-D array, got shape {X_arr.shape}.")
    n_samples, n_features = X_arr.shape
    if n_samples == 0:
        raise ValueError("X must contain at least one sample.")
    if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
        raise ValueError(
            f"y must be a 1-D array of length {n_samples}, got shape {y_arr.shape}."
        )
    if weights_arr.ndim != 1 or weights_arr.shape[0] != n_features:
        raise ValueError(
            f"weights must be a 1-D array of length {n_features}, "
            f"got shape {weights_arr.shape}."
        )
    if not np.isfinite(reg_val) or reg_val < 0.0:
        raise ValueError(
            f"regularization must be a finite non-negative float, got {regularization}."
        )

    # Residual vector: r = Xw - y  (prediction error for each of the n samples)
    residual = X_arr @ weights_arr - y_arr

    # Smooth least-squares data-fidelity term: f(w) = (1 / (2n)) * ||Xw - y||_2^2
    # where ||r||_2^2 = r^T r = sum_{i=1}^{n} (x_i^T w - y_i)^2
    data_fit = 0.5 * float(np.dot(residual, residual)) / n_samples

    # Non-smooth L1 regularization penalty: g(w) = lambda * ||w||_1
    # where ||w||_1 = sum_{j=1}^{p} |w_j| promotes sparsity in w
    l1_penalty = reg_val * float(np.sum(np.abs(weights_arr)))

    # Composite LASSO objective: F(w) = f(w) + g(w)
    return float(data_fit + l1_penalty)


if __name__ == "__main__":
    X_demo = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_demo = np.array([1.0, 2.0, 3.0])
    zero_weights = np.zeros(2)
    sample_weights = np.array([0.5, -0.25])
    reg_demo = 0.1

    print("objective(weights=0):", objective(X_demo, y_demo, zero_weights, reg_demo))
    print(
        "objective(weights=[0.5, -0.25]):",
        objective(X_demo, y_demo, sample_weights, reg_demo),
    )

