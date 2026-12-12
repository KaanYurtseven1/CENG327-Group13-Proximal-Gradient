"""Part 1 – Abdullah Kasım: evaluation metrics."""

from __future__ import annotations

import numpy as np


def validate_target_vectors(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert target and prediction arrays to 1-D float64 vectors."""
    true_array = np.asarray(y_true, dtype=np.float64)
    prediction_array = np.asarray(y_pred, dtype=np.float64)

    if true_array.ndim != 1 or prediction_array.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1-D arrays, got shapes "
            f"{true_array.shape} and {prediction_array.shape}."
        )
    if true_array.shape[0] == 0:
        raise ValueError("y_true and y_pred must contain at least one sample.")
    if true_array.shape != prediction_array.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got "
            f"{true_array.shape[0]} and {prediction_array.shape[0]}."
        )
    return true_array, prediction_array


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE).

    Evaluates:
        RMSE = sqrt((1 / n) * sum{i=1}^{n} (y_i - y_hat_i)^2)

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values of shape ``(n_samples,)``.
    y_pred : np.ndarray
        Predicted target values of shape ``(n_samples,)`` in the same units as
        ``y_true`` (with training target mean added back if targets were centered).

    Returns
    -------
    float
        Non-negative scalar RMSE value.
    """
    true_array, prediction_array = _validate_target_vectors(y_true, y_pred)

    # Prediction error vector: e = y_true - y_pred
    errors = true_array - prediction_array

    # Mean Squared Error: MSE = (1 / n) * sum{i=1}^{n} (y_i - y_hat_i)^2
    mean_squared_error = float(np.mean(errors ** 2))

    # Root Mean Squared Error: RMSE = sqrt(MSE)
    return float(np.sqrt(mean_squared_error))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the coefficient of determination (R^2).

    Evaluates:
        R^2 = 1 - SS_res / SS_tot
            = 1 - sum{i=1}^{n} (y_i - y_hat_i)^2 / sum{i=1}^{n} (y_i - y_bar)^2

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values of shape ``(n_samples,)``.
    y_pred : np.ndarray
        Predicted target values of shape ``(n_samples,)``.

    Returns
    -------
    float
        Coefficient of determination ``R^2`` (1.0 for perfect predictions;
        can be negative if predictions are worse than predicting ``y_bar``).
    """
    true_array, prediction_array = _validate_target_vectors(y_true, y_pred)

    # Residual sum of squares: SS_res = sum{i=1}^{n} (y_i - y_hat_i)^2
    residuals = true_array - prediction_array
    residual_sum_of_squares = float(np.dot(residuals, residuals))

    # Total sum of squares around the mean: SS_tot = sum{i=1}^{n} (y_i - y_bar)^2
    centered_true_values = true_array - float(np.mean(true_array))
    total_sum_of_squares = float(np.dot(centered_true_values, centered_true_values))

    # Handle constant y_true (zero variance) to avoid division by zero
    if total_sum_of_squares == 0.0:
        return 1.0 if residual_sum_of_squares == 0.0 else 0.0

    # Coefficient of determination: R^2 = 1 - (SS_res / SS_tot)
    return float(1.0 - residual_sum_of_squares / total_sum_of_squares)


def sparsity(weights: np.ndarray, tolerance: float = 1e-6) -> float:
    """Compute the fraction of near-zero model coefficients.

    Evaluates:
        sparsity(w) = (1 / p) * sum{j=1}^{p} I(|w_j| <= tolerance)

    Parameters
    ----------
    weights : np.ndarray
        Model weight vector ``w`` of shape ``(n_features,)``.
    tolerance : float, default=1e-6
        Non-negative threshold at or below which ``|w_j|`` is counted as zero
        (matches ``SPARSITY_TOL`` in ``config.py``).

    Returns
    -------
    float
        Fraction of near-zero weights in ``[0.0, 1.0]``.
    """
    weights_array = np.asarray(weights, dtype=np.float64)
    tolerance_value = float(tolerance)

    if weights_array.ndim != 1:
        raise ValueError(
            f"weights must be a 1-D array, got shape {weights_array.shape}."
        )
    if weights_array.shape[0] == 0:
        raise ValueError("weights must contain at least one coefficient.")
    if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
        raise ValueError(
            f"tolerance must be a finite non-negative float, got {tolerance}."
        )

    # Indicator mask: I(|w_j| <= tolerance) for each coefficient j = 1, ..., p
    near_zero_mask = np.abs(weights_array) <= tolerance_value

    # Sparsity fraction: (number of near-zero coefficients) / p
    return float(np.mean(near_zero_mask))


if __name__ == "__main__":
    y_true_sample = np.array([3.0, -0.5, 2.0, 7.0])
    y_prediction_sample = np.array([2.5, 0.0, 2.0, 8.0])
    weights_sample = np.array([0.0, 1e-7, -1e-6, 0.42, -1.5])

    print("RMSE:", rmse(y_true_sample, y_prediction_sample))
    print("R^2:", r2(y_true_sample, y_prediction_sample))
    print("Sparsity (tolerance=1e-6):", sparsity(weights_sample, tolerance=1e-6))

