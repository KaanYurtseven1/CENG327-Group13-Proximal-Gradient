"""Part 1 – Abdullah Kasım: tests for Diabetes preprocessing, objective, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score, root_mean_squared_error

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from config import SPARSITY_TOL
from datasets.diabetes_data import load_diabetes_data
from evaluation.metrics import r2, rmse, sparsity
from evaluation.objective import objective


def test_load_diabetes_data() -> None:
    """Tests datasets/diabetes_data.py -> load_diabetes_data() contract and preprocessing."""
    prepared_dataset = load_diabetes_data()

    expected_keys = {"X_train", "X_test", "y_train", "y_test", "y_mean", "feature_names"}
    assert expected_keys.issubset(prepared_dataset.keys())

    X_train = prepared_dataset["X_train"]
    X_test = prepared_dataset["X_test"]
    y_train = prepared_dataset["y_train"]
    y_test = prepared_dataset["y_test"]
    feature_names = prepared_dataset["feature_names"]

    assert X_train.shape == (353, 10)
    assert X_test.shape == (89, 10)
    assert y_train.shape == (353,)
    assert y_test.shape == (89,)
    assert len(feature_names) == 10
    assert np.all(np.isfinite(X_train)) and np.all(np.isfinite(X_test))
    assert np.all(np.isfinite(y_train)) and np.all(np.isfinite(y_test))

    # Standardized training features must have mean 0 and standard deviation 1
    assert np.allclose(np.mean(X_train, axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.std(X_train, axis=0), 1.0, atol=1e-12)

    # Centered training targets must have mean 0
    assert np.isclose(float(np.mean(y_train)), 0.0, atol=1e-12)


def test_objective() -> None:
    """Tests evaluation/objective.py -> objective() formula and input validation."""
    prepared_dataset = load_diabetes_data()
    X_train = prepared_dataset["X_train"]
    y_train = prepared_dataset["y_train"]
    number_of_samples, number_of_features = X_train.shape

    # Zero weights: F(0) = (1 / (2n)) * ||y||_2^2
    zero_weights = np.zeros(number_of_features, dtype=np.float64)
    objective_at_zero = objective(X_train, y_train, zero_weights, 1.5)
    expected_at_zero = 0.5 * float(np.dot(y_train, y_train)) / number_of_samples
    assert np.isclose(objective_at_zero, expected_at_zero, rtol=1e-12, atol=1e-12)

    # Non-zero weights: F(w) = (1 / (2n)) * ||Xw - y||_2^2 + lambda * ||w||_1
    sample_weights = np.linspace(-1.0, 1.0, number_of_features)
    sample_regularization = 0.75
    computed_objective = objective(
        X_train, y_train, sample_weights, sample_regularization
    )
    manual_residual = X_train @ sample_weights - y_train
    expected_objective = (
        0.5 * float(np.mean(manual_residual ** 2))
        + sample_regularization * float(np.sum(np.abs(sample_weights)))
    )
    assert np.isclose(computed_objective, expected_objective, rtol=1e-12, atol=1e-12)

    # Negative regularization must raise ValueError
    raised_value_error = False
    try:
        objective(X_train, y_train, zero_weights, -0.1)
    except ValueError:
        raised_value_error = True
    assert raised_value_error


def test_rmse() -> None:
    """Tests evaluation/metrics.py -> rmse() against scikit-learn."""
    y_true_sample = np.array([150.0, 75.0, 141.0, 206.0, 135.0, 97.0])
    y_prediction_sample = np.array([145.0, 82.0, 138.0, 198.0, 140.0, 101.0])

    computed_rmse = rmse(y_true_sample, y_prediction_sample)
    expected_rmse = float(root_mean_squared_error(y_true_sample, y_prediction_sample))
    assert np.isclose(computed_rmse, expected_rmse, rtol=1e-12, atol=1e-12)


def test_r2() -> None:
    """Tests evaluation/metrics.py -> r2() against scikit-learn and constant targets."""
    y_true_sample = np.array([150.0, 75.0, 141.0, 206.0, 135.0, 97.0])
    y_prediction_sample = np.array([145.0, 82.0, 138.0, 198.0, 140.0, 101.0])

    computed_r2 = r2(y_true_sample, y_prediction_sample)
    expected_r2 = float(r2_score(y_true_sample, y_prediction_sample))
    assert np.isclose(computed_r2, expected_r2, rtol=1e-12, atol=1e-12)

    constant_targets = np.array([5.0, 5.0, 5.0, 5.0])
    assert r2(constant_targets, constant_targets) == 1.0
    assert r2(constant_targets, np.array([5.0, 5.0, 5.0, 6.0])) == 0.0


def test_sparsity() -> None:
    """Tests evaluation/metrics.py -> sparsity() at the tolerance boundary."""
    sample_weights = np.array([0.0, 1e-7, -1e-6, 1.01e-6, -2.5])
    computed_sparsity = sparsity(sample_weights, tolerance=SPARSITY_TOL)
    assert np.isclose(computed_sparsity, 3.0 / 5.0, atol=1e-12)


def test_diabetes_lasso_end_to_end() -> None:
    """Tests Diabetes data, objective, and metrics together with scikit-learn Lasso."""
    prepared_dataset = load_diabetes_data()
    X_train = prepared_dataset["X_train"]
    X_test = prepared_dataset["X_test"]
    y_train = prepared_dataset["y_train"]
    y_test = prepared_dataset["y_test"]
    train_target_mean = prepared_dataset["y_mean"]
    y_test_original = y_test + train_target_mean

    low_regularization_model = Lasso(
        alpha=0.1, fit_intercept=False, max_iter=20000, tol=1e-10
    ).fit(X_train, y_train)
    high_regularization_model = Lasso(
        alpha=20.0, fit_intercept=False, max_iter=20000, tol=1e-10
    ).fit(X_train, y_train)

    low_weights = np.asarray(low_regularization_model.coef_, dtype=np.float64)
    high_weights = np.asarray(high_regularization_model.coef_, dtype=np.float64)

    # Higher lambda must produce higher or equal sparsity
    assert sparsity(high_weights, tolerance=SPARSITY_TOL) >= sparsity(
        low_weights, tolerance=SPARSITY_TOL
    )

    # Fitted objective must be strictly lower than the zero-weight objective
    zero_weights = np.zeros(X_train.shape[1], dtype=np.float64)
    assert objective(X_train, y_train, low_weights, 0.1) < objective(
        X_train, y_train, zero_weights, 0.1
    )

    # Predictions in original target units must achieve positive R^2 and finite RMSE
    y_test_prediction_original = X_test @ low_weights + train_target_mean
    test_rmse = rmse(y_test_original, y_test_prediction_original)
    test_r2 = r2(y_test_original, y_test_prediction_original)
    assert np.isfinite(test_rmse) and test_rmse > 0.0
    assert test_r2 > 0.0


def run_diabetes_tests() -> None:
    """Run all Part 1 Diabetes, objective, and metric tests."""
    test_load_diabetes_data()
    test_objective()
    test_rmse()
    test_r2()
    test_sparsity()
    test_diabetes_lasso_end_to_end()
    print("All Diabetes, objective, and metric tests PASSED.")


if __name__ == "__main__":
    run_diabetes_tests()
