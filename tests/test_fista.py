"""Büşra: tests for FISTA and its acceleration."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Lasso

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from algorithms.common import gradient, lipschitz_constant, soft_threshold
from algorithms.fista import fista
from algorithms.ista import ista
from evaluation.objective import objective


def make_problem():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((80, 8))
    X -= X.mean(axis=0)
    y = X @ np.array([3., -2., 1.5, 0., 0., 0., 0., 0.])
    return X, y


def test_result_contract_and_input_unchanged():
    X, y = make_problem()
    w0 = np.ones(X.shape[1])
    result = fista(X, y, 0.1, w0, 100, 1e-8)
    assert set(result) >= {"weights", "objective_history", "iterations", "execution_time"}
    assert result["weights"].shape == w0.shape
    assert 0 < result["iterations"] <= 100
    assert len(result["objective_history"]) == result["iterations"] + 1
    assert result["execution_time"] >= 0
    assert np.isfinite(result["objective_history"]).all()
    assert result["objective_history"][0] == pytest.approx(objective(X, y, w0, 0.1))
    assert result["objective_history"][-1] == pytest.approx(objective(X, y, result["weights"], 0.1))
    np.testing.assert_array_equal(w0, np.ones(X.shape[1]))


def test_matches_sklearn_lasso():
    X, y = make_problem()
    result = fista(X, y, 0.1, np.zeros(X.shape[1]), 5000, 1e-12)
    ref = Lasso(alpha=0.1, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y)
    np.testing.assert_allclose(result["weights"], ref.coef_, atol=1e-6)
    assert objective(X, y, result["weights"], 0.1) == pytest.approx(objective(X, y, ref.coef_, 0.1), abs=1e-8)


def test_acceleration_third_iteration():
    X, y = make_problem()
    w0 = np.zeros(X.shape[1])
    step = 1 / lipschitz_constant(X)
    def prox(z):
        return soft_threshold(z - step * gradient(X, y, z), 0.1 * step)
    w1 = prox(w0)
    w2 = prox(w1)
    t1 = (1 + np.sqrt(5)) / 2
    t2 = (1 + np.sqrt(1 + 4 * t1 ** 2)) / 2
    w3 = prox(w2 + (t1 - 1) / t2 * (w2 - w1))
    np.testing.assert_allclose(fista(X, y, 0.1, w0, 3, 0)["weights"], w3)
    assert not np.allclose(w3, ista(X, y, 0.1, w0, 3, 0)["weights"])


def test_large_lambda_and_sparsity():
    X, y = make_problem()
    w0 = np.zeros(X.shape[1])
    lam_max = np.max(np.abs(X.T @ y)) / len(y)
    np.testing.assert_array_equal(fista(X, y, 1.01 * lam_max, w0, 100, 1e-8)["weights"], w0)
    w = fista(X, y, 0.3, w0, 1000, 1e-10)["weights"]
    assert np.all(w[3:] == 0)
    assert np.all(w[:3] != 0)


def test_zero_iterations():
    X, y = make_problem()
    w0 = np.ones(X.shape[1])
    result = fista(X, y, 0.1, w0, 0, 1e-6)
    assert result["iterations"] == 0
    assert len(result["objective_history"]) == 1
    np.testing.assert_array_equal(result["weights"], w0)


@pytest.mark.parametrize("lam", [0.0, 0.1])
def test_zero_matrix(lam):
    w0 = np.array([2., -3.])
    result = fista(np.zeros((4, 2)), np.ones(4), lam, w0, 10, 1e-8)
    np.testing.assert_array_equal(result["weights"], np.zeros(2) if lam else w0)


@pytest.mark.parametrize("lam,max_iter,tol", [(-1, 10, 0), (0.1, -1, 0), (0.1, 10, -1)])
def test_invalid_parameters(lam, max_iter, tol):
    X, y = make_problem()
    with pytest.raises(ValueError):
        fista(X, y, lam, np.zeros(X.shape[1]), max_iter, tol)
