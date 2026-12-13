"""Salih: ISTA and shared-helper tests."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Lasso

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from algorithms.common import gradient, lipschitz_constant, soft_threshold
from algorithms.ista import ista
from evaluation.objective import objective


def make_problem(n=60, p=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    w_true = np.zeros(p)
    w_true[:3] = [3.0, -2.0, 1.5]
    y = X @ w_true + 0.1 * rng.standard_normal(n)
    return X, y - y.mean()


# ---------- soft_threshold ----------

def test_soft_threshold_known_values():
    z = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    expected = np.array([-2.0, 0.0, 0.0, 0.0, 2.0])
    np.testing.assert_allclose(soft_threshold(z, 1.0), expected)


def test_soft_threshold_zero_threshold_is_identity():
    z = np.array([-1.2, 0.0, 4.5])
    np.testing.assert_allclose(soft_threshold(z, 0.0), z)


def test_soft_threshold_negative_threshold_raises():
    with pytest.raises(ValueError):
        soft_threshold(np.array([1.0]), -0.1)


# ---------- gradient ----------

def test_gradient_matches_formula_and_finite_differences():
    X, y = make_problem()
    w = np.linspace(-1, 1, X.shape[1])
    g = gradient(X, y, w)
    np.testing.assert_allclose(g, X.T @ (X @ w - y) / len(y))

    def smooth(v):
        return 0.5 * np.sum((X @ v - y) ** 2) / len(y)

    eps = 1e-6
    numeric = np.array([
        (smooth(w + eps * e) - smooth(w - eps * e)) / (2 * eps)
        for e in np.eye(len(w))
    ])
    np.testing.assert_allclose(g, numeric, rtol=1e-5, atol=1e-7)


def test_gradient_is_zero_at_least_squares_solution():
    X, y = make_problem()
    w_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(gradient(X, y, w_ls), 0.0, atol=1e-10)


# ---------- lipschitz_constant ----------

def test_lipschitz_constant_equals_largest_eigenvalue():
    X, _ = make_problem()
    expected = np.max(np.linalg.eigvalsh(X.T @ X / X.shape[0]))
    assert lipschitz_constant(X) == pytest.approx(expected)


def test_lipschitz_bound_holds():
    X, y = make_problem()
    L = lipschitz_constant(X)
    rng = np.random.default_rng(1)
    for _ in range(10):
        a, b = rng.standard_normal((2, X.shape[1]))
        lhs = np.linalg.norm(gradient(X, y, a) - gradient(X, y, b))
        assert lhs <= L * np.linalg.norm(a - b) + 1e-12


# ---------- ista ----------

def test_ista_result_contract():
    X, y = make_problem()
    w0 = np.zeros(X.shape[1])
    result = ista(X, y, 0.1, w0, 500, 1e-8)
    assert set(result) >= {"weights", "objective_history", "iterations", "execution_time"}
    assert result["weights"].shape == w0.shape
    assert len(result["objective_history"]) == result["iterations"] + 1
    assert 0 < result["iterations"] <= 500
    assert result["execution_time"] >= 0
    assert result["objective_history"][-1] == pytest.approx(
        objective(X, y, result["weights"], 0.1))


def test_ista_does_not_modify_w0():
    X, y = make_problem()
    w0 = np.ones(X.shape[1])
    ista(X, y, 0.1, w0, 50, 1e-8)
    np.testing.assert_array_equal(w0, np.ones(X.shape[1]))


def test_ista_objective_is_monotone():
    X, y = make_problem()
    history = ista(X, y, 0.1, np.zeros(X.shape[1]), 300, 0)["objective_history"]
    assert np.all(np.diff(history) <= 1e-12)


def test_ista_matches_sklearn_lasso():
    X, y = make_problem()
    lam = 0.1
    result = ista(X, y, lam, np.zeros(X.shape[1]), 20000, 1e-12)
    ref = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y)
    np.testing.assert_allclose(result["weights"], ref.coef_, atol=1e-5)
    assert objective(X, y, result["weights"], lam) == pytest.approx(
        objective(X, y, ref.coef_, lam), abs=1e-8)


def test_ista_large_lambda_gives_zero_weights():
    X, y = make_problem()
    lam_max = np.max(np.abs(X.T @ y)) / len(y)
    result = ista(X, y, 1.01 * lam_max, np.zeros(X.shape[1]), 100, 1e-10)
    np.testing.assert_array_equal(result["weights"], 0.0)


def test_ista_produces_sparse_solution():
    X, y = make_problem()
    w = ista(X, y, 0.3, np.zeros(X.shape[1]), 5000, 1e-10)["weights"]
    assert np.all(w[3:] == 0.0)
    assert np.all(w[:3] != 0.0)


def test_ista_zero_max_iter():
    X, y = make_problem()
    result = ista(X, y, 0.1, np.zeros(X.shape[1]), 0, 1e-6)
    assert result["iterations"] == 0
    assert len(result["objective_history"]) == 1
