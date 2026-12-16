"""Yusuf: tests for subgradient descent and the scikit-learn reference solution."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Lasso

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from algorithms.common import gradient, lipschitz_constant
from algorithms.fista import fista
from algorithms.ista import ista
from algorithms.subgradient import (
    l1_norm_subgradient,
    lasso_subgradient,
    learning_rate,
    subgradient,
)
from evaluation.objective import objective
from evaluation.reference import (
    compare_with_reference,
    fit_reference_lasso,
    kkt_residual,
    reference_solution,
    support_jaccard,
    verify_algorithms,
)


@pytest.fixture(scope="module")
def problem():
    """Deterministic, well-conditioned synthetic LASSO problem."""
    rng = np.random.default_rng(42)
    n_samples, n_features = 120, 6
    X = rng.standard_normal((n_samples, n_features))
    X -= X.mean(axis=0)
    X /= X.std(axis=0)
    w_true = np.array([2.0, 0.0, 0.0, -1.5, 0.0, 0.8])
    y = X @ w_true + 0.3 * rng.standard_normal(n_samples)
    y -= y.mean()
    lam_max = np.max(np.abs(X.T @ y)) / n_samples
    lam = 0.1 * lam_max
    w0 = np.zeros(n_features)
    return {
        "X": X,
        "y": y,
        "lam": lam,
        "lam_max": lam_max,
        "w0": w0,
        "w_true": w_true,
        "L": lipschitz_constant(X),
        "ref": reference_solution(X, y, lam),
    }


# ---------------------------------------------------------------------------
# Subgradient helpers and learning-rate schedules
# ---------------------------------------------------------------------------
def test_l1_norm_subgradient_uses_sign_and_zero_at_zero():
    w = np.array([2.0, 0.0, -3.0, 0.0])
    np.testing.assert_allclose(l1_norm_subgradient(w, 0.5), [0.5, 0.0, -0.5, 0.0])


def test_l1_norm_subgradient_allows_other_zero_values():
    w = np.array([1.0, 0.0, -1.0])
    np.testing.assert_allclose(
        l1_norm_subgradient(w, 2.0, zero_value=0.25), [2.0, 0.5, -2.0]
    )


def test_l1_norm_subgradient_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        l1_norm_subgradient(np.array([1.0]), -1.0)
    with pytest.raises(ValueError):
        l1_norm_subgradient(np.array([0.0]), 1.0, zero_value=1.5)
    with pytest.raises(ValueError):
        l1_norm_subgradient(np.array([0.0]), 1.0, zero_value=np.nan)


def test_lasso_subgradient_matches_definition(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    w = np.array([0.5, 0.0, -0.2, 1.0, 0.0, 0.1])
    expected = gradient(X, y, w) + lam * np.sign(w)
    np.testing.assert_allclose(lasso_subgradient(X, y, w, lam), expected)
    np.testing.assert_allclose(
        lasso_subgradient(X, y, w, lam),
        gradient(X, y, w) + l1_norm_subgradient(w, lam),
    )


def test_subgradient_inequality_for_l1_norm():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.normal(size=8)
        w[rng.random(8) < 0.3] = 0.0
        g = l1_norm_subgradient(w, 1.0)
        v = rng.normal(size=8)
        assert np.sum(np.abs(v)) >= np.sum(np.abs(w)) + g @ (v - w) - 1e-12


def test_learning_rate_schedules():
    alpha0 = 2.4
    assert learning_rate(alpha0, 0, "sqrt") == pytest.approx(alpha0)
    assert learning_rate(alpha0, 3, "sqrt") == pytest.approx(alpha0 / 2.0)
    assert learning_rate(alpha0, 8, "sqrt") == pytest.approx(alpha0 / 3.0)

    assert learning_rate(alpha0, 0, "inv") == pytest.approx(alpha0)
    assert learning_rate(alpha0, 3, "inv") == pytest.approx(alpha0 / 4.0)
    assert learning_rate(alpha0, 99, "inv") == pytest.approx(alpha0 / 100.0)
    assert learning_rate(alpha0, 50, "constant") == pytest.approx(alpha0)

    assert learning_rate(alpha0, 3, "inverse_sqrt") == pytest.approx(alpha0 / 2.0)
    assert learning_rate(alpha0, 3, "harmonic") == pytest.approx(alpha0 / 4.0)


def test_learning_rate_is_positive_and_decreasing():
    sqrt_rates = [learning_rate(1.0, k, "sqrt") for k in range(100)]
    inv_rates = [learning_rate(1.0, k, "inv") for k in range(100)]
    assert all(rate > 0.0 for rate in sqrt_rates + inv_rates)
    assert all(a >= b for a, b in zip(sqrt_rates, sqrt_rates[1:]))
    assert all(a > b for a, b in zip(inv_rates, inv_rates[1:]))


@pytest.mark.parametrize(
    "args",
    [
        (1.0, 0, "unknown"),
        (0.0, 0, "sqrt"),
        (-1.0, 0, "sqrt"),
        (1.0, -1, "sqrt"),
        (1.0, 1.5, "sqrt"),
    ],
)
def test_learning_rate_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        learning_rate(*args)


# ---------------------------------------------------------------------------
# Subgradient solver contract and behaviour
# ---------------------------------------------------------------------------
def test_subgradient_result_contract_and_w0_unchanged(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    w0 = np.ones(X.shape[1])
    result = subgradient(X, y, lam, w0, 300, 1e-8)

    assert set(result) >= {
        "weights", "objective_history", "iterations", "execution_time"
    }
    assert result["weights"].shape == w0.shape
    assert np.isfinite(result["weights"]).all()
    # The subgradient method runs the common iteration budget.
    assert result["iterations"] == 300
    assert len(result["objective_history"]) == result["iterations"] + 1
    assert result["execution_time"] >= 0.0
    assert result["objective_history"][0] == pytest.approx(
        objective(X, y, w0, lam)
    )
    assert result["objective_history"][-1] == pytest.approx(
        objective(X, y, result["weights"], lam), rel=1e-10, abs=1e-10
    )
    # w0 must not be modified in place.
    np.testing.assert_array_equal(w0, np.ones(X.shape[1]))


def test_subgradient_history_is_running_best_and_monotone(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    w0 = problem["w0"]
    result = subgradient(X, y, lam, w0, 1000, 0.0)
    history = result["objective_history"]
    assert np.all(np.diff(history) <= 1e-12)
    assert history[-1] <= objective(X, y, w0, lam) + 1e-12
    assert history[-1] == pytest.approx(
        objective(X, y, result["weights"], lam), rel=1e-10, abs=1e-10
    )


def test_subgradient_improves_over_initial_point(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    initial_obj = objective(X, y, problem["w0"], lam)
    result = subgradient(X, y, lam, problem["w0"], 2000, 1e-8)
    assert objective(X, y, result["weights"], lam) < initial_obj - 1.0


def test_subgradient_zero_max_iterations(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    w0 = np.ones(X.shape[1])
    result = subgradient(X, y, lam, w0, 0, 1e-6)
    assert result["iterations"] == 0
    assert len(result["objective_history"]) == 1
    np.testing.assert_array_equal(result["weights"], w0)
    assert result["objective_history"][0] == pytest.approx(
        objective(X, y, w0, lam)
    )


@pytest.mark.parametrize("lam", [0.0, 0.1])
def test_subgradient_zero_matrix(lam):
    w0 = np.array([2.0, -3.0])
    result = subgradient(np.zeros((4, 2)), np.ones(4), lam, w0, 10, 1e-8)
    expected = np.zeros(2) if lam > 0 else w0
    np.testing.assert_array_equal(result["weights"], expected)
    assert result["iterations"] == 10
    assert len(result["objective_history"]) == 11
    assert result["objective_history"][-1] == pytest.approx(
        objective(np.zeros((4, 2)), np.ones(4), expected, lam)
    )


def test_subgradient_large_lambda_gives_zero_weights(problem):
    X, y, lam_max = problem["X"], problem["y"], problem["lam_max"]
    result = subgradient(
        X, y, 1.01 * lam_max, np.zeros(X.shape[1]), 300, 1e-8
    )
    np.testing.assert_array_equal(result["weights"], np.zeros(X.shape[1]))
    assert result["objective_history"][-1] == pytest.approx(
        objective(X, y, np.zeros(X.shape[1]), 1.01 * lam_max)
    )


@pytest.mark.parametrize(
    "lam,max_iter,tol",
    [(-1.0, 10, 0.0), (0.1, -1, 0.0), (0.1, 10, -1.0),
     (np.nan, 10, 0.0), (0.1, 10, np.inf)],
)
def test_subgradient_invalid_parameters(problem, lam, max_iter, tol):
    X, y = problem["X"], problem["y"]
    with pytest.raises(ValueError):
        subgradient(X, y, lam, np.zeros(X.shape[1]), max_iter, tol)


def test_subgradient_invalid_matrix_and_weight_shapes(problem):
    X, y, lam = problem["X"], problem["y"], problem["lam"]
    with pytest.raises(ValueError):
        subgradient(X[:, :2], np.ones(3), lam, np.zeros(2), 10, 0.0)
    with pytest.raises(ValueError):
        subgradient(X, y, lam, np.zeros(X.shape[1] - 1), 10, 0.0)


def test_subgradient_matches_reference_on_small_problem(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    result = subgradient(X, y, lam, problem["w0"], 10000, 1e-12)
    comparison = compare_with_reference(
        result["weights"], X, y, lam, reference=ref
    )

    assert comparison["abs_objective_gap"] < 5e-3
    assert comparison["coef_l2_error"] < 5e-3
    assert result["objective_history"][-1] == pytest.approx(
        ref["objective"], abs=5e-3
    )


# ---------------------------------------------------------------------------
# Scikit-learn reference solution and optimality diagnostics
# ---------------------------------------------------------------------------
def test_reference_solution_contract_and_accuracy(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    assert set(ref) >= {
        "weights", "objective", "kkt_residual", "dual_gap", "iterations",
        "converged", "alpha", "intercept", "execution_time",
    }
    assert ref["converged"] is True
    assert ref["weights"].shape == (X.shape[1],)
    assert ref["kkt_residual"] < 1e-8
    assert ref["dual_gap"] < 1e-8
    assert ref["intercept"] == 0.0
    assert ref["alpha"] == pytest.approx(lam)
    assert ref["objective"] == pytest.approx(
        objective(X, y, ref["weights"], lam)
    )
    assert ref["execution_time"] >= 0.0


def test_fit_reference_lasso_matches_reference_solution(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    model = fit_reference_lasso(X, y, lam)
    assert isinstance(model, Lasso)
    assert model.fit_intercept is False
    assert model.alpha == pytest.approx(lam)
    assert model.intercept_ == 0.0
    np.testing.assert_allclose(model.coef_, ref["weights"], atol=1e-10)


def test_reference_solution_matches_sklearn_lasso(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    model = Lasso(
        alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100000
    ).fit(X, y)
    np.testing.assert_allclose(ref["weights"], model.coef_, atol=1e-8)


def test_reference_large_lambda_gives_zero_weights(problem):
    X, y, lam_max = problem["X"], problem["y"], problem["lam_max"]
    ref = reference_solution(X, y, 2.0 * lam_max)
    np.testing.assert_allclose(ref["weights"], 0.0, atol=1e-12)
    assert ref["kkt_residual"] < 1e-10
    assert support_jaccard(ref["weights"], ref["weights"]) == 1.0


def test_reference_zero_lambda_reduces_to_least_squares(problem):
    X, y = problem["X"], problem["y"]
    ref = reference_solution(X, y, 0.0)
    w_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(ref["weights"], w_ls, atol=1e-10)
    assert ref["kkt_residual"] < 1e-8
    assert ref["alpha"] == 0.0


@pytest.mark.parametrize(
    "lam,tol,max_iter",
    [(-0.1, 1e-12, 100), (0.1, -1.0, 100), (0.1, 1e-12, 0),
     (np.nan, 1e-12, 100)],
)
def test_reference_invalid_parameters(problem, lam, tol, max_iter):
    X, y = problem["X"], problem["y"]
    with pytest.raises(ValueError):
        fit_reference_lasso(X, y, lam, tol=tol, max_iter=max_iter)
    with pytest.raises(ValueError):
        reference_solution(X, y, lam, tol=tol, max_iter=max_iter)


def test_kkt_residual_small_at_reference_and_large_elsewhere(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    assert kkt_residual(X, y, ref["weights"], lam) < 1e-8
    assert lam < problem["lam_max"]
    assert kkt_residual(X, y, np.zeros(X.shape[1]), lam) > 1e-3


def test_compare_with_reference_accepts_dict_and_array(problem):
    X, y, lam, ref = (
        problem["X"], problem["y"], problem["lam"], problem["ref"]
    )
    from_array = compare_with_reference(
        ref["weights"], X, y, lam, reference=ref["weights"]
    )
    from_dict = compare_with_reference(
        ref["weights"], X, y, lam, reference=ref
    )
    for key in (
        "objective", "reference_objective", "objective_gap",
        "abs_objective_gap", "kkt_residual", "reference_kkt_residual",
        "coef_l2_error", "coef_linf_error", "support_jaccard",
        "nnz", "reference_nnz",
    ):
        assert key in from_array and key in from_dict
        assert from_array[key] == pytest.approx(from_dict[key])
    assert from_array["abs_objective_gap"] == pytest.approx(0.0, abs=1e-12)
    assert from_array["coef_l2_error"] == pytest.approx(0.0, abs=1e-12)
    assert from_array["support_jaccard"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Accuracy of all three algorithms against the shared reference
# ---------------------------------------------------------------------------
def test_all_three_algorithms_agree_with_reference(problem):
    X, y, lam, w0, ref = (
        problem["X"], problem["y"], problem["lam"], problem["w0"], problem["ref"]
    )
    res_ista = ista(X, y, lam, w0, 10000, 1e-12)
    res_fista = fista(X, y, lam, w0, 10000, 1e-12)
    res_sub = subgradient(X, y, lam, w0, 10000, 1e-12)

    reference, comparison = verify_algorithms(
        {
            "ISTA": res_ista,
            "FISTA": res_fista,
            "Subgradient Descent": res_sub,
        },
        X,
        y,
        lam,
        reference=ref,
    )
    assert reference is ref

    # ISTA and FISTA converge to the reference solution to high accuracy.
    for name in ("ISTA", "FISTA"):
        assert comparison[name]["abs_objective_gap"] < 1e-4
        assert comparison[name]["coef_l2_error"] < 1e-2
        assert comparison[name]["support_jaccard"] == pytest.approx(1.0)

    # Subgradient descent is accurate in objective and coefficients at a
    # finite budget, but it leaves tiny non-zero coordinates on inactive
    # features, so its support is not expected to match exactly.
    sub = comparison["Subgradient Descent"]
    assert sub["abs_objective_gap"] < 5e-3
    assert sub["coef_l2_error"] < 5e-3
    assert res_sub["objective_history"][-1] == pytest.approx(
        sub["objective"], rel=1e-10, abs=1e-10
    )


def test_fista_is_at_least_as_accurate_as_ista_at_equal_budget(problem):
    X, y, lam, w0, ref = (
        problem["X"], problem["y"], problem["lam"], problem["w0"], problem["ref"]
    )
    budget = 300
    res_ista = ista(X, y, lam, w0, budget, 0.0)
    res_fista = fista(X, y, lam, w0, budget, 0.0)
    assert res_ista["iterations"] == res_fista["iterations"] == budget
    c_ista = compare_with_reference(res_ista["weights"], X, y, lam, reference=ref)
    c_fista = compare_with_reference(res_fista["weights"], X, y, lam, reference=ref)
    assert c_fista["objective_gap"] <= c_ista["objective_gap"] + 1e-12
