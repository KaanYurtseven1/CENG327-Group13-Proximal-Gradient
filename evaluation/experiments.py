"""Run the same LASSO problem with all three solvers on each dataset."""
import numpy as np
import pandas as pd

from algorithms.ista import ista
from algorithms.fista import fista
from algorithms.subgradient import subgradient
from datasets.diabetes_data import load_diabetes_data
from datasets.housing_data import load_housing_data
from evaluation.metrics import rmse, r2, sparsity
from evaluation.objective import objective
from evaluation.reference import reference_solution
from config import MAX_ITER, TOL, SPARSITY_TOL, RANDOM_STATE


def select_lambda(X, y, ratio=0.05):
    """Fixed fraction of lambda_max, computed using training data only."""
    if not 0 < ratio < 1:
        raise ValueError("lambda ratio must be between 0 and 1")
    lam_max = np.max(np.abs(X.T @ y)) / len(y)
    if lam_max <= 0:
        raise ValueError("lambda_max is zero; inspect the training data.")
    return float(ratio * lam_max)


def reference_weights(result):
    """Accept a reference weight vector, a weights dict, or a fitted Lasso."""
    if isinstance(result, dict):
        result = result["weights"]
    elif hasattr(result, "coef_"):
        result = result.coef_
    return np.asarray(result, dtype=float)


def add_target_noise(y, noise_level, seed=RANDOM_STATE):
    """Add zero-mean Gaussian noise with scale noise_level * std(y).

    Use the same random draws for each noise level so only the scale changes.
    Preserve the target centering and never modify the input array.
    """
    y = np.asarray(y, dtype=float)
    if not np.isfinite(noise_level) or noise_level < 0:
        raise ValueError("Noise levels must be finite and non-negative.")
    if noise_level == 0:
        return y.copy()
    noise = np.random.default_rng(seed).standard_normal(y.shape)
    noise -= noise.mean()
    return y + noise_level * y.std() * noise


def run_experiments(lambda_ratio=0.05, max_iter=MAX_ITER, tol=TOL,
                    noise_levels=(0.0, 0.1, 0.3), noise_seed=RANDOM_STATE):
    noise_levels = tuple(float(level) for level in noise_levels)
    if (not noise_levels or len(set(noise_levels)) != len(noise_levels)
            or any(not np.isfinite(level) or level < 0 for level in noise_levels)):
        raise ValueError("Provide distinct, finite, non-negative noise levels.")
    loaders = {"Diabetes": load_diabetes_data,
               "California Housing": load_housing_data}
    solvers = {"ISTA": ista, "FISTA": fista,
               "Subgradient Descent": subgradient}
    rows, histories, coefficients = [], {}, {}
    for dataset_index, (dataset_name, loader) in enumerate(loaders.items()):
        data = loader()
        X, y_clean = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]
        y_mean = data["y_mean"]
        lam = select_lambda(X, y_clean, lambda_ratio)
        # Keep lambda fixed across noise levels to isolate the effect of noise.
        for noise_level in noise_levels:
            y = add_target_noise(y_clean, noise_level, noise_seed + dataset_index)
            w_ref = reference_weights(reference_solution(X, y, lam))
            if w_ref.shape != (X.shape[1],) or not np.isfinite(w_ref).all():
                raise ValueError("Invalid reference weights")
            f_ref = float(objective(X, y, w_ref, lam))

            for method, solver in solvers.items():
                w0 = np.zeros(X.shape[1])
                result = solver(X, y, lam, w0, max_iter, tol)
                w = np.asarray(result["weights"], dtype=float)
                history = np.asarray(result["objective_history"], dtype=float)
                iterations = int(result["iterations"])
                runtime = float(result["execution_time"])
                if w.shape != w0.shape or not np.isfinite(w).all():
                    raise ValueError(f"Invalid weights from {method}")
                if history.shape != (iterations + 1,) or not np.isfinite(history).all():
                    raise ValueError(f"Invalid objective history from {method}")
                if not 0 <= iterations <= max_iter or not np.isfinite(runtime) or runtime < 0:
                    raise ValueError(f"Invalid iteration count or runtime from {method}")
                f_final = float(objective(X, y, w, lam))
                if not np.isclose(history[-1], f_final, rtol=1e-6, atol=1e-8):
                    raise ValueError(f"Final objective does not match history for {method}")

                y_true = y_test + y_mean
                y_pred = X_test @ w + y_mean
                key = (dataset_name, noise_level, method)
                rows.append({
                    "dataset": dataset_name, "noise_level": noise_level,
                    "noise_seed": noise_seed + dataset_index, "algorithm": method,
                    "lambda": lam, "lambda_ratio": lambda_ratio,
                    "max_iter": max_iter, "tol": tol,
                    "objective": f_final, "reference_objective": f_ref,
                    "objective_gap": f_final - f_ref,
                    "test_rmse": float(rmse(y_true, y_pred)),
                    "r2": float(r2(y_true, y_pred)),
                    "runtime_seconds": runtime, "iterations": iterations,
                    "sparsity": float(sparsity(w, SPARSITY_TOL)),
                })
                histories[key] = history
                coefficients[key] = pd.Series(w, index=data["feature_names"])
    return {"summary": pd.DataFrame(rows), "histories": histories,
            "coefficients": coefficients}
