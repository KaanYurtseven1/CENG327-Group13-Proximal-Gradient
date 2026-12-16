"""Part 5 - Yusuf: Subgradient Descent implementation.

LASSO objective (no explicit intercept; targets are centered):
    F(w) = (1 / (2n)) * ||Xw - y||_2^2 + lambda * ||w||_1.

Because ||w||_1 is not differentiable at zero, one subgradient step uses
    g_k = (1 / n) * X^T (X w_k - y) + lambda * s_k,
    s_k in partial ||w_k||_1,
where s_{k,j} = sign(w_{k,j}) for w_{k,j} != 0 and s_{k,j} in [-1, 1]
at zero.  We use the canonical symmetric choice s_{k,j} = 0 at zero.

Update and step-size strategy:
    w_{k+1} = w_k - alpha_k * g_k
    alpha_k = alpha_0 / sqrt(k + 1),     alpha_0 = 2 / L
with L = lambda_max(X^T X / n) the Lipschitz constant of the smooth gradient.
Subgradient iterates are not monotone, so the returned solution is the best
iterate seen so far (including w0) and objective_history stores the running
best objective: F(w0), then the best value after each iteration.
"""

import time

import numpy as np

from algorithms.common import gradient, lipschitz_constant
from evaluation.objective import objective

_SQRT_SCHEDULES = {"sqrt", "inverse_sqrt", "sqrt_decay"}
_INV_SCHEDULES = {"inv", "inverse", "harmonic", "inverse_k"}
_CONSTANT_SCHEDULES = {"constant", "fixed"}


def l1_norm_subgradient(w, lam, zero_value=0.0):
    """Return a subgradient of ``lam * ||w||_1`` at ``w``.

    Parameters
    ----------
    w : array-like
        Coefficient vector.
    lam : float
        Non-negative regularization strength.
    zero_value : float, default 0.0
        Value used for the subgradient component at coordinates where w_j is
        exactly zero. Any value in [-1, 1] is valid; 0 is the symmetric choice.
    """
    w = np.asarray(w, dtype=float).reshape(-1)
    lam = float(lam)
    zero_value = float(zero_value)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    if not np.isfinite(zero_value) or not -1.0 <= zero_value <= 1.0:
        raise ValueError("zero_value must be finite and lie in [-1, 1]")
    sign = np.sign(w)
    sign[w == 0.0] = zero_value
    return lam * sign


def lasso_subgradient(X, y, w, lam, zero_value=0.0):
    """Return a subgradient of the full LASSO objective at ``w``.

    ``g = (1 / n) * X^T (Xw - y) + lam * s`` with ``s`` a subgradient of
    ``||w||_1`` as described in :func:`l1_norm_subgradient`.
    """
    return gradient(X, y, w) + l1_norm_subgradient(w, lam, zero_value)


def learning_rate(alpha0, iteration, schedule="sqrt"):
    """Return the step size for zero-based ``iteration``.

    Supported schedules:
      * ``"sqrt"`` (default): alpha0 / sqrt(iteration + 1)
      * ``"inv"``:            alpha0 / (iteration + 1)
      * ``"constant"``:       alpha0
    """
    alpha0 = float(alpha0)
    if not np.isfinite(alpha0) or alpha0 <= 0:
        raise ValueError("alpha0 must be finite and positive")
    if (not isinstance(iteration, (int, np.integer)) or isinstance(iteration, bool)
            or iteration < 0):
        raise ValueError("iteration must be a non-negative integer")

    name = str(schedule).lower()
    if name in _SQRT_SCHEDULES:
        return float(alpha0 / np.sqrt(iteration + 1.0))
    if name in _INV_SCHEDULES:
        return float(alpha0 / (iteration + 1.0))
    if name in _CONSTANT_SCHEDULES:
        return float(alpha0)
    raise ValueError("schedule must be 'sqrt', 'inv' or 'constant'")


def subgradient(X, y, lam, w0, max_iter, tol):
    """Solve LASSO with subgradient descent and return the shared result dict.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Centered target vector (no explicit intercept is fitted).
    lam : float
        Non-negative L1 regularization strength.
    w0 : np.ndarray, shape (n_features,)
        Initial weights. It is copied and never modified in place.
    max_iter : int
        Maximum number of subgradient steps. A common iteration budget is used
        for all three solvers; the subgradient method runs all ``max_iter``
        steps because its objective is not monotone.
    tol : float
        Non-negative tolerance accepted for the shared solver interface. It is
        validated for consistency with ISTA/FISTA, but does not trigger early
        stopping: a relative-change test is not a reliable optimality criterion
        for subgradient iterates. Pass ``max_iter=0`` to evaluate only ``w0``.

    Returns
    -------
    dict
        ``weights`` (best iterate found), ``objective_history`` (initial
        running-best objective followed by one value per iteration; monotone
        non-increasing), ``iterations`` and ``execution_time`` in seconds.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w0 = np.asarray(w0, dtype=float)

    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2-D array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be a 1-D array with one entry per row of X")
    if w0.ndim != 1 or w0.shape[0] != X.shape[1]:
        raise ValueError("w0 must be a 1-D array with one entry per feature")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")

    start = time.perf_counter()
    n_samples, n_features = X.shape
    w = np.array(w0, dtype=float, copy=True)
    initial_obj = objective(X, y, w, lam)

    if max_iter == 0:
        return {
            "weights": w,
            "objective_history": np.array([initial_obj], dtype=float),
            "iterations": 0,
            "execution_time": time.perf_counter() - start,
        }

    L = lipschitz_constant(X)

    # If X is the zero matrix, only the L1 term depends on w. The exact
    # minimizer is 0 for lam > 0, while any w is optimal for lam == 0.
    if L == 0:
        final_w = np.zeros(n_features, dtype=float) if lam > 0 else w.copy()
        final_obj = objective(X, y, final_w, lam)
        history = np.array([initial_obj] + [final_obj] * int(max_iter), dtype=float)
        return {
            "weights": final_w,
            "objective_history": history,
            "iterations": int(max_iter),
            "execution_time": time.perf_counter() - start,
        }

    alpha0 = 2.0 / L
    gram = (X.T @ X) / n_samples
    xty = (X.T @ y) / n_samples
    yty_over_n = float(y @ y) / n_samples

    def objective_from_gram(v):
        """Equivalent to objective(X, y, v, lam) using precomputed Gram data."""
        quad = float(v @ (gram @ v)) - 2.0 * float(xty @ v) + yty_over_n
        return 0.5 * quad + lam * float(np.sum(np.abs(v)))

    # Best iterate tracking: subgradient steps are not guaranteed to decrease F.
    best_w = w.copy()
    best_obj = initial_obj
    history = [initial_obj]

    for iteration in range(max_iter):
        # Gradient of the smooth term using the precomputed Gram matrix:
        # grad f(w) = (1/n) X^T (Xw - y) = (X^T X / n) w - X^T y / n.
        smooth_gradient = gram @ w - xty
        sign = np.sign(w)
        sign[w == 0.0] = 0.0
        step = learning_rate(alpha0, iteration, "sqrt")

        w = w - step * (smooth_gradient + lam * sign)
        current_obj = objective_from_gram(w)

        if current_obj < best_obj:
            best_obj = current_obj
            best_w = w.copy()
        history.append(best_obj)

    return {
        "weights": best_w,
        "objective_history": np.asarray(history, dtype=float),
        "iterations": int(max_iter),
        "execution_time": time.perf_counter() - start,
    }
