"""Part 4 – Büşra: FISTA implementation. """

import time

import numpy as np

from algorithms.common import gradient, lipschitz_constant, soft_threshold
from evaluation.objective import objective


def fista(X, y, lam, w0, max_iter, tol):
    """Solve LASSO using FISTA with step size 1/L and Nesterov momentum.

    Use the same relative weight-change stopping rule as ISTA.
    A zero tolerance disables early stopping.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")

    start = time.perf_counter()
    w = np.array(w0, dtype=float, copy=True)
    z = w.copy()
    t = 1.0
    objective_history = [objective(X, y, w, lam)]
    iterations = 0
    L = lipschitz_constant(X)
    step = 1.0 / L if L > 0 else 1.0

    for _ in range(max_iter):
        w_old = w
        # Proximal gradient update at the extrapolated point.
        if L == 0:
            # With X = 0, only the L1 penalty depends on w.
            w = np.zeros_like(w) if lam > 0 else w.copy()
        else:
            w = soft_threshold(z - step * gradient(X, y, z), lam * step)

        # Nesterov acceleration for the next iteration.
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t ** 2)) / 2.0
        z = w + ((t - 1.0) / t_new) * (w - w_old)
        t = t_new

        iterations += 1
        objective_history.append(objective(X, y, w, lam))
        change = np.linalg.norm(w - w_old) / max(1.0, np.linalg.norm(w_old))
        if change < tol:
            break

    return {
        "weights": w,
        "objective_history": np.array(objective_history),
        "iterations": iterations,
        "execution_time": time.perf_counter() - start,
    }
