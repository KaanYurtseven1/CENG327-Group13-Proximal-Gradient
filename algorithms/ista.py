"""Part 3 – Salih: ISTA implementation."""

import time

import numpy as np

from algorithms.common import gradient, lipschitz_constant, soft_threshold
from evaluation.objective import objective


def ista(X, y, lam, w0, max_iter, tol):
    """Solve LASSO; return the shared result dictionary.

    ISTA (proximal gradient) update with fixed step size 1 / L:
        w_{k+1} = S_{lam / L}( w_k - (1 / L) * grad f(w_k) )

    Stops when ||w_{k+1} - w_k|| / max(1, ||w_k||) < tol or after max_iter.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")

    start = time.perf_counter()

    w = np.array(w0, dtype=float, copy=True)  # do not modify w0 in place
    L = lipschitz_constant(X)
    if L == 0:  # X is all zeros: gradient is zero, so w = S(w0) is optimal
        L = 1.0
    step = 1.0 / L

    objective_history = [objective(X, y, w, lam)]
    iterations = 0

    for _ in range(max_iter):
        w_old = w
        w = soft_threshold(w_old - step * gradient(X, y, w_old), lam * step)
        iterations += 1
        objective_history.append(objective(X, y, w, lam))

        change = np.linalg.norm(w - w_old) / max(1.0, np.linalg.norm(w_old))
        if change < tol:
            break

    execution_time = time.perf_counter() - start

    return {
        "weights": w,
        "objective_history": np.array(objective_history),
        "iterations": iterations,
        "execution_time": execution_time,
    }
