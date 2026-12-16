"""Part 5 - Yusuf: high-accuracy scikit-learn reference solution.

scikit-learn's ``Lasso`` minimizes the same objective used in this project
when fitted with ``alpha=lam`` and ``fit_intercept=False`` on the centered
target:

    (1 / (2n)) * ||Xw - y||_2^2 + lam * ||w||_1.

The reference is also checked with the LASSO KKT conditions, which give an
independent optimality certificate for the returned weights.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

from algorithms.common import gradient
from evaluation.objective import objective


def _validate_reference_inputs(X, y, lam, tol=1e-12, max_iter=200000):
    """Validate common inputs for the reference solver helpers."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2-D array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be a 1-D array with one entry per row of X")
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    return X, y, lam


def fit_reference_lasso(X, y, lam, tol=1e-12, max_iter=200000):
    """Fit and return scikit-learn's ``Lasso`` with a tight tolerance.

    The model has no intercept because targets are already centered and the
    shared objective does not penalize an intercept.
    """
    X, y, lam = _validate_reference_inputs(X, y, lam, tol=tol, max_iter=max_iter)
    model = Lasso(
        alpha=lam,
        fit_intercept=False,
        tol=float(tol),
        max_iter=int(max_iter),
        selection="cyclic",
    )
    model.fit(X, y)
    return model


def kkt_residual(X, y, w, lam, active_tol=1e-8):
    """Return the maximum KKT optimality violation of ``w`` for LASSO.

    With ``g = (1/n) X^T (Xw - y)``, a LASSO minimizer satisfies
        |g_j + lam * sign(w_j)| = 0   for w_j != 0,
        |g_j| <= lam                  for w_j == 0.
    Coordinates with ``|w_j| <= active_tol`` are treated as zero. The value is
    in objective-gradient units, so zero means an exact optimum.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1)
    lam = float(lam)
    active_tol = float(active_tol)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    if not np.isfinite(active_tol) or active_tol < 0:
        raise ValueError("active_tol must be finite and non-negative")
    if X.shape[1] != w.shape[0]:
        raise ValueError("X and w have incompatible dimensions")

    g = gradient(X, y, w)
    active = np.abs(w) > active_tol
    violation = np.where(
        active,
        np.abs(g + lam * np.sign(w)),
        np.maximum(np.abs(g) - lam, 0.0),
    )
    return float(np.max(violation)) if violation.size else 0.0


def support_jaccard(w, w_ref, active_tol=1e-8):
    """Jaccard similarity of the supports (nonzero patterns) of two vectors.

    Returns 1.0 when both supports are empty.
    """
    a = np.abs(np.asarray(w, dtype=float).reshape(-1)) > float(active_tol)
    b = np.abs(np.asarray(w_ref, dtype=float).reshape(-1)) > float(active_tol)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b)) / union


def reference_solution(X, y, lam, tol=1e-12, max_iter=200000):
    """Compute the high-accuracy scikit-learn reference LASSO solution.

    Returns
    -------
    dict
        Contains ``weights`` (the shared interface key expected by
        ``evaluation.experiments.reference_weights``), ``objective``,
        ``kkt_residual``, ``dual_gap``, ``iterations``, ``converged``,
        ``alpha``, ``intercept`` and ``execution_time``.

    Notes
    -----
    For ``lam == 0`` the LASSO reduces to ordinary least squares, so the
    minimum-norm least-squares solution from ``numpy.linalg.lstsq`` is used.
    For ``lam > 0`` scikit-learn's cyclic coordinate-descent ``Lasso`` is fit
    with ``tol=1e-12`` and up to 200,000 iterations.
    """
    X, y, lam = _validate_reference_inputs(X, y, lam, tol=tol, max_iter=max_iter)
    start = time.perf_counter()

    if lam == 0.0:
        weights = np.asarray(np.linalg.lstsq(X, y, rcond=None)[0], dtype=float)
        iterations = 0
        dual_gap = 0.0
        converged = True
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = fit_reference_lasso(X, y, lam, tol=tol, max_iter=max_iter)
        weights = np.asarray(model.coef_, dtype=float).copy()
        iterations = int(np.asarray(model.n_iter_).reshape(-1)[0])
        dual_gap = float(getattr(model, "dual_gap_", np.nan))
        converged = not any(
            issubclass(item.category, ConvergenceWarning) for item in caught
        )

    weights = weights.reshape(-1)
    final_objective = objective(X, y, weights, lam)
    kkt = kkt_residual(X, y, weights, lam)
    execution_time = time.perf_counter() - start

    return {
        "weights": weights,
        "objective": final_objective,
        "kkt_residual": kkt,
        "dual_gap": dual_gap,
        "iterations": iterations,
        "converged": bool(converged),
        "alpha": lam,
        "intercept": 0.0,
        "execution_time": execution_time,
    }


def _extract_weights(value):
    """Accept a weight vector, solver result dict, or reference result dict."""
    if isinstance(value, Mapping):
        if "weights" in value:
            value = value["weights"]
        elif "w" in value:
            value = value["w"]
    elif isinstance(value, tuple) and value:
        value = value[0]
    return np.asarray(value, dtype=float).reshape(-1)


def compare_with_reference(w, X, y, lam, reference=None, active_tol=1e-8):
    """Compare candidate weights ``w`` against the scikit-learn reference.

    If ``reference`` is omitted, :func:`reference_solution` is computed.
    Returns objective gap, KKT residuals, L2/L-infinity coefficient errors,
    support Jaccard similarity and nonzero counts.
    """
    if reference is None:
        reference = reference_solution(X, y, lam)

    if isinstance(reference, Mapping):
        w_ref = _extract_weights(reference)
        ref_obj = float(reference.get("objective", objective(X, y, w_ref, lam)))
    else:
        w_ref = _extract_weights(reference)
        ref_obj = float(objective(X, y, w_ref, lam))

    w = np.asarray(w, dtype=float).reshape(-1)
    if w.shape != w_ref.shape:
        raise ValueError("candidate and reference weight vectors differ in shape")

    obj = float(objective(X, y, w, lam))
    diff = w - w_ref
    active_tol = float(active_tol)
    return {
        "objective": obj,
        "reference_objective": ref_obj,
        "objective_gap": float(obj - ref_obj),
        "abs_objective_gap": float(abs(obj - ref_obj)),
        "kkt_residual": kkt_residual(X, y, w, lam, active_tol=active_tol),
        "reference_kkt_residual": kkt_residual(
            X, y, w_ref, lam, active_tol=active_tol
        ),
        "coef_l2_error": float(np.linalg.norm(diff)),
        "coef_linf_error": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "support_jaccard": support_jaccard(w, w_ref, active_tol=active_tol),
        "nnz": int(np.count_nonzero(np.abs(w) > active_tol)),
        "reference_nnz": int(np.count_nonzero(np.abs(w_ref) > active_tol)),
    }


def verify_algorithms(fits, X, y, lam, reference=None, active_tol=1e-8):
    """Check several algorithm outputs against one shared reference solution.

    ``fits`` maps algorithm names to coefficient vectors, solver result dicts
    (with a ``"weights"`` key), or reference dicts. Returns
    ``(reference, comparison)`` where ``comparison[name]`` is the output of
    :func:`compare_with_reference`.
    """
    if reference is None:
        reference = reference_solution(X, y, lam)
    comparison = {}
    for name, value in fits.items():
        w = _extract_weights(value)
        comparison[str(name)] = compare_with_reference(
            w, X, y, lam, reference=reference, active_tol=active_tol
        )
    return reference, comparison
