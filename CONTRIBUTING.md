# Working Together

Create your own branch from the latest main and open a pull request when your code is ready. Do not overwrite another member's files. Keep commits meaningful, and add tests for your own code.

| Member | Branch | Files |
| --- | --- | --- |
| Abdullah Kasım | feature/diabetes-metrics | datasets/diabetes_data.py, evaluation/objective.py, evaluation/metrics.py |
| Kaan Yurtseven | feature/housing-experiments | datasets/housing_data.py, evaluation/experiments.py, evaluation/visualization.py, main.py |
| Salih | feature/ista | algorithms/common.py, algorithms/ista.py, tests/test_ista.py |
| Büşra | feature/fista | algorithms/fista.py, tests/test_fista.py |
| Yusuf | feature/subgradient | algorithms/subgradient.py, evaluation/reference.py, tests/test_subgradient.py |

## Proposed shared interface

Agree on this contract before coding. All numeric inputs are NumPy arrays.

- Dataset functions: `load_diabetes_data()` and `load_housing_data()` return a dictionary with `X_train`, `X_test`, `y_train`, `y_test`, `y_mean`, and `feature_names`.
- Fit feature scaling only on training data; transform test features with the same scaler. Center training and test targets using the training target mean. Add that mean back to predictions before reporting errors in the original target units. Do not penalize the intercept.
- Solvers: `ista(X, y, lam, w0, max_iter, tol)`, `fista(...)`, `subgradient(...)`. Use the objective in README with no additional intercept on centered data. Do not modify w0 in place.
- Return a dictionary containing `weights` (1-D array), `objective_history` (initial objective followed by one value per iteration), `iterations`, and `execution_time` (seconds).
- Shared helpers: `gradient(X, y, w)`, `soft_threshold(z, threshold)`, `lipschitz_constant(X)`, `objective(X, y, w, lam)`.
- Metrics: RMSE, R², and sparsity as fraction of coefficients with absolute value at most the agreed threshold.
- Same split, initial weights (zeros), and lambda for the three methods on each dataset. Choose lambda on training/validation data only. Use comparable stopping rules or a common iteration budget; record method-specific step-size policies. Compare objective gaps against a high-accuracy scikit-learn Lasso reference (alpha=lam, fit_intercept=False on centered data).

The values in config.py are proposals, not final experimental settings. Record the final settings and installed dependency versions in the report/README.

## Git workflow

```bash
git pull origin main
git switch -c feature/your-task
# Edit your assigned files.
git add <your-files>
git commit -m "Describe your changes"
git push -u origin feature/your-task
```

Open a pull request into main. Each member should understand and document their own implementation and prepare one multiple-choice question. Record AI-assisted or reused code transparently in the report. Do not commit credentials, local environments or generated raw data.
