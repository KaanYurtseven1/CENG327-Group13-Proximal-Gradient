# Proximal Gradient Methods for LASSO Regression

**CENG327 – Scientific Computing | Group 13**

## About the Project

We aim to solve LASSO regression using ISTA, FISTA and Subgradient Descent. We will test all three algorithms on two real-world datasets and compare their convergence, prediction errors, runtime and sparsity.

## Datasets

| Dataset | Samples | Features | Target |
| --- | ---: | ---: | --- |
| [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) | 442 | 10 | Disease progression after one year |
| [California Housing](https://inria.github.io/scikit-learn-mooc/python_scripts/datasets_california_housing.html) | 20,640 | 8 | Median house value |

Run `python download_data.py` to save the original datasets as CSV files in `data/`. California Housing requires internet access on the first download. We will fit feature scaling using only the training data.

## Algorithms

- **ISTA:** Standard proximal gradient method.
- **FISTA:** Accelerated proximal gradient method.
- **Subgradient Descent:** Baseline for comparison.

All algorithms will solve the same objective:

$$
F(w)=\frac{1}{2n}\|Xw-y\|_2^2+\lambda\|w\|_1
$$

## Team Members and Task Distribution

| Member | Student ID | Responsibility |
| --- | --- | --- |
| Abdullah Kasım Yücel | 23050111001 | Diabetes dataset, preprocessing, LASSO objective function and evaluation metrics |
| Kaan Yurtseven | 23050151010 | California Housing dataset, preprocessing, experiment pipeline, plots and result tables |
| Hacı Salih Toker | 23050111008 | ISTA implementation, gradient, soft thresholding and tests |
| Büşra Dinç | 23050111073 | FISTA implementation, acceleration and tests |
| Yusuf Karav | 23050111072 | Subgradient Descent implementation, step-size strategy, tests and reference solution |

Each member will contribute their own Python code and commits, write their related report section and prepare one exam question.

## Performance Comparison

We will compare objective value, convergence, test RMSE, R², runtime and sparsity. We will use scikit-learn's Lasso as a reference solution. The true relevant features of these real datasets are unknown, so sparsity is not a measure of true support recovery.

## Getting Started

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.venv\Scripts\Activate.ps1`; Linux/macOS: `source .venv/bin/activate`).

```bash
python -m pip install -r requirements.txt
python download_data.py
python main.py
```

**Current status:** The project is complete. ISTA, FISTA, and Subgradient Descent have been implemented, tested, and evaluated on the Diabetes and California Housing datasets. The application includes an interactive dashboard, experimental results, and reference verification. See [CONTRIBUTING.md](CONTRIBUTING.md) for the proposed shared interfaces.

## References

- [Scikit-learn – Diabetes Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
- [Inria – California Housing Dataset](https://inria.github.io/scikit-learn-mooc/python_scripts/datasets_california_housing.html)
- [Scikit-learn – California Housing Loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- [Efron et al. (2004) – Least Angle Regression](https://doi.org/10.1214/009053604000000067)
- [Tibshirani (1996) – Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
- [Beck & Teboulle (2009) – A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems](https://doi.org/10.1137/080716542)
- [Scikit-learn – Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
