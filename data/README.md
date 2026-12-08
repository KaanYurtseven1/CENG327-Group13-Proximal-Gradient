# Data

From the repository root, run:

```bash
python download_data.py
```

This generates:
- `diabetes.csv`: 442 rows, 10 input features, target column `target`. The loader uses `scaled=False`.
- `california_housing.csv`: 20,640 rows, 8 input features, target column `MedHouseVal`.

The raw CSV files are generated locally and ignored by Git. California Housing may need internet access the first time. No SQL database is needed.

Sources: [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html), [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), [Inria course](https://inria.github.io/scikit-learn-mooc/python_scripts/datasets_california_housing.html).
