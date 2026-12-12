"""Part 1 – Abdullah Kasım: Diabetes loading and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from config import RANDOM_STATE, TEST_SIZE
except ModuleNotFoundError:
    RANDOM_STATE = 42
    TEST_SIZE = 0.2

DEFAULT_DIABETES_CSV_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "diabetes.csv"
)
TARGET_COLUMN_NAME = "target"


def load_diabetes_data(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    csv_path: Path | str | None = None,
) -> dict[str, object]:
    """Load and preprocess the Diabetes regression dataset.

    Reads the raw unscaled dataset from ``data/diabetes.csv`` when available,
    falling back to ``sklearn.datasets.load_diabetes(as_frame=True, scaled=False)``.
    Performs a reproducible train/test split, standardizes features using only
    training statistics, and centers both training and test targets using only
    the training target mean so solvers operate without a penalized intercept.

    Parameters
    ----------
    test_size : float, default=config.TEST_SIZE
        Fraction of samples reserved for the test split (must be in ``(0, 1)``).
    random_state : int, default=config.RANDOM_STATE
        Random seed controlling the train/test split for reproducibility.
    csv_path : Path | str | None, default=None
        Optional custom path to ``diabetes.csv``. Defaults to ``data/diabetes.csv``
        in the repository root.

    Returns
    -------
    dict[str, object]
        Dictionary matching the shared interface in ``CONTRIBUTING.md`` with keys:
        - ``X_train``: 2-D ``float64`` NumPy array of standardized training features
        - ``X_test``: 2-D ``float64`` NumPy array of standardized test features
        - ``y_train``: 1-D ``float64`` NumPy array of centered training targets
        - ``y_test``: 1-D ``float64`` NumPy array of centered test targets
        - ``y_mean``: ``float`` training target mean to add back to predictions
        - ``feature_names``: ``list[str]`` ordered feature column names
    """
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"test_size must be strictly between 0 and 1, got {test_size}.")

    dataset_path = (
        Path(csv_path) if csv_path is not None else DEFAULT_DIABETES_CSV_PATH
    )

    if dataset_path.is_file():
        dataframe = pd.read_csv(dataset_path)
    else:
        dataframe = load_diabetes(as_frame=True, scaled=False).frame

    if TARGET_COLUMN_NAME not in dataframe.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN_NAME}' in Diabetes dataset, "
            f"found columns {list(dataframe.columns)}."
        )

    feature_names = [
        column_name
        for column_name in dataframe.columns
        if column_name != TARGET_COLUMN_NAME
    ]
    feature_matrix = dataframe[feature_names].to_numpy(dtype=np.float64)
    target_vector = dataframe[TARGET_COLUMN_NAME].to_numpy(dtype=np.float64)

    (
        X_train_raw,
        X_test_raw,
        y_train_raw,
        y_test_raw,
    ) = train_test_split(
        feature_matrix,
        target_vector,
        test_size=test_size,
        random_state=random_state,
    )

    # Fit feature standardization exclusively on training data to prevent leakage:
    #   mu_j    = (1 / n_train) * sum_{i=1}^{n_train} X_train_raw[i, j]
    #   sigma_j = sqrt((1 / n_train) * sum_{i=1}^{n_train} (X_train_raw[i, j] - mu_j)^2)
    #   X_scaled[:, j] = (X_raw[:, j] - mu_j) / sigma_j
    feature_scaler = StandardScaler()
    X_train = np.asarray(feature_scaler.fit_transform(X_train_raw), dtype=np.float64)
    X_test = np.asarray(feature_scaler.transform(X_test_raw), dtype=np.float64)

    # Center targets using only the training mean so the intercept is not penalized:
    #   y_mean  = (1 / n_train) * sum_{i=1}^{n_train} y_train_raw[i]
    #   y_train = y_train_raw - y_mean
    #   y_test  = y_test_raw  - y_mean
    # Predictions in original units are recovered via: y_hat_original = X @ w + y_mean
    train_target_mean = float(np.mean(y_train_raw))
    y_train = np.asarray(y_train_raw - train_target_mean, dtype=np.float64)
    y_test = np.asarray(y_test_raw - train_target_mean, dtype=np.float64)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_mean": train_target_mean,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    prepared_dataset = load_diabetes_data()
    print("Feature names:", prepared_dataset["feature_names"])
    print("X_train shape:", prepared_dataset["X_train"].shape)
    print("X_test shape:", prepared_dataset["X_test"].shape)
    print("y_train shape:", prepared_dataset["y_train"].shape)
    print("y_test shape:", prepared_dataset["y_test"].shape)
    print("y_mean (training target mean):", prepared_dataset["y_mean"])
    print(
        "Max |mean(X_train)|:",
        float(np.max(np.abs(np.mean(prepared_dataset["X_train"], axis=0)))),
    )
    print(
        "Max |std(X_train) - 1|:",
        float(np.max(np.abs(np.std(prepared_dataset["X_train"], axis=0) - 1.0))),
    )
    print("mean(y_train):", float(np.mean(prepared_dataset["y_train"])))

