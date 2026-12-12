"""Part 2: California Housing loading and preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, TEST_SIZE

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "california_housing.csv"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
            "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"


def load_housing_data():
    """Load raw CSV; standardize X and center y using training data only."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError("Run python download_data.py from the repository root.")
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("California Housing contains missing or non-finite values.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    y_mean = float(y_train.mean())
    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train - y_mean, "y_test": y_test - y_mean,
        "y_mean": y_mean, "feature_names": FEATURES.copy(),
    }
