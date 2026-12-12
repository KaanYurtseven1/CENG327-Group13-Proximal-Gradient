"""Independent tests using small fixtures, not actual benchmark results."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, TEST_SIZE
from datasets import housing_data
from evaluation import experiments
from evaluation.visualization import plot_results


def test_housing_preprocessing(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 8)) * np.arange(1, 9) + np.arange(8)
    y = 2 * X[:, 0] + 3
    frame = pd.DataFrame(X, columns=housing_data.FEATURES)
    frame[housing_data.TARGET] = y
    path = tmp_path / "california_housing.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(housing_data, "DATA_PATH", path)
    data = housing_data.load_housing_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(X_train)
    np.testing.assert_allclose(data["X_train"], scaler.transform(X_train), atol=1e-12)
    np.testing.assert_allclose(data["X_test"], scaler.transform(X_test), atol=1e-12)
    np.testing.assert_allclose(data["y_train"], y_train-y_train.mean(), atol=1e-12)
    np.testing.assert_allclose(data["y_test"]+data["y_mean"], y_test, atol=1e-12)
    assert data["feature_names"] == housing_data.FEATURES


def test_lambda_uses_training_data():
    X = np.array([[1., -1.], [-1., 1.]])
    y = np.array([2., -2.])
    assert np.isclose(experiments.select_lambda(X, y, 0.05), 0.1)


def test_experiment_pipeline(tmp_path, monkeypatch):
    X = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = 2 * X[:, 0]
    data = {"X_train": X, "X_test": X.copy(), "y_train": y,
            "y_test": y.copy(), "y_mean": 10., "feature_names": ["a", "b"]}
    def objective(X, y, w, lam):
        return np.mean((X @ w - y)**2)/2 + lam*np.abs(w).sum()
    def reference(X, y, lam):
        return Lasso(alpha=lam, fit_intercept=False, tol=1e-12).fit(X, y).coef_
    calls = []
    targets = []
    def stub(X, y, lam, w0, max_iter, tol):
        # Test double only: uses the reference solution to validate orchestration.
        assert not np.any(w0)
        calls.append(lam)
        targets.append(y.copy())
        w = reference(X, y, lam)
        return {"weights": w, "objective_history": [objective(X,y,w0,lam),
                objective(X,y,w,lam)], "iterations": 1, "execution_time": 0.001}
    for name in ("load_diabetes_data", "load_housing_data"):
        monkeypatch.setattr(experiments, name, lambda: data)
    for name in ("ista", "fista", "subgradient"):
        monkeypatch.setattr(experiments, name, stub)
    monkeypatch.setattr(experiments, "objective", objective)
    monkeypatch.setattr(experiments, "reference_solution", reference)
    monkeypatch.setattr(experiments, "rmse", lambda y,p: np.sqrt(np.mean((y-p)**2)))
    monkeypatch.setattr(experiments, "r2", lambda y,p: 1-np.sum((y-p)**2)/np.sum((y-y.mean())**2))
    monkeypatch.setattr(experiments, "sparsity", lambda w,tol: np.mean(np.abs(w)<=tol))
    result = experiments.run_experiments(noise_levels=(0.0,))
    assert len(calls) == len(result["summary"]) == 6
    assert result["summary"].groupby("dataset")["lambda"].nunique().eq(1).all()
    np.testing.assert_allclose(result["summary"]["objective_gap"], 0, atol=1e-10)
    np.testing.assert_allclose(result["summary"]["test_rmse"], 0.1)
    np.testing.assert_allclose(result["summary"]["sparsity"], 0.5)
    plot_results(result, tmp_path)
    assert (tmp_path / "summary.csv").is_file()
    assert len(list(tmp_path.glob("*.png"))) == 10
    calls.clear()
    targets.clear()
    noisy = experiments.run_experiments(noise_levels=(0.0, 0.1, 0.3))
    assert len(noisy["summary"]) == len(calls) == 18
    assert noisy["summary"].groupby("dataset")["lambda"].nunique().eq(1).all()
    assert noisy["summary"].groupby(["dataset", "noise_level"])["algorithm"].nunique().eq(3).all()
    for i in range(0, 18, 3):
        np.testing.assert_array_equal(targets[i], targets[i + 1])
        np.testing.assert_array_equal(targets[i], targets[i + 2])
    np.testing.assert_array_equal(data["y_train"], y)
    np.testing.assert_array_equal(data["y_test"], y)
    assert not np.array_equal(targets[0], targets[3])
    assert len(noisy["histories"]) == len(noisy["coefficients"]) == 18



def test_noise_reproducibility_and_scaling():
    y = np.arange(50, dtype=float) - 24.5
    original = y.copy()
    clean = experiments.add_target_noise(y, 0)
    low = experiments.add_target_noise(y, 0.1, seed=42)
    high = experiments.add_target_noise(y, 0.3, seed=42)
    np.testing.assert_array_equal(y, original)
    np.testing.assert_array_equal(clean, y)
    np.testing.assert_array_equal(low, experiments.add_target_noise(y, 0.1, seed=42))
    np.testing.assert_allclose(high - y, 3 * (low - y), atol=1e-12)
    assert abs(low.mean() - y.mean()) < 1e-12
    assert not np.array_equal(low, experiments.add_target_noise(y, 0.1, seed=43))
