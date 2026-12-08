"""Download the two agreed datasets and save unprocessed CSV files."""
from pathlib import Path
from sklearn.datasets import load_diabetes, fetch_california_housing

DATA_DIR = Path(__file__).resolve().parent / "data"


def download_datasets():
    DATA_DIR.mkdir(exist_ok=True)
    diabetes = load_diabetes(as_frame=True, scaled=False).frame
    diabetes.to_csv(DATA_DIR / "diabetes.csv", index=False)
    print(f"Diabetes: {diabetes.shape} -> {DATA_DIR / 'diabetes.csv'}")

    housing = fetch_california_housing(as_frame=True).frame
    housing.to_csv(DATA_DIR / "california_housing.csv", index=False)
    print(f"California Housing: {housing.shape} -> {DATA_DIR / 'california_housing.csv'}")


if __name__ == "__main__":
    download_datasets()
