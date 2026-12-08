"""Project entry point (starter)."""
from pathlib import Path


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    for name in ("diabetes.csv", "california_housing.csv"):
        path = data_dir / name
        print(f"{name}: {'available' if path.is_file() else 'missing'}")
    print("Starter structure: run python download_data.py to prepare data.")
    print("The experiment pipeline will be connected by the team.")


if __name__ == "__main__":
    main()
