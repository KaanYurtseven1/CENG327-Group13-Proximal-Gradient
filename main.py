"""Run project experiments or check California Housing preprocessing."""
import argparse
from pathlib import Path

from config import MAX_ITER, TOL, RANDOM_STATE
from datasets.housing_data import load_housing_data
from evaluation.experiments import run_experiments
from evaluation.visualization import plot_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Check housing data only")
    parser.add_argument("--lambda-ratio", type=float, default=0.05)
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.0, 0.1, 0.3],
                        help="Gaussian target noise scales relative to training target std")
    parser.add_argument("--noise-seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    if args.check_data:
        data = load_housing_data()
        print("Training X:", data["X_train"].shape)
        print("Test X:", data["X_test"].shape)
        print("Training feature means:", data["X_train"].mean(axis=0))
        print("Training feature standard deviations:", data["X_train"].std(axis=0))
        print("Centered training target mean:", data["y_train"].mean())
        return 0
    if args.max_iter < 1 or args.tol <= 0 or not 0 < args.lambda_ratio < 1:
        parser.error("Use positive max_iter/tol and lambda-ratio between 0 and 1.")
    try:
        results = run_experiments(args.lambda_ratio, args.max_iter, args.tol,
                                  args.noise_levels, args.noise_seed)
    except ValueError as exc:
        parser.error(str(exc))
    except NotImplementedError as exc:
        print(f"Integration pending: {exc}")
        print("Complete and merge the other team implementations before the full run.")
        return 1
    print(results["summary"].to_string(index=False))
    print("Results saved in:", plot_results(results, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
