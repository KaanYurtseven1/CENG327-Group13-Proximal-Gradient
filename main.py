"""Run project experiments, verify all components, and launch the interactive dashboard."""
import argparse
from pathlib import Path
import subprocess
import sys

from config import MAX_ITER, TOL, RANDOM_STATE
from evaluation.dashboard import (
    check_datasets_health,
    collect_verification_report,
    launch_dashboard,
)
from evaluation.experiments import run_experiments
from evaluation.visualization import plot_results


def print_dataset_checks(checks: list[dict[str, object]]) -> None:
    print("\n=== Dataset Preprocessing Checks ===")
    for item in checks:
        status = "PASS" if item["passed"] else "FAIL"
        print(
            f"  [{status}] {item['dataset']}: "
            f"train={item['train_shape']}, test={item['test_shape']}, "
            f"y_mean={item['y_mean']:.4f}, "
            f"max|mean(X)|={item['max_mean_err']:.2e}, "
            f"max|std(X)-1|={item['max_std_err']:.2e}, "
            f"|mean(y)|={item['y_train_mean_err']:.2e}"
        )


def print_verification_summary(verification: dict[str, object]) -> None:
    print_dataset_checks(verification["dataset_checks"])
    print("\n=== Solver & Optimality Verification ===")
    for item in verification["algorithm_checks"]:
        ok = (
            item["ref_kkt_ok"]
            and item["ista_converged_ok"]
            and item["fista_converged_ok"]
            and item["fista_faster_iters"]
            and item["subgrad_converged_ok"]
        )
        status = "PASS" if ok else "WARN"
        print(
            f"  [{status}] {item['dataset']} (noise={item['noise_level']:.0%}): "
            f"FISTA {item['fista_iters']} iters < ISTA {item['ista_iters']} iters, "
            f"Subgrad gap={item['sub_gap']:.2e}"
        )
    overall = "ALL CHECKS PASSED" if verification["all_passed"] else "SOME CHECKS NEED REVIEW"
    print(f"\nOverall Verification Status: {overall}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in headless terminal mode (print summary and save plots without opening the interactive dashboard)",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Check Diabetes and California Housing preprocessing only",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run the pytest unit test suite before displaying results",
    )
    parser.add_argument("--lambda-ratio", type=float, default=0.05)
    parser.add_argument(
        "--noise-levels",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.3],
        help="Gaussian target noise scales relative to training target std",
    )
    parser.add_argument("--noise-seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "results"),
    )
    args = parser.parse_args()

    if args.check_data:
        checks = check_datasets_health()
        print_dataset_checks(checks)
        return 0 if all(item["passed"] for item in checks) else 1

    if args.max_iter < 1 or args.tol <= 0 or not 0 < args.lambda_ratio < 1:
        parser.error("Use positive max_iter/tol and lambda-ratio between 0 and 1.")

    if args.run_tests:
        print("=== Running Unit Test Suite (pytest) ===")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(Path(__file__).resolve().parent),
        )
        if proc.returncode != 0:
            print("Warning: some unit tests failed.")

    try:
        results = run_experiments(
            args.lambda_ratio,
            args.max_iter,
            args.tol,
            args.noise_levels,
            args.noise_seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    except NotImplementedError as exc:
        print(f"Integration pending: {exc}")
        print("Complete and merge the other team implementations before the full run.")
        return 1

    verification = collect_verification_report(results)
    saved_dir = plot_results(results, args.output_dir)

    print("\n=== Experiment Summary Table ===")
    print(results["summary"].to_string(index=False))
    print_verification_summary(verification)
    print(f"\nResults saved in: {saved_dir}")

    if not args.cli:
        print("Opening interactive dashboard... (close the window to exit)")
        launch_dashboard(results, output_dir=saved_dir, verification=verification, show=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
