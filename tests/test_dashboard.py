"""Tests for the interactive Matplotlib dashboard and verification checks."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.dashboard import (
    TABS,
    LassoDashboard,
    check_datasets_health,
    collect_verification_report,
)
from evaluation.experiments import run_experiments


def test_dataset_health_checks_pass() -> None:
    checks = check_datasets_health()
    assert len(checks) == 2
    assert {item["dataset"] for item in checks} == {"Diabetes", "California Housing"}
    assert all(item["passed"] for item in checks)


def test_verification_report_and_all_dashboard_tabs(tmp_path) -> None:
    results = run_experiments(lambda_ratio=0.05, max_iter=1000, tol=1e-6, noise_levels=(0.0, 0.1))
    verification = collect_verification_report(results)

    assert verification["all_passed"] is True
    assert len(verification["algorithm_checks"]) == 4  # 2 datasets x 2 noise levels

    dashboard = LassoDashboard(results, output_dir=tmp_path, verification=verification)
    try:
        for tab_id, _label in TABS:
            dashboard.switch_tab(tab_id)

        # Switch dataset and noise level and re-render
        dashboard._on_dataset_change("California Housing")
        dashboard._on_noise_change("10% std")
        for tab_id, _label in TABS:
            dashboard.switch_tab(tab_id)
    finally:
        plt.close(dashboard.fig)
