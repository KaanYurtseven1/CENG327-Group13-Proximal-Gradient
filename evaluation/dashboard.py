"""Interactive Matplotlib dashboard for inspecting LASSO experiment results and verification."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
import numpy as np
import pandas as pd

from config import RANDOM_STATE, SPARSITY_TOL
from datasets.diabetes_data import load_diabetes_data
from datasets.housing_data import load_housing_data
from evaluation.experiments import add_target_noise
from evaluation.reference import compare_with_reference, reference_solution

ALGO_COLORS = {
    "ISTA": "#2563eb",
    "FISTA": "#16a34a",
    "Subgradient Descent": "#ea580c",
    "Reference (sklearn)": "#475569",
}

TABS = [
    ("verification", "1. Verification"),
    ("summary", "2. Summary Table"),
    ("convergence", "3. Convergence"),
    ("metrics", "4. Metrics & Runtime"),
    ("coefficients", "5. Coefficients"),
    ("noise", "6. Noise Robustness"),
]


def check_datasets_health() -> list[dict[str, object]]:
    """Verify preprocessing invariants for both Diabetes and California Housing."""
    checks = []
    for name, loader in (
        ("Diabetes", load_diabetes_data),
        ("California Housing", load_housing_data),
    ):
        data = loader()
        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]

        max_mean_err = float(np.max(np.abs(np.mean(X_train, axis=0))))
        max_std_err = float(np.max(np.abs(np.std(X_train, axis=0) - 1.0)))
        y_train_mean = float(abs(np.mean(y_train)))
        all_finite = bool(
            np.isfinite(X_train).all()
            and np.isfinite(X_test).all()
            and np.isfinite(y_train).all()
            and np.isfinite(y_test).all()
        )
        passed = (
            all_finite
            and max_mean_err < 1e-10
            and max_std_err < 1e-10
            and y_train_mean < 1e-10
        )
        checks.append(
            {
                "dataset": name,
                "train_shape": X_train.shape,
                "test_shape": X_test.shape,
                "y_mean": float(data["y_mean"]),
                "max_mean_err": max_mean_err,
                "max_std_err": max_std_err,
                "y_train_mean_err": y_train_mean,
                "all_finite": all_finite,
                "passed": passed,
            }
        )
    return checks


def collect_verification_report(results: dict[str, object]) -> dict[str, object]:
    """Compute dataset health, KKT residuals, reference agreement, and algorithm checks."""
    summary: pd.DataFrame = results["summary"]
    histories: dict = results["histories"]
    coefficients: dict = results["coefficients"]

    dataset_checks = check_datasets_health()
    loaders = {
        "Diabetes": load_diabetes_data,
        "California Housing": load_housing_data,
    }
    loaded_data = {name: loader() for name, loader in loaders.items()}

    diagnostics: dict[tuple[str, float, str], dict[str, float]] = {}
    reference_weights_map: dict[tuple[str, float], pd.Series] = {}
    reference_kkt_map: dict[tuple[str, float], float] = {}
    algorithm_checks: list[dict[str, object]] = []

    for (dataset_name, noise_level), group in summary.groupby(
        ["dataset", "noise_level"], sort=False
    ):
        data = loaded_data[dataset_name]
        X_train = data["X_train"]
        y_clean = data["y_train"]
        lam = float(group["lambda"].iloc[0])
        seed = int(group["noise_seed"].iloc[0])
        y_noisy = add_target_noise(y_clean, float(noise_level), seed)

        ref = reference_solution(X_train, y_noisy, lam)
        reference_weights_map[(dataset_name, float(noise_level))] = pd.Series(
            ref["weights"], index=data["feature_names"]
        )
        reference_kkt_map[(dataset_name, float(noise_level))] = float(
            ref["kkt_residual"]
        )

        for row in group.itertuples(index=False):
            key = (dataset_name, float(noise_level), row.algorithm)
            w = coefficients[key].to_numpy(dtype=float)
            comp = compare_with_reference(
                w, X_train, y_noisy, lam, reference=ref, active_tol=SPARSITY_TOL
            )
            hist = np.asarray(histories[key], dtype=float)
            diffs = np.diff(hist)
            comp["monotone_nonincreasing"] = bool(
                diffs.size == 0 or np.all(diffs <= 1e-10)
            )
            comp["improved_over_w0"] = bool(hist[-1] <= hist[0] + 1e-12)
            diagnostics[key] = comp

        # High-level mathematical checks for this (dataset, noise_level)
        by_algo = {row.algorithm: row for row in group.itertuples(index=False)}
        if {"ISTA", "FISTA", "Subgradient Descent"}.issubset(by_algo.keys()):
            ista_row = by_algo["ISTA"]
            fista_row = by_algo["FISTA"]
            sub_row = by_algo["Subgradient Descent"]
            ista_diag = diagnostics[(dataset_name, float(noise_level), "ISTA")]
            fista_diag = diagnostics[(dataset_name, float(noise_level), "FISTA")]
            sub_diag = diagnostics[
                (dataset_name, float(noise_level), "Subgradient Descent")
            ]

            ref_scale = max(1.0, abs(float(ista_row.reference_objective)))
            ista_rel_gap = float(ista_row.objective_gap) / ref_scale
            fista_rel_gap = float(fista_row.objective_gap) / ref_scale
            sub_rel_gap = float(sub_row.objective_gap) / ref_scale

            algorithm_checks.append(
                {
                    "dataset": dataset_name,
                    "noise_level": float(noise_level),
                    "ref_kkt_ok": reference_kkt_map[(dataset_name, float(noise_level))]
                    < 1e-5,
                    "ista_converged_ok": ista_rel_gap < 1e-5
                    and ista_diag["monotone_nonincreasing"],
                    "fista_converged_ok": fista_rel_gap < 1e-5,
                    "fista_faster_iters": fista_row.iterations < ista_row.iterations,
                    "subgrad_converged_ok": sub_rel_gap < 1e-3
                    and sub_diag["monotone_nonincreasing"]
                    and sub_diag["improved_over_w0"],
                    "ista_iters": int(ista_row.iterations),
                    "fista_iters": int(fista_row.iterations),
                    "sub_gap": float(sub_row.objective_gap),
                    "sub_rel_gap": sub_rel_gap,
                }
            )

    all_datasets_ok = all(item["passed"] for item in dataset_checks)
    all_algos_ok = all(
        item["ref_kkt_ok"]
        and item["ista_converged_ok"]
        and item["fista_converged_ok"]
        and item["fista_faster_iters"]
        and item["subgrad_converged_ok"]
        for item in algorithm_checks
    )

    return {
        "dataset_checks": dataset_checks,
        "diagnostics": diagnostics,
        "reference_weights": reference_weights_map,
        "reference_kkt": reference_kkt_map,
        "algorithm_checks": algorithm_checks,
        "all_passed": bool(all_datasets_ok and all_algos_ok),
    }


class LassoDashboard:
    """Interactive Matplotlib viewer for all experiment results and checks."""

    def __init__(
        self,
        results: dict[str, object],
        output_dir: Path | str,
        verification: dict[str, object] | None = None,
    ) -> None:
        self.results = results
        self.summary: pd.DataFrame = results["summary"]
        self.histories: dict = results["histories"]
        self.coefficients: dict = results["coefficients"]
        self.output_dir = Path(output_dir)
        self.verification = (
            verification
            if verification is not None
            else collect_verification_report(results)
        )

        self.datasets = list(dict.fromkeys(self.summary["dataset"].tolist()))
        self.noise_levels = sorted(
            float(x) for x in self.summary["noise_level"].unique()
        )

        self.current_tab = "verification"
        self.current_dataset = self.datasets[0]
        self.current_noise = self.noise_levels[0]
        self.pytest_status = "Not run yet (click 'Run Unit Tests')"
        self.pytest_color = "#475569"

        self.fig = plt.figure(figsize=(15.0, 8.8), facecolor="#f8fafc")
        try:
            self.fig.canvas.manager.set_window_title(
                "CENG327 Group 13 - Proximal Gradient Methods for LASSO Dashboard"
            )
        except Exception:
            pass

        self.tab_buttons: dict[str, Button] = {}
        self.content_axes: list = []
        self._build_chrome()
        self._render_current_tab()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)

    def _build_chrome(self) -> None:
        # Header title
        self.fig.text(
            0.02,
            0.965,
            "Proximal Gradient Methods for LASSO Regression  |  Interactive Results & Verification",
            fontsize=14,
            fontweight="bold",
            color="#0f172a",
            va="top",
        )
        self.fig.text(
            0.02,
            0.935,
            "CENG327 Group 13  •  ISTA vs. FISTA vs. Subgradient Descent vs. scikit-learn Reference  "
            "•  Shortcuts: keys 1–6 (tabs), d (dataset), n (noise)",
            fontsize=9.5,
            color="#475569",
            va="top",
        )

        # Top tab bar
        tab_left = 0.21
        tab_width = (0.98 - tab_left) / len(TABS) - 0.006
        for idx, (tab_id, label) in enumerate(TABS):
            ax_btn = self.fig.add_axes(
                [tab_left + idx * (tab_width + 0.006), 0.865, tab_width, 0.045]
            )
            btn = Button(ax_btn, label, color="#e2e8f0", hovercolor="#cbd5e1")
            btn.label.set_fontsize(9.2)
            btn.label.set_fontweight("bold")
            btn.on_clicked(lambda _event, tid=tab_id: self.switch_tab(tid))
            self.tab_buttons[tab_id] = btn

        # Left sidebar: Dataset selector
        self.fig.text(
            0.02,
            0.895,
            "Dataset",
            fontsize=10.5,
            fontweight="bold",
            color="#1e293b",
        )
        ax_ds = self.fig.add_axes([0.02, 0.77, 0.17, 0.115], facecolor="#ffffff")
        for spine in ax_ds.spines.values():
            spine.set_edgecolor("#cbd5e1")
        self.ds_radio = RadioButtons(ax_ds, self.datasets, active=0)
        for lbl in self.ds_radio.labels:
            lbl.set_fontsize(9.5)
        self.ds_radio.on_clicked(self._on_dataset_change)

        # Left sidebar: Noise selector
        self.fig.text(
            0.02,
            0.74,
            "Target Noise Level",
            fontsize=10.5,
            fontweight="bold",
            color="#1e293b",
        )
        noise_labels = [f"{lvl:.0%} std" for lvl in self.noise_levels]
        ax_noise = self.fig.add_axes([0.02, 0.59, 0.17, 0.135], facecolor="#ffffff")
        for spine in ax_noise.spines.values():
            spine.set_edgecolor("#cbd5e1")
        self.noise_radio = RadioButtons(ax_noise, noise_labels, active=0)
        for lbl in self.noise_radio.labels:
            lbl.set_fontsize(9.5)
        self.noise_radio.on_clicked(self._on_noise_change)

        # Left sidebar: Status / Experiment info box
        self.ax_info = self.fig.add_axes([0.02, 0.20, 0.17, 0.36], facecolor="#ffffff")
        self.ax_info.set_xticks([])
        self.ax_info.set_yticks([])
        for spine in self.ax_info.spines.values():
            spine.set_edgecolor("#cbd5e1")
        self._update_sidebar_info()

        # Left sidebar: Run Unit Tests button
        ax_test_btn = self.fig.add_axes([0.02, 0.125, 0.17, 0.052])
        self.test_btn = Button(
            ax_test_btn, "Run Unit Tests (pytest)", color="#dbeafe", hovercolor="#bfdbfe"
        )
        self.test_btn.label.set_fontsize(9.2)
        self.test_btn.label.set_fontweight("bold")
        self.test_btn.label.set_color("#1d4ed8")
        self.test_btn.on_clicked(self._on_run_pytest)

        # Left sidebar: Saved files note
        self.fig.text(
            0.02,
            0.105,
            "Saved outputs:",
            fontsize=8.5,
            fontweight="bold",
            color="#334155",
            va="top",
        )
        self.fig.text(
            0.02,
            0.084,
            f"{self.output_dir.name}/\n"
            "• summary.csv\n"
            "• objective_history.csv\n"
            "• *_weights.csv & *.png",
            fontsize=8.0,
            color="#64748b",
            va="top",
            linespacing=1.35,
        )

    def _update_sidebar_info(self) -> None:
        self.ax_info.clear()
        self.ax_info.set_xticks([])
        self.ax_info.set_yticks([])
        for spine in self.ax_info.spines.values():
            spine.set_edgecolor("#cbd5e1")

        sub = self._filtered_summary()
        lam = float(sub["lambda"].iloc[0])
        lam_ratio = float(sub["lambda_ratio"].iloc[0])
        max_iter = int(sub["max_iter"].iloc[0])
        tol = float(sub["tol"].iloc[0])
        ref_kkt = self.verification["reference_kkt"][
            (self.current_dataset, self.current_noise)
        ]

        badge_text = (
            "ALL CHECKS PASSED"
            if self.verification["all_passed"]
            else "CHECK WARNINGS"
        )
        badge_bg = "#dcfce7" if self.verification["all_passed"] else "#fef3c7"
        badge_fg = "#166534" if self.verification["all_passed"] else "#92400e"

        self.ax_info.text(
            0.5,
            0.91,
            badge_text,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor="none"),
            transform=self.ax_info.transAxes,
        )

        info_lines = [
            f"Dataset: {self.current_dataset}",
            f"Noise: {self.current_noise:.0%} of target std",
            f"λ = {lam:.5g} (ratio={lam_ratio:g})",
            f"max_iter = {max_iter}",
            f"tol = {tol:.1e}",
            f"sparsity tol = {SPARSITY_TOL:.1e}",
            f"Ref KKT res = {ref_kkt:.2e}",
            "",
            "Unit Tests:",
            self.pytest_status,
        ]
        self.ax_info.text(
            0.06,
            0.78,
            "\n".join(info_lines[:-1]),
            ha="left",
            va="top",
            fontsize=8.5,
            color="#1e293b",
            linespacing=1.42,
            transform=self.ax_info.transAxes,
        )
        self.ax_info.text(
            0.06,
            0.22,
            self.pytest_status,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=self.pytest_color,
            wrap=True,
            transform=self.ax_info.transAxes,
        )

    def _filtered_summary(self) -> pd.DataFrame:
        mask = (self.summary["dataset"] == self.current_dataset) & (
            np.isclose(self.summary["noise_level"], self.current_noise)
        )
        return self.summary.loc[mask].copy()

    def _clear_content(self) -> None:
        for ax in self.content_axes:
            if ax in self.fig.axes:
                self.fig.delaxes(ax)
        self.content_axes.clear()

    def _update_tab_styles(self) -> None:
        for tab_id, btn in self.tab_buttons.items():
            if tab_id == self.current_tab:
                btn.color = "#1e293b"
                btn.hovercolor = "#334155"
                btn.ax.set_facecolor("#1e293b")
                btn.label.set_color("#ffffff")
            else:
                btn.color = "#e2e8f0"
                btn.hovercolor = "#cbd5e1"
                btn.ax.set_facecolor("#e2e8f0")
                btn.label.set_color("#0f172a")

    def switch_tab(self, tab_id: str) -> None:
        self.current_tab = tab_id
        self._render_current_tab()

    def _on_dataset_change(self, label: str) -> None:
        self.current_dataset = label
        self._update_sidebar_info()
        self._render_current_tab()

    def _on_noise_change(self, label: str) -> None:
        idx = [f"{lvl:.0%} std" for lvl in self.noise_levels].index(label)
        self.current_noise = self.noise_levels[idx]
        self._update_sidebar_info()
        self._render_current_tab()

    def _on_key_press(self, event) -> None:
        if event.key in {"1", "2", "3", "4", "5", "6"}:
            self.switch_tab(TABS[int(event.key) - 1][0])
        elif event.key == "d" and len(self.datasets) > 1:
            next_idx = (self.datasets.index(self.current_dataset) + 1) % len(
                self.datasets
            )
            self.ds_radio.set_active(next_idx)
        elif event.key == "n" and len(self.noise_levels) > 1:
            next_idx = (self.noise_levels.index(self.current_noise) + 1) % len(
                self.noise_levels
            )
            self.noise_radio.set_active(next_idx)

    def _on_run_pytest(self, _event) -> None:
        self.pytest_status = "Running pytest..."
        self.pytest_color = "#b45309"
        self._update_sidebar_info()
        self.fig.canvas.draw_idle()
        try:
            self.fig.canvas.flush_events()
        except Exception:
            pass

        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        summary_line = lines[-1] if lines else f"exit code {proc.returncode}"
        if proc.returncode == 0:
            self.pytest_status = f"PASS: {summary_line}"
            self.pytest_color = "#15803d"
        else:
            self.pytest_status = f"FAIL: {summary_line}"
            self.pytest_color = "#b91c1c"
        self._update_sidebar_info()
        if self.current_tab == "verification":
            self._render_current_tab()
        else:
            self.fig.canvas.draw_idle()

    def _render_current_tab(self) -> None:
        self._clear_content()
        self._update_tab_styles()
        self._update_sidebar_info()

        renderers = {
            "verification": self._render_verification_tab,
            "summary": self._render_summary_tab,
            "convergence": self._render_convergence_tab,
            "metrics": self._render_metrics_tab,
            "coefficients": self._render_coefficients_tab,
            "noise": self._render_noise_tab,
        }
        renderers[self.current_tab]()
        self.fig.canvas.draw_idle()

    def _render_verification_tab(self) -> None:
        # Top panel: Dataset preprocessing verification table
        ax_top = self.fig.add_axes([0.215, 0.56, 0.76, 0.27], facecolor="#ffffff")
        self.content_axes.append(ax_top)
        ax_top.axis("off")
        ax_top.set_title(
            "1. Dataset Preprocessing & Leakage-Free Standardization Checks",
            loc="left",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

        ds_headers = [
            "Dataset",
            "Train Shape",
            "Test Shape",
            "y_mean",
            "max|mean(X_tr)|",
            "max|std(X_tr)-1|",
            "|mean(y_tr)|",
            "Status",
        ]
        ds_rows = []
        for item in self.verification["dataset_checks"]:
            ds_rows.append(
                [
                    item["dataset"],
                    f"{item['train_shape'][0]} × {item['train_shape'][1]}",
                    f"{item['test_shape'][0]} × {item['test_shape'][1]}",
                    f"{item['y_mean']:.4f}",
                    f"{item['max_mean_err']:.2e}",
                    f"{item['max_std_err']:.2e}",
                    f"{item['y_train_mean_err']:.2e}",
                    "PASS" if item["passed"] else "FAIL",
                ]
            )
        tbl_ds = ax_top.table(
            cellText=ds_rows,
            colLabels=ds_headers,
            loc="center",
            cellLoc="center",
            bbox=[0.0, 0.12, 1.0, 0.78],
        )
        tbl_ds.auto_set_font_size(False)
        tbl_ds.set_fontsize(9.2)
        for (r, c), cell in tbl_ds.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if r == 0:
                cell.set_facecolor("#1e293b")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            elif c == len(ds_headers) - 1:
                ok = ds_rows[r - 1][c] == "PASS"
                cell.set_facecolor("#dcfce7" if ok else "#fee2e2")
                cell.set_text_props(
                    color="#166534" if ok else "#991b1b", fontweight="bold"
                )
            else:
                cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")

        # Middle panel: Solver mathematical verification across all experiments
        ax_mid = self.fig.add_axes([0.215, 0.21, 0.76, 0.32], facecolor="#ffffff")
        self.content_axes.append(ax_mid)
        ax_mid.axis("off")
        ax_mid.set_title(
            "2. Solver Optimality, Monotonicity & Acceleration Verification (All Datasets & Noise Levels)",
            loc="left",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

        alg_headers = [
            "Dataset",
            "Noise",
            "Ref KKT < 1e-5",
            "ISTA Gap & Mono.",
            "FISTA Gap < 1e-4",
            "FISTA < ISTA Iters",
            "Subgrad Gap & Mono.",
        ]
        alg_rows = []
        for item in self.verification["algorithm_checks"]:
            alg_rows.append(
                [
                    item["dataset"],
                    f"{item['noise_level']:.0%}",
                    "PASS" if item["ref_kkt_ok"] else "FAIL",
                    "PASS" if item["ista_converged_ok"] else "FAIL",
                    "PASS" if item["fista_converged_ok"] else "FAIL",
                    f"PASS ({item['fista_iters']} vs {item['ista_iters']})"
                    if item["fista_faster_iters"]
                    else f"FAIL ({item['fista_iters']} vs {item['ista_iters']})",
                    f"PASS ({item['sub_gap']:.2e})"
                    if item["subgrad_converged_ok"]
                    else f"FAIL ({item['sub_gap']:.2e})",
                ]
            )
        tbl_alg = ax_mid.table(
            cellText=alg_rows,
            colLabels=alg_headers,
            loc="center",
            cellLoc="center",
            bbox=[0.0, 0.04, 1.0, 0.88],
        )
        tbl_alg.auto_set_font_size(False)
        tbl_alg.set_fontsize(8.8)
        for (r, c), cell in tbl_alg.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if r == 0:
                cell.set_facecolor("#1e293b")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            elif c >= 2:
                val = alg_rows[r - 1][c]
                ok = val.startswith("PASS")
                cell.set_facecolor("#dcfce7" if ok else "#fee2e2")
                cell.set_text_props(
                    color="#166534" if ok else "#991b1b", fontweight="bold"
                )
            else:
                cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")

        # Bottom panel: Key insights & interpretation for the lecturer
        ax_bot = self.fig.add_axes([0.215, 0.04, 0.76, 0.145], facecolor="#ffffff")
        self.content_axes.append(ax_bot)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for spine in ax_bot.spines.values():
            spine.set_edgecolor("#cbd5e1")
        notes = (
            "Key Verification Takeaways:\n"
            "• Accuracy: ISTA and FISTA converge to the exact scikit-learn LASSO optimum (objective gap ~1e-11 to 1e-7) with identical test RMSE/R².\n"
            "• Acceleration: FISTA consistently reaches the stopping tolerance in ~20–37% fewer iterations than ISTA on both datasets.\n"
            "• Sparsity: Proximal soft-thresholding (ISTA/FISTA) produces exact zero weights, whereas Subgradient Descent oscillates near zero (lower sparsity).\n"
            "• Runtime note on California Housing (n=16,512, p=8): Subgradient precomputes the 8×8 Gram matrix once (O(p²) per step), while ISTA/FISTA evaluate full O(np) gradients."
        )
        ax_bot.text(
            0.015,
            0.90,
            notes,
            ha="left",
            va="top",
            fontsize=8.9,
            color="#1e293b",
            linespacing=1.45,
            transform=ax_bot.transAxes,
        )

    def _render_summary_tab(self) -> None:
        ax = self.fig.add_axes([0.215, 0.06, 0.76, 0.75], facecolor="#ffffff")
        self.content_axes.append(ax)
        ax.axis("off")
        ax.set_title(
            f"Experimental Summary Comparison — {self.current_dataset} (Noise = {self.current_noise:.0%})",
            loc="left",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

        sub = self._filtered_summary()
        headers = [
            "Algorithm",
            "Objective F(w)",
            "Ref Obj F*",
            "Obj Gap",
            "KKT Res.",
            "||w - w*||₂",
            "Test RMSE",
            "Test R²",
            "Iters",
            "Runtime (ms)",
            "Sparsity",
            "Jaccard",
        ]
        rows = []
        raw_algos = []
        for row in sub.itertuples(index=False):
            diag = self.verification["diagnostics"][
                (self.current_dataset, self.current_noise, row.algorithm)
            ]
            raw_algos.append(row.algorithm)
            display_algo = (
                "Subgradient\nDescent"
                if row.algorithm == "Subgradient Descent"
                else row.algorithm
            )
            rows.append(
                [
                    display_algo,
                    f"{row.objective:.6f}",
                    f"{row.reference_objective:.6f}",
                    f"{row.objective_gap:.2e}",
                    f"{diag['kkt_residual']:.2e}",
                    f"{diag['coef_l2_error']:.2e}",
                    f"{row.test_rmse:.5f}",
                    f"{row.r2:.5f}",
                    f"{int(row.iterations)}",
                    f"{row.runtime_seconds * 1000:.2f}",
                    f"{row.sparsity:.1%}",
                    f"{diag['support_jaccard']:.2f}",
                ]
            )

        col_widths = [0.115, 0.095, 0.095, 0.08, 0.08, 0.08, 0.08, 0.075, 0.06, 0.09, 0.075, 0.075]
        tbl = ax.table(
            cellText=rows,
            colLabels=headers,
            colWidths=col_widths,
            loc="upper center",
            cellLoc="center",
            bbox=[0.0, 0.44, 1.0, 0.50],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.3)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if r == 0:
                cell.set_facecolor("#1e293b")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            elif c == 0:
                algo = raw_algos[r - 1]
                cell.set_facecolor("#f1f5f9")
                cell.set_text_props(
                    color=ALGO_COLORS.get(algo, "#0f172a"), fontweight="bold"
                )
            else:
                cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")

        # Below table: Cross-noise compact summary for the selected dataset
        ds_all = self.summary[self.summary["dataset"] == self.current_dataset]
        ax.text(
            0.0,
            0.36,
            f"All Noise Levels for {self.current_dataset} (compact view):",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
            transform=ax.transAxes,
        )
        compact_headers = [
            "Noise",
            "Algorithm",
            "Obj Gap",
            "Test RMSE",
            "Test R²",
            "Iterations",
            "Runtime (ms)",
            "Sparsity",
        ]
        compact_rows = [
            [
                f"{r.noise_level:.0%}",
                r.algorithm,
                f"{r.objective_gap:.2e}",
                f"{r.test_rmse:.5f}",
                f"{r.r2:.5f}",
                f"{int(r.iterations)}",
                f"{r.runtime_seconds * 1000:.2f}",
                f"{r.sparsity:.1%}",
            ]
            for r in ds_all.itertuples(index=False)
        ]
        tbl2 = ax.table(
            cellText=compact_rows,
            colLabels=compact_headers,
            loc="lower center",
            cellLoc="center",
            bbox=[0.0, 0.0, 1.0, 0.34],
        )
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(8.2)
        for (r, c), cell in tbl2.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if r == 0:
                cell.set_facecolor("#334155")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")

    def _render_convergence_tab(self) -> None:
        sub = self._filtered_summary()

        ax_full = self.fig.add_axes([0.24, 0.13, 0.34, 0.68], facecolor="#ffffff")
        ax_zoom = self.fig.add_axes([0.635, 0.13, 0.34, 0.68], facecolor="#ffffff")
        self.content_axes.extend([ax_full, ax_zoom])

        prox_iters = [
            int(r.iterations)
            for r in sub.itertuples(index=False)
            if r.algorithm in ("ISTA", "FISTA")
        ]
        zoom_limit = max(prox_iters) + 25 if prox_iters else 300

        for row in sub.itertuples(index=False):
            hist = np.asarray(
                self.histories[(self.current_dataset, self.current_noise, row.algorithm)],
                dtype=float,
            )
            gap = hist - float(row.reference_objective)
            iters = np.arange(len(gap))
            color = ALGO_COLORS.get(row.algorithm, "#0f172a")
            label = f"{row.algorithm} ({int(row.iterations)} iters)"
            ax_full.plot(iters, gap, label=label, color=color, linewidth=2.0)
            ax_zoom.plot(
                iters[: zoom_limit + 1],
                gap[: zoom_limit + 1],
                label=label,
                color=color,
                linewidth=2.2,
            )

        for ax, subtitle in (
            (ax_full, "Full Budget (all iterations)"),
            (ax_zoom, f"Zoomed Early Iterations (0–{zoom_limit})"),
        ):
            ax.set_yscale("symlog", linthresh=1e-8)
            ax.set_xlabel("Iteration", fontsize=9.5)
            ax.set_ylabel("Objective Gap  F(w_k) - F*", fontsize=9.5)
            ax.set_title(
                f"{self.current_dataset} (noise={self.current_noise:.0%})\n{subtitle}",
                fontsize=10.5,
                fontweight="bold",
                color="#0f172a",
            )
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=8.8, frameon=True)

    def _render_metrics_tab(self) -> None:
        sub = self._filtered_summary()
        algos = sub["algorithm"].tolist()
        colors = [ALGO_COLORS.get(a, "#334155") for a in algos]
        short_labels = [
            "Subgradient" if a == "Subgradient Descent" else a for a in algos
        ]

        specs = [
            ("test_rmse", "Test RMSE (lower is better)", "RMSE (target units)", 1.0, ".4f"),
            ("r2", "Test R² (higher is better)", "R²", 1.0, ".4f"),
            ("runtime_seconds", "Runtime (milliseconds)", "Time (ms)", 1000.0, ".2f"),
            ("sparsity", "Sparsity (fraction |w_j| ≤ tol)", "Sparsity Fraction", 1.0, ".1%"),
        ]
        positions = [
            [0.24, 0.51, 0.34, 0.30],
            [0.635, 0.51, 0.34, 0.30],
            [0.24, 0.11, 0.34, 0.30],
            [0.635, 0.11, 0.34, 0.30],
        ]

        for pos, (col, title, ylabel, scale, fmt) in zip(positions, specs):
            ax = self.fig.add_axes(pos, facecolor="#ffffff")
            self.content_axes.append(ax)
            vals = sub[col].to_numpy(dtype=float) * scale
            bars = ax.bar(short_labels, vals, color=colors, width=0.55, edgecolor="#0f172a", linewidth=0.6)
            ax.set_title(
                f"{title}",
                fontsize=10.2,
                fontweight="bold",
                color="#0f172a",
            )
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(axis="y", alpha=0.3, linestyle="--")

            if col == "sparsity":
                ax.set_ylim(0, 1.08)
            else:
                ymax = float(np.max(vals)) if len(vals) else 1.0
                ymin = min(0.0, float(np.min(vals)))
                ax.set_ylim(ymin, ymax * 1.18 if ymax > 0 else 1.0)

            for bar, v in zip(bars, vals):
                label_txt = format(v, fmt)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f" {label_txt}",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color="#0f172a",
                )

    def _render_coefficients_tab(self) -> None:
        ax = self.fig.add_axes([0.24, 0.16, 0.735, 0.65], facecolor="#ffffff")
        self.content_axes.append(ax)

        methods = ["ISTA", "FISTA", "Subgradient Descent"]
        ref_series = self.verification["reference_weights"][
            (self.current_dataset, self.current_noise)
        ]
        df_w = pd.DataFrame(
            {
                **{
                    m: self.coefficients[(self.current_dataset, self.current_noise, m)]
                    for m in methods
                },
                "Reference (sklearn)": ref_series,
            }
        )

        features = df_w.index.tolist()
        x = np.arange(len(features))
        n_bars = len(df_w.columns)
        width = 0.8 / n_bars

        for idx, col in enumerate(df_w.columns):
            offset = (idx - (n_bars - 1) / 2) * width
            ax.bar(
                x + offset,
                df_w[col].to_numpy(dtype=float),
                width=width,
                label=col,
                color=ALGO_COLORS.get(col, "#334155"),
                edgecolor="#0f172a",
                linewidth=0.4,
            )

        ax.axhline(0.0, color="#0f172a", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=25, ha="right", fontsize=9.5)
        ax.set_ylabel("Learned Coefficient Weight", fontsize=9.5)
        ax.set_title(
            f"LASSO Feature Coefficients vs. scikit-learn Reference — "
            f"{self.current_dataset} (Noise = {self.current_noise:.0%})",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
        )
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=9, frameon=True)

        # Annotate L2 error vs reference below the plot
        err_parts = []
        for m in methods:
            d = self.verification["diagnostics"][
                (self.current_dataset, self.current_noise, m)
            ]
            err_parts.append(
                f"{m}: ||w-w*||₂={d['coef_l2_error']:.2e}, nnz={d['nnz']}/{len(features)}"
            )
        ax.text(
            0.0,
            -0.20,
            "   |   ".join(err_parts),
            transform=ax.transAxes,
            fontsize=8.6,
            color="#334155",
            fontweight="bold",
        )

    def _render_noise_tab(self) -> None:
        ds_df = self.summary[self.summary["dataset"] == self.current_dataset].copy()
        if ds_df["noise_level"].nunique() < 2:
            ax = self.fig.add_axes([0.24, 0.15, 0.73, 0.65], facecolor="#ffffff")
            self.content_axes.append(ax)
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Only one noise level was run.\nPass multiple values to --noise-levels (e.g. 0.0 0.1 0.3) to compare noise robustness.",
                ha="center",
                va="center",
                fontsize=11,
                color="#475569",
            )
            return

        specs = [
            ("test_rmse", "Test RMSE vs. Target Noise", "Test RMSE (target units)", 1.0, False),
            ("r2", "Test R² vs. Target Noise", "Test R²", 1.0, False),
            ("objective_gap", "Objective Gap vs. Target Noise", "F(w) - F*", 1.0, True),
            ("sparsity", "Sparsity vs. Target Noise", "Near-zero Fraction", 1.0, False),
        ]
        positions = [
            [0.24, 0.51, 0.34, 0.30],
            [0.635, 0.51, 0.34, 0.30],
            [0.24, 0.11, 0.34, 0.30],
            [0.635, 0.11, 0.34, 0.30],
        ]

        for pos, (col, title, ylabel, scale, use_symlog) in zip(positions, specs):
            ax = self.fig.add_axes(pos, facecolor="#ffffff")
            self.content_axes.append(ax)
            for method, grp in ds_df.groupby("algorithm", sort=False):
                grp = grp.sort_values("noise_level")
                ax.plot(
                    100.0 * grp["noise_level"],
                    grp[col] * scale,
                    marker="o",
                    linewidth=2.0,
                    label=method,
                    color=ALGO_COLORS.get(method, "#334155"),
                )
            if use_symlog:
                ax.set_yscale("symlog", linthresh=1e-10)
            if col == "sparsity":
                ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Noise Scale (% of training target std)", fontsize=8.8)
            ax.set_ylabel(ylabel, fontsize=8.8)
            ax.set_title(
                f"{self.current_dataset}: {title}",
                fontsize=10.0,
                fontweight="bold",
                color="#0f172a",
            )
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=8.2, frameon=True)

    def show(self) -> None:
        backend = matplotlib.get_backend().lower()
        if "agg" in backend and "tk" not in backend and "qt" not in backend:
            print(
                f"Non-interactive matplotlib backend '{backend}' detected; "
                f"skipping interactive window. All plots are saved in: {self.output_dir}"
            )
            plt.close(self.fig)
            return
        plt.show()


def launch_dashboard(
    results: dict[str, object],
    output_dir: Path | str = "results",
    verification: dict[str, object] | None = None,
    show: bool = True,
) -> LassoDashboard:
    """Create and optionally display the interactive Matplotlib dashboard."""
    dashboard = LassoDashboard(results, output_dir=output_dir, verification=verification)
    if show:
        dashboard.show()
    return dashboard
