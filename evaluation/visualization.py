"""Save experiment tables and plots (separate units for each dataset)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(results, output_dir="results"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = results["summary"]
    summary.to_csv(output_dir / "summary.csv", index=False)
    history_rows = []
    for (dataset, noise_level, algorithm), values in results["histories"].items():
        history_rows.extend({"dataset": dataset, "noise_level": noise_level, "algorithm": algorithm,
                             "iteration": i, "objective": value}
                            for i, value in enumerate(values))
    pd.DataFrame(history_rows).to_csv(output_dir / "objective_history.csv", index=False)
    for (dataset, noise_level), group in summary.groupby(["dataset", "noise_level"], sort=False):
        slug = dataset.lower().replace(" ", "_") + f"_noise_{noise_level:g}"
        title_prefix = f"{dataset} | noise = {noise_level:.0%}"
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in group.itertuples(index=False):
            values = results["histories"][(dataset, noise_level, row.algorithm)]
            gap = np.asarray(values) - row.reference_objective
            ax.plot(np.arange(len(values)), gap, label=row.algorithm)
        # Preserve small negative gaps caused by finite reference accuracy.
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.set(xlabel="Iteration", ylabel="Objective gap (F - F_ref)",
               title=f"{title_prefix}: Convergence")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{slug}_convergence.png", dpi=160)
        plt.close(fig)

        for metric, title, ylabel in [
            ("test_rmse", "Test RMSE", "RMSE (target units)"),
            ("runtime_seconds", "Runtime", "Seconds"),
            ("sparsity", "Sparsity", "Near-zero coefficient fraction"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(group["algorithm"], group[metric])
            ax.set(title=f"{title_prefix}: {title}", ylabel=ylabel)
            if metric == "sparsity":
                ax.set_ylim(0, 1)
            fig.tight_layout()
            fig.savefig(output_dir / f"{slug}_{metric}.png", dpi=160)
            plt.close(fig)

        weights = pd.DataFrame({method: series for (name, level, method), series
                                in results["coefficients"].items() if name == dataset and level == noise_level})
        weights.to_csv(output_dir / f"{slug}_weights.csv", index_label="feature")
        ax = weights.plot.bar(figsize=(10, 5))
        ax.set(title=f"{title_prefix}: LASSO coefficients", ylabel="Coefficient")
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / f"{slug}_weights.png", dpi=160)
        plt.close(ax.figure)
    # Compare robustness across noise levels, separately for each dataset.
    for dataset, group in summary.groupby("dataset", sort=False):
        if group["noise_level"].nunique() < 2:
            continue
        slug = dataset.lower().replace(" ", "_")
        for metric, ylabel in [("test_rmse", "Test RMSE (target units)"),
                               ("runtime_seconds", "Seconds")]:
            fig, ax = plt.subplots(figsize=(8, 5))
            for method, rows in group.groupby("algorithm", sort=False):
                rows = rows.sort_values("noise_level")
                ax.plot(100 * rows["noise_level"], rows[metric], marker="o", label=method)
            ax.set(xlabel="Noise scale (% of training target std)", ylabel=ylabel,
                   title=f"{dataset}: {metric} vs. noise")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"{slug}_noise_comparison_{metric}.png", dpi=160)
            plt.close(fig)
    return output_dir
