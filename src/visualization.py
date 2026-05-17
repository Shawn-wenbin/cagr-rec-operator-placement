"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(results: pd.DataFrame, metric: str, output_path: str | Path) -> None:
    """Create a simple paired bar chart for baseline vs improved metrics."""

    summary = results.groupby("method")[metric].mean().reindex(["baseline", "improved"])

    fig, ax = plt.subplots(figsize=(6, 4))
    summary.plot(kind="bar", ax=ax)
    ax.set_title(f"Mean {metric.replace('_', ' ')} by method")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_xlabel("method")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
