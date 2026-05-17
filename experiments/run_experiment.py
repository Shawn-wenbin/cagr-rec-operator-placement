"""Run a reproducible cross-accelerator placement experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Make repository-local imports work when running as:
# python experiments/run_experiment.py
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_generator import generate_dataset, devices_to_frame
from src.preprocessing import split_graphs, validate_graph
from src.baseline import greedy_compute_only_placement
from src.model import communication_aware_local_search, placement_difference
from src.evaluation import evaluate_placement, summarize_results
from src.visualization import plot_metric_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic recommender operator placement experiment.")
    parser.add_argument("--num-graphs", type=int, default=40, help="Number of synthetic graphs to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for experiment outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nodes, edges = generate_dataset(num_graphs=args.num_graphs, seed=args.seed)
    nodes.to_csv(output_dir / "synthetic_nodes.csv", index=False)
    edges.to_csv(output_dir / "synthetic_edges.csv", index=False)
    devices_to_frame().to_csv(output_dir / "devices.csv", index=False)

    rows = []
    changed_counts = []

    for graph_nodes, graph_edges in split_graphs(nodes, edges):
        validate_graph(graph_nodes, graph_edges)

        baseline = greedy_compute_only_placement(graph_nodes)
        improved = communication_aware_local_search(graph_nodes, graph_edges, baseline)

        rows.append(evaluate_placement(graph_nodes, graph_edges, baseline, method="baseline"))
        rows.append(evaluate_placement(graph_nodes, graph_edges, improved, method="improved"))
        changed_counts.append(placement_difference(baseline, improved))

    import pandas as pd

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "results.csv", index=False)

    summary = summarize_results(results)
    summary["mean_changed_nodes"] = float(sum(changed_counts) / len(changed_counts))
    summary["seed"] = args.seed

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_metric_comparison(results, "latency_ms", output_dir / "latency_comparison.png")
    plot_metric_comparison(results, "energy_j", output_dir / "energy_comparison.png")

    print(f"Generated {args.num_graphs} synthetic recommender graphs.")
    print(f"Baseline mean latency: {summary['baseline_mean_latency_ms']:.2f} ms")
    print(f"Improved mean latency: {summary['improved_mean_latency_ms']:.2f} ms")
    print(f"Mean latency reduction: {summary['mean_latency_reduction_pct']:.1f}%")
    print(f"Results written to {output_dir}/")


if __name__ == "__main__":
    main()
