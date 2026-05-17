"""Basic tests for the research prototype."""

from src.data_generator import generate_dataset
from src.preprocessing import split_graphs, validate_graph
from src.baseline import greedy_compute_only_placement
from src.model import communication_aware_local_search
from src.evaluation import evaluate_placement


def test_generate_dataset_has_expected_columns():
    nodes, edges = generate_dataset(num_graphs=3, seed=1)
    assert {"graph_id", "node_id", "op_type", "compute_gops", "memory_mb", "output_mb"}.issubset(nodes.columns)
    assert {"graph_id", "src", "dst"}.issubset(edges.columns)
    assert nodes["graph_id"].nunique() == 3


def test_graph_validation_and_placement_runs():
    nodes, edges = generate_dataset(num_graphs=1, seed=2)
    graph_nodes, graph_edges = split_graphs(nodes, edges)[0]
    validate_graph(graph_nodes, graph_edges)

    baseline = greedy_compute_only_placement(graph_nodes)
    improved = communication_aware_local_search(graph_nodes, graph_edges, baseline, max_passes=5)

    assert set(baseline) == set(graph_nodes["node_id"])
    assert set(improved) == set(graph_nodes["node_id"])

    baseline_metrics = evaluate_placement(graph_nodes, graph_edges, baseline, method="baseline")
    improved_metrics = evaluate_placement(graph_nodes, graph_edges, improved, method="improved")

    assert baseline_metrics["latency_ms"] > 0
    assert improved_metrics["latency_ms"] > 0
