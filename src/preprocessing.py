"""Preprocessing utilities for graph placement experiments."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple
import pandas as pd


def split_graphs(nodes: pd.DataFrame, edges: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Split combined node and edge tables into per-graph tables."""

    graph_ids = sorted(nodes["graph_id"].unique())
    graphs = []
    for graph_id in graph_ids:
        graph_nodes = nodes[nodes["graph_id"] == graph_id].copy().sort_values("topological_index")
        graph_edges = edges[edges["graph_id"] == graph_id].copy()
        graphs.append((graph_nodes, graph_edges))
    return graphs


def validate_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    """Validate that a graph table has required columns and valid edges."""

    required_node_cols = {"graph_id", "node_id", "topological_index", "op_type", "compute_gops", "memory_mb", "output_mb"}
    required_edge_cols = {"graph_id", "src", "dst"}

    missing_nodes = required_node_cols - set(nodes.columns)
    missing_edges = required_edge_cols - set(edges.columns)
    if missing_nodes:
        raise ValueError(f"Missing node columns: {sorted(missing_nodes)}")
    if missing_edges:
        raise ValueError(f"Missing edge columns: {sorted(missing_edges)}")

    node_ids = set(nodes["node_id"])
    invalid_src = set(edges["src"]) - node_ids
    invalid_dst = set(edges["dst"]) - node_ids
    if invalid_src or invalid_dst:
        raise ValueError(f"Edges reference unknown nodes: src={invalid_src}, dst={invalid_dst}")

    order = dict(zip(nodes["node_id"], nodes["topological_index"]))
    backward_edges = [(row.src, row.dst) for row in edges.itertuples() if order[row.src] >= order[row.dst]]
    if backward_edges:
        raise ValueError(f"Graph must be acyclic in topological order. Backward edges: {backward_edges[:3]}")


def make_output_lookup(nodes: pd.DataFrame) -> Dict[str, float]:
    """Return a mapping from node ID to output tensor size in MB."""

    return dict(zip(nodes["node_id"], nodes["output_mb"]))
