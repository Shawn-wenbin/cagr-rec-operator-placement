"""Synthetic recommender inference graph generator.

The generator creates small directed acyclic graphs that mimic common stages in
recommender inference: embedding lookup, feature preprocessing, feature
interaction, dense transformations, and ranking heads.

The generated data is intentionally synthetic. It is designed for reproducible
algorithm experiments, not for modeling a specific production system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Device:
    """Heterogeneous accelerator description.

    Attributes:
        name: Device identifier.
        speed_gops: Effective compute throughput in giga-operations per second.
        memory_mb: Approximate memory budget available to this graph.
        energy_per_gop: Estimated joules per giga-operation.
        bandwidth_gbps: Transfer bandwidth to other devices in GB/s.
    """

    name: str
    speed_gops: float
    memory_mb: float
    energy_per_gop: float
    bandwidth_gbps: float


DEFAULT_DEVICES: List[Device] = [
    Device("cpu", speed_gops=120, memory_mb=4096, energy_per_gop=0.035, bandwidth_gbps=18),
    Device("gpu", speed_gops=950, memory_mb=2048, energy_per_gop=0.018, bandwidth_gbps=32),
    Device("npu", speed_gops=650, memory_mb=1024, energy_per_gop=0.011, bandwidth_gbps=24),
]


OPERATOR_PROFILES = {
    "embedding_lookup": {"compute": (5, 30), "memory": (120, 420), "output": (8, 64)},
    "feature_norm": {"compute": (2, 12), "memory": (8, 40), "output": (2, 16)},
    "dense_layer": {"compute": (25, 120), "memory": (40, 180), "output": (4, 32)},
    "feature_interaction": {"compute": (35, 160), "memory": (24, 120), "output": (8, 48)},
    "ranking_head": {"compute": (10, 60), "memory": (16, 72), "output": (1, 8)},
}


def generate_graph(graph_id: int, rng: np.random.Generator, min_nodes: int = 8, max_nodes: int = 16) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate one synthetic recommender inference DAG.

    Args:
        graph_id: Integer graph identifier.
        rng: Numpy random generator.
        min_nodes: Minimum number of operators.
        max_nodes: Maximum number of operators.

    Returns:
        A tuple ``(nodes, edges)`` where each element is a pandas DataFrame.
    """

    n_nodes = int(rng.integers(min_nodes, max_nodes + 1))
    stage_types = ["embedding_lookup", "feature_norm", "dense_layer", "feature_interaction", "ranking_head"]

    node_rows = []
    for idx in range(n_nodes):
        if idx < max(2, n_nodes // 4):
            op_type = rng.choice(["embedding_lookup", "feature_norm"], p=[0.72, 0.28])
        elif idx < int(n_nodes * 0.72):
            op_type = rng.choice(["dense_layer", "feature_interaction", "feature_norm"], p=[0.45, 0.35, 0.20])
        else:
            op_type = rng.choice(["ranking_head", "dense_layer"], p=[0.62, 0.38])

        profile = OPERATOR_PROFILES[op_type]
        compute_gops = float(rng.uniform(*profile["compute"]))
        memory_mb = float(rng.uniform(*profile["memory"]))
        output_mb = float(rng.uniform(*profile["output"]))

        node_rows.append(
            {
                "graph_id": graph_id,
                "node_id": f"g{graph_id}_n{idx}",
                "topological_index": idx,
                "op_type": op_type,
                "compute_gops": round(compute_gops, 4),
                "memory_mb": round(memory_mb, 4),
                "output_mb": round(output_mb, 4),
            }
        )

    edge_rows = []
    for dst in range(1, n_nodes):
        # Ensure the graph is connected by at least one predecessor.
        src_candidates = list(range(max(0, dst - 4), dst))
        src = int(rng.choice(src_candidates))
        edge_rows.append({"graph_id": graph_id, "src": f"g{graph_id}_n{src}", "dst": f"g{graph_id}_n{dst}"})

        # Add a few skip connections, common in graph-like model pipelines.
        if dst > 2 and rng.random() < 0.35:
            src2 = int(rng.integers(0, dst))
            if src2 != src:
                edge_rows.append({"graph_id": graph_id, "src": f"g{graph_id}_n{src2}", "dst": f"g{graph_id}_n{dst}"})

    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows)


def generate_dataset(num_graphs: int = 40, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a collection of synthetic recommender inference graphs."""

    rng = np.random.default_rng(seed)
    nodes, edges = [], []
    for graph_id in range(num_graphs):
        n, e = generate_graph(graph_id, rng)
        nodes.append(n)
        edges.append(e)

    return pd.concat(nodes, ignore_index=True), pd.concat(edges, ignore_index=True)


def devices_to_frame(devices: List[Device] = DEFAULT_DEVICES) -> pd.DataFrame:
    """Convert device definitions to a DataFrame for reporting."""

    return pd.DataFrame([d.__dict__ for d in devices])


if __name__ == "__main__":
    nodes_df, edges_df = generate_dataset()
    print(nodes_df.head())
    print(edges_df.head())
