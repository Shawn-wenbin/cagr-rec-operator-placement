"""Improved communication-aware placement model."""

from __future__ import annotations

from typing import Dict, List, Tuple
import copy
import pandas as pd

from src.data_generator import Device, DEFAULT_DEVICES
from src.evaluation import objective


def communication_aware_local_search(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    initial_placement: Dict[str, str],
    devices: List[Device] = DEFAULT_DEVICES,
    max_passes: int = 25,
    energy_weight: float = 0.5,
) -> Dict[str, str]:
    """Improve placement with deterministic one-node local search.

    The search tries moving each operator to each alternative device. A move is
    kept only when it improves the combined objective. This is deliberately
    lightweight, transparent, and fast enough for laptop-scale experiments.
    """

    current = dict(initial_placement)
    current_score = objective(nodes, edges, current, devices, energy_weight=energy_weight)
    device_names = [device.name for device in devices]

    for _ in range(max_passes):
        improved = False

        for node_id in nodes.sort_values("topological_index")["node_id"]:
            best_device = current[node_id]
            best_score = current_score

            for candidate_device in device_names:
                if candidate_device == current[node_id]:
                    continue

                candidate = dict(current)
                candidate[node_id] = candidate_device
                candidate_score = objective(nodes, edges, candidate, devices, energy_weight=energy_weight)

                if candidate_score + 1e-9 < best_score:
                    best_score = candidate_score
                    best_device = candidate_device

            if best_device != current[node_id]:
                current[node_id] = best_device
                current_score = best_score
                improved = True

        if not improved:
            break

    return current


def placement_difference(a: Dict[str, str], b: Dict[str, str]) -> int:
    """Count how many node placements differ between two assignments."""

    return sum(a[node_id] != b[node_id] for node_id in a)
