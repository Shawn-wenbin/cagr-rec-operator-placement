"""Baseline placement methods."""

from __future__ import annotations

from typing import Dict, List
import pandas as pd

from src.data_generator import Device, DEFAULT_DEVICES


def greedy_compute_only_placement(nodes: pd.DataFrame, devices: List[Device] = DEFAULT_DEVICES) -> Dict[str, str]:
    """Assign each operator to the fastest feasible device for isolated compute.

    This baseline intentionally ignores cross-device communication, making it a
    useful comparison point for a communication-aware optimizer.
    """

    remaining_memory = {device.name: device.memory_mb for device in devices}
    placement: Dict[str, str] = {}

    for row in nodes.sort_values("topological_index").itertuples():
        ranked = sorted(devices, key=lambda d: row.compute_gops / d.speed_gops)
        selected = None
        for device in ranked:
            if remaining_memory[device.name] >= row.memory_mb:
                selected = device
                break

        # If all devices are over capacity, choose the least-overloaded fastest
        # option. The evaluation objective will apply a soft memory penalty.
        if selected is None:
            selected = ranked[0]

        placement[row.node_id] = selected.name
        remaining_memory[selected.name] -= row.memory_mb

    return placement
