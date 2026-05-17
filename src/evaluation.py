"""Cost model and evaluation metrics for operator placements."""

from __future__ import annotations

from typing import Dict, Iterable, List
import numpy as np
import pandas as pd

from src.data_generator import Device, DEFAULT_DEVICES


def _device_map(devices: List[Device]) -> Dict[str, Device]:
    return {device.name: device for device in devices}


def compute_latency_ms(nodes: pd.DataFrame, edges: pd.DataFrame, placement: Dict[str, str], devices: List[Device] = DEFAULT_DEVICES) -> float:
    """Estimate end-to-end graph latency in milliseconds.

    The model sums operator compute time and adds transfer time for edges whose
    source and destination operators are placed on different devices.
    """

    devs = _device_map(devices)
    latency = 0.0
    for row in nodes.itertuples():
        device = devs[placement[row.node_id]]
        latency += (row.compute_gops / device.speed_gops) * 1000.0

    output_lookup = dict(zip(nodes["node_id"], nodes["output_mb"]))
    for row in edges.itertuples():
        src_device = devs[placement[row.src]]
        dst_device = devs[placement[row.dst]]
        if src_device.name != dst_device.name:
            bandwidth = min(src_device.bandwidth_gbps, dst_device.bandwidth_gbps)
            # output_mb / 1024 converts MB to GB.
            latency += (output_lookup[row.src] / 1024.0) / bandwidth * 1000.0

    return float(latency)


def compute_energy_j(nodes: pd.DataFrame, edges: pd.DataFrame, placement: Dict[str, str], devices: List[Device] = DEFAULT_DEVICES) -> float:
    """Estimate energy in joules for a placement."""

    devs = _device_map(devices)
    energy = 0.0
    for row in nodes.itertuples():
        device = devs[placement[row.node_id]]
        energy += row.compute_gops * device.energy_per_gop

    output_lookup = dict(zip(nodes["node_id"], nodes["output_mb"]))
    for row in edges.itertuples():
        if placement[row.src] != placement[row.dst]:
            # Small transfer-energy estimate proportional to tensor size.
            energy += output_lookup[row.src] * 0.00025

    return float(energy)


def memory_usage(nodes: pd.DataFrame, placement: Dict[str, str]) -> Dict[str, float]:
    """Compute assigned memory per device."""

    usage: Dict[str, float] = {}
    for row in nodes.itertuples():
        usage[placement[row.node_id]] = usage.get(placement[row.node_id], 0.0) + row.memory_mb
    return usage


def memory_penalty(nodes: pd.DataFrame, placement: Dict[str, str], devices: List[Device] = DEFAULT_DEVICES) -> float:
    """Return a soft penalty when assigned memory exceeds device capacity."""

    devs = _device_map(devices)
    penalty = 0.0
    for device_name, used_mb in memory_usage(nodes, placement).items():
        excess = max(0.0, used_mb - devs[device_name].memory_mb)
        penalty += excess * 0.25
    return float(penalty)


def objective(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    placement: Dict[str, str],
    devices: List[Device] = DEFAULT_DEVICES,
    energy_weight: float = 0.5,
) -> float:
    """Combined scalar objective used by the optimizer."""

    return (
        compute_latency_ms(nodes, edges, placement, devices)
        + energy_weight * compute_energy_j(nodes, edges, placement, devices)
        + memory_penalty(nodes, placement, devices)
    )


def evaluate_placement(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    placement: Dict[str, str],
    method: str,
    devices: List[Device] = DEFAULT_DEVICES,
) -> Dict[str, float]:
    """Return metrics for a graph placement."""

    usage = memory_usage(nodes, placement)
    return {
        "graph_id": int(nodes["graph_id"].iloc[0]),
        "method": method,
        "latency_ms": compute_latency_ms(nodes, edges, placement, devices),
        "energy_j": compute_energy_j(nodes, edges, placement, devices),
        "memory_penalty": memory_penalty(nodes, placement, devices),
        "num_cross_device_edges": int(sum(placement[e.src] != placement[e.dst] for e in edges.itertuples())),
        "max_device_memory_mb": float(max(usage.values()) if usage else 0.0),
    }


def summarize_results(results: pd.DataFrame) -> Dict[str, float]:
    """Compute aggregate comparison metrics."""

    pivot = results.pivot(index="graph_id", columns="method", values="latency_ms")
    latency_reduction = (pivot["baseline"] - pivot["improved"]) / pivot["baseline"]

    energy_pivot = results.pivot(index="graph_id", columns="method", values="energy_j")
    energy_reduction = (energy_pivot["baseline"] - energy_pivot["improved"]) / energy_pivot["baseline"]

    return {
        "num_graphs": int(pivot.shape[0]),
        "baseline_mean_latency_ms": float(pivot["baseline"].mean()),
        "improved_mean_latency_ms": float(pivot["improved"].mean()),
        "mean_latency_reduction_pct": float(latency_reduction.mean() * 100.0),
        "baseline_mean_energy_j": float(energy_pivot["baseline"].mean()),
        "improved_mean_energy_j": float(energy_pivot["improved"].mean()),
        "mean_energy_reduction_pct": float(energy_reduction.mean() * 100.0),
    }
