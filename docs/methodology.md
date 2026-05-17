# Methodology

## Research question

This prototype asks whether a simple communication-aware operator placement method can improve a synthetic recommender inference graph objective compared with a compute-only greedy baseline.

## Synthetic graph design

Each generated graph is a directed acyclic graph. Nodes represent recommender inference operators:

- `embedding_lookup`
- `feature_norm`
- `dense_layer`
- `feature_interaction`
- `ranking_head`

Each node has:

- Compute demand in giga-operations.
- Memory demand in MB.
- Output tensor size in MB.

Edges represent intermediate tensor transfers.

The graph structure is synthetic but reflects a common high-level pattern: early embedding and preprocessing operators, middle feature transformation and interaction operators, and late ranking operators.

## Device model

The experiment uses three heterogeneous device classes:

- CPU-like device: large memory, lower compute throughput.
- GPU-like device: high compute throughput, medium memory, higher bandwidth.
- NPU-like device: efficient compute, smaller memory budget.

Each device has compute throughput, memory capacity, transfer bandwidth, and energy cost parameters.

## Baseline method

The baseline is a compute-only greedy placement policy. For each operator in topological order, it selects the device with the lowest isolated compute latency while respecting memory when possible.

This baseline is intentionally limited because it ignores cross-device communication.

## Improved method

The improved method is a communication-aware local search policy.

1. Start from the baseline placement.
2. For each operator, try moving it to every alternative device.
3. Recompute the full objective after each candidate move.
4. Keep a move only when it improves the objective.
5. Repeat until no move improves the objective or a maximum number of passes is reached.

## Objective

The scalar optimization objective is:

```text
objective = latency_ms + energy_weight * energy_j + memory_penalty
```

Latency includes:

- Operator compute time.
- Cross-device transfer time for edges whose endpoints are placed on different devices.

Energy includes:

- Per-device compute energy.
- A small transfer-energy term for cross-device edges.

Memory penalty is applied when a device exceeds its memory budget.

## Metrics

The experiment reports:

- Mean estimated latency.
- Mean estimated energy.
- Mean latency reduction versus baseline.
- Mean energy reduction versus baseline.
- Number of cross-device edges.
- Maximum assigned memory per graph.
- Average number of node placement changes.

## Reproducibility

The experiment is seeded and writes all generated inputs and outputs under the selected output directory. The default command is:

```bash
python experiments/run_experiment.py
```
