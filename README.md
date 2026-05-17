# CAGR Rec Operator Placement

A lightweight research prototype for studying **cross-accelerator operator placement** in recommender-system inference graphs.

This repository implements a small, reproducible experiment that compares:

1. A **baseline** greedy operator placement policy.
2. An **improved** communication-aware local search policy.

The goal is not to build a production recommender serving system. The goal is to make one narrow research question executable on a laptop using synthetic but structured inference-graph data.

## Project overview

Modern recommender inference pipelines often combine embedding lookups, dense feature transformations, feature interactions, and ranking stages. These stages can have different compute and memory characteristics, and they may run on heterogeneous accelerators such as CPU, GPU, and NPU-like devices. A poor placement of graph operators can increase communication overhead, latency, and energy use.

This prototype creates synthetic recommender inference graphs and evaluates whether a communication-aware placement method can reduce estimated latency and energy compared with a simple greedy baseline.

## Research problem

**Can a lightweight communication-aware optimizer improve operator placement for recommender inference graphs across heterogeneous accelerators compared with a compute-only greedy baseline?**

The experiment focuses on a small graph-placement problem:

- Nodes are recommender inference operators.
- Edges represent intermediate tensors passed between operators.
- Devices have different compute speed, memory capacity, transfer bandwidth, and energy cost.
- The objective combines estimated latency, energy, and device memory penalties.

## Why the topic matters

Recommender inference workloads are graph-structured and can be sensitive to both computation and communication overhead. Even a small routing or placement change can affect the latency of a multi-stage pipeline. This makes operator placement a useful research prototype topic for demonstrating systems-oriented optimization thinking without requiring heavy infrastructure.

## Repository structure

```text
cagr-rec-operator-placement/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the lightweight requirements:

```bash
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment:

```bash
python experiments/run_experiment.py
```

Optional arguments:

```bash
python experiments/run_experiment.py --num-graphs 40 --seed 7 --output-dir outputs
```

Run tests:

```bash
python -m pytest tests
```

## Methodology summary

The experiment generates synthetic recommender inference graphs with operator types such as embedding lookup, feature interaction, normalization, dense layer, and ranking head. Each operator has estimated compute demand, memory demand, and output tensor size.

The baseline assigns each operator to the device that minimizes isolated compute latency while respecting memory when possible. The improved method starts from the baseline placement and performs communication-aware local search. Candidate moves are accepted when they reduce the total objective:

```text
objective = latency_ms + energy_weight * energy_j + memory_penalty
```

Latency includes both per-device compute time and cross-device transfer time along graph edges.

## Example output

After running the experiment, the script writes:

```text
outputs/results.csv
outputs/summary.json
outputs/latency_comparison.png
outputs/energy_comparison.png
```

Typical console output looks like:

```text
Generated 40 synthetic recommender graphs.
Baseline mean latency: 9.83 ms
Improved mean latency: 8.41 ms
Mean latency reduction: 14.4%
Results written to outputs/
```

Exact values can vary with the random seed and graph count.

## Limitations

This is a research prototype. It uses a simplified analytical cost model, synthetic graph generation, and a local-search optimizer. It does not model real device kernels, runtime scheduling queues, cache behavior, PCIe contention, production serving systems, or measured hardware latency.

See [`docs/limitations.md`](docs/limitations.md) for details.

## Future work

Possible extensions include:

- Replace synthetic costs with measured operator traces.
- Add queueing effects for batched inference.
- Add uncertainty-aware placement under workload drift.
- Compare with reinforcement-learning or integer-programming formulations.
- Support graph formats exported from real recommender model tooling.

## Disclaimer

This repository is a focused research prototype for reproducible experimentation. It is not a production deployment framework, does not claim real-world acceleration, and should not be interpreted as evidence of adoption or operational performance.
