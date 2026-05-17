# Limitations

This repository is intentionally narrow and lightweight.

## Synthetic data

The graphs are synthetic and do not come from measured production recommender models. The operator categories and graph shapes are designed to be plausible enough for algorithm experimentation, but they should not be treated as traces from a deployed system.

## Simplified cost model

The latency and energy functions are analytical approximations. They do not model:

- Kernel launch overhead.
- Cache effects.
- Dynamic batching.
- Queueing delay.
- Device contention.
- Runtime scheduling overhead.
- PCIe or interconnect topology details.
- Operator fusion.
- Quantization behavior.
- Real accelerator compiler behavior.

## Optimizer scope

The improved method is deterministic local search. It can get stuck in local optima and is not intended to represent the best possible solution. It is included because it is understandable, reproducible, and appropriate for a laptop-scale research prototype.

## Evaluation scope

The evaluation demonstrates relative behavior under the prototype cost model. It does not prove real hardware speedup.

## Future work

Useful next steps include measured traces, more realistic graph import formats, richer scheduling constraints, batched request modeling, and comparison with integer programming or reinforcement learning approaches.
