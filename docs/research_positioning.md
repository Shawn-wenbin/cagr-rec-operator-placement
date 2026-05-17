# Research positioning

## Relation to the person’s research or professional field

The background shown in the provided material includes work on cross-accelerator graph optimization for recommender-system inference, adaptive routing optimization, and fairness-aware prediction systems. This prototype is positioned closest to the cross-accelerator recommender inference direction.

The project turns that research theme into a compact implementation: it represents recommender inference as a graph, models heterogeneous accelerator choices, and evaluates how placement decisions affect latency, energy, and communication overhead.

## Practical relevance of the problem

Recommender inference pipelines often combine embedding-heavy, dense-compute-heavy, and interaction-heavy stages. Different stages may benefit from different execution devices. However, splitting a graph across devices can introduce transfer costs. A focused operator-placement experiment is therefore a practical way to study the trade-off between faster compute and communication overhead.

The prototype keeps the scope intentionally small. It does not claim to optimize a real serving stack. Instead, it isolates a concrete systems question that can be tested and reproduced on a laptop.

## Demonstration of technical implementation ability

The repository demonstrates the ability to:

- Translate a systems research idea into a reproducible Python experiment.
- Generate structured graph data for controlled evaluation.
- Implement a baseline method and an improved method.
- Define a cost model with latency, energy, communication, and memory terms.
- Produce metrics and visualizations.
- Document methodology, limitations, and research positioning.

This makes the project suitable as a serious but manageable research prototype rather than a broad product-style solution.
