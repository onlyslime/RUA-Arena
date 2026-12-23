# RUA-Arena Documentation

Welcome to the official user and developer documentation for **RUA-Arena**, a harness-centric benchmark for embodied recursive self-improvement (RSI) in Robot-Use Agents.

## Documentation Map

| Guide | Audience | Summary |
|---|---|---|
| [1. Installation & Asset Setup](installation.md) | All users | Hardware/GPU specs, NVIDIA Isaac Sim setup, Python environments, OpenUSD assets, RGB perception servers, and troubleshooting. |
| [2. Evaluation Protocol, API & Metrics](protocol_and_metrics.md) | All users | Complete rules of *Practice -> Freeze -> Transfer*, 6 OOD axes, JSON-RPC observation/action schema, `ProcessMonitor`, and time-aware scoring formulas. |
| [3. Running Evaluations](running_evaluations.md) | Researchers & evaluators | Step-by-step commands for Zero-Shot, all 6 official RSI harnesses, protocol ablations (Figure 6 / Table D.1), multi-GPU sweeps, and offline table reproduction. |
| [4. Adding Your Own Harness](adding_your_harness.md) | Harness authors | How to integrate a custom RUA/RSI system in 3 steps, walkthrough of `examples/custom_harness_template.py`, and leaderboard submission rules. |
| [5. Task Suite & Scenes Catalog](task_catalog.md) | All users | Detailed catalog of all 30 task families (539 verified instances), 6 capability domains, 4 embodiments, and 8 indoor scenes. |
| [6. Security & Anti-Cheat Architecture](security_and_anticheat.md) | Benchmark auditors | Deep dive into process separation, OS-kernel confinement (`setpriv` / Seatbelt), zero-MCP seals, SHA-256 freezing, and red-team verification. |

## Recommended Reading Paths

- **Reproducing paper numbers offline (no GPU)**: Run `rua-arena reproduce-tables --table all` and see [`results/README.md`](../results/README.md).
- **Evaluating an existing harness on Isaac Sim**: Start with [Installation](installation.md), then [Running Evaluations](running_evaluations.md).
- **Benchmarking your own new RSI harness**: Read [Protocol, API & Metrics](protocol_and_metrics.md) followed by [Adding Your Own Harness](adding_your_harness.md).
