# Verified Benchmark Results

This directory contains the canonical, 100% trajectory-audited benchmark results reported in the **RUA-Arena** paper (v5.9.3):

| File | Scope | Description |
|---|---|---|
| [`leaderboard_v593.json`](leaderboard_v593.json) | **4,410 episodes** (3 backbones x 7 harnesses x 30 tasks x 7 splits) | Full per-backbone summaries, single-arm vs. bimanual splits, time-aware metrics (`AT-SR(300)`, `AT-SR(600)`, `Time-SPL`, `TTS`), task-clustered 95% bootstrap CIs (10,000 resamples), pairwise significance tests, and `ProcessMonitor` false-positive audit counts (96 FPs rejected across Astra and Neon). |
| [`ablations_table5.json`](ablations_table5.json) | **546 ablation episodes** (13 controlled conditions x 42 eps on 6-domain Astra panel) | Full per-condition and per-task results for Stage 1 budget ($K \in \{0, 2, 4, 6, 10\}$), privileged sensing, Stage 2 freeze/retry/reward controls, inference thinking effort (Low/Medium/High), and cross-paradigm RPent validation, including 36-episode 95% Wilson CIs and 7-harness panel rank correlation ($\tau_b = 0.81$). |

## Instant Table Reproduction

Reproduce paper Tables 2, 3, 4, and 5 offline (zero GPU required):

```bash
python examples/reproduce_paper_tables.py --table all
```

Or via the `rua-arena` CLI:

```bash
rua-arena reproduce-tables --table all
```
