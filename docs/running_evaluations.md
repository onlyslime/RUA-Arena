# Running Evaluations

This guide provides step-by-step commands for reproducing published paper tables, running single-task smoke tests, evaluating all seven harnesses across the 30-task benchmark, and scoring new evaluation runs.

---

## 1. Offline Verification & Table Reproduction (No GPU)

Before spinning up Isaac Sim, verify your local setup and inspect all published tables offline:

```bash
# Check resolved paths, manifest SHA-256, and CLI detection
rua-arena info

# List all 30 task families (filterable by --arm single|dual and --domain)
rua-arena list-tasks
rua-arena list-tasks --arm dual --domain Compliant

# List all 7 benchmarked systems
rua-arena list-harnesses

# Reproduce paper Tables 2, 3, 4, and 5 from results/*.json
rua-arena reproduce-tables --table all
```

---

## 2. Running Pure VLM Zero-Shot

`zero_shot` requires **no Stage 1 practice** and **no perception server** (raw RGB + pinhole calibration only):

### Single-Task Smoke Test (GPT-6.3 Astra)

```bash
export RUA_ASSETS_ROOT=/path/to/rua_assets
export RUA_ISAAC_PYTHON=/path/to/isaac_env/bin/python

rua-arena eval \
  --harness zero_shot \
  --model gpt-6.3-astra \
  --effort medium \
  --suite manifests/public_v5.json \
  --task H03_unfold_basket \
  --ssh-host local \
  --gpu 0 \
  --out ./eval_outputs/astra_zs_smoke
```

### Evaluating Additional Tasks

`rua-arena eval` takes one `--task` per invocation. Choose a task key from
`rua-arena list-tasks` and use a separate `--out` directory for each task.
Run `rua-arena eval --help` for subset selection and episode limits.

To evaluate **Gemini 4 Neon** via the sealed Antigravity ACP bridge (`rg-sealed-vlm`, zero MCP, `thought_level=medium`), pass `--model gemini-4-neon-medium` with `RUA_AGY_BIN` pointing to `agy`.

---

## 3. Running the Six Adaptive RSI Harnesses

Each adaptive harness runs **Stage 1 ($K=6$ Dev practice)** -> **SHA-256 Freeze** -> **Stage 2 (7 canonical splits)**.

### Step A: Start the RGB-Only Shared Perception Stack (Required by 5 Harnesses)

For **RPent**, **ENPIRE**, **ASPIRE**, **RoboRSI**, and **SEEK**, start the RGB-only perception stack on a dedicated GPU first:

```bash
RUA_PERCEPTION_GPU=0 \
RUA_PERCEPTION_PYTHON=.venv_perception/bin/python \
RUA_MODELS_ROOT=./models \
bash examples/start_perception_stack.sh
```

> **Note**: **EmbodiedEvo** and **Zero-Shot** operate directly on raw RGB + live pinhole calibration and do **not** require the perception server.

### Step B: Invoke an Official Harness Adapter

All six official adapters live under `rua_arena/harness/external_adapters/`:

| Harness | Adapter Entrypoint | Visual Input |
|---|---|---|
| **EmbodiedEvo** | `rua_arena/harness/external_adapters/run_embodiedevo_roborsigen.py` | Raw RGB + Pinhole Calib. |
| **RPent** | `rua_arena/harness/external_adapters/run_rpent_roborsigen.py` | RGB + SAM 3.1 / DA3 |
| **ENPIRE** | `rua_arena/harness/external_adapters/run_enpire_roborsigen.py` | RGB + SAM 3.1 / DA3 / Grasp |
| **ASPIRE** | `rua_arena/harness/external_adapters/aspire_roborsigen.py` | RGB + SAM 3.1 / DA3 / Grasp |
| **RoboRSI** | `rua_arena/harness/external_adapters/run_roborsi_roborsigen.py` | RGB + SAM 3.1 / DA3 / Grasp |
| **SEEK** | `rua_arena/harness/external_adapters/run_seek_roborsigen.py` | RGB + SAM 3.1 |

Example running **EmbodiedEvo** on a single task family (`H03_unfold_basket`):

```bash
export RUA_ASSETS_ROOT=/path/to/rua_assets
export RUA_ISAAC_PYTHON=/path/to/isaac_env/bin/python
export RUA_EXTERNAL_HARNESS_DIR=./external_harnesses

python rua_arena/harness/external_adapters/run_embodiedevo_roborsigen.py \
  --suite manifests/public_v5.json \
  --task H03_unfold_basket \
  --model gpt-6.3-astra \
  --effort medium \
  --ssh-host local \
  --gpu 0 \
  --out ./eval_outputs/astra_embodiedevo/H03_unfold_basket
```

Example running **RPent** with the shared RGB perception server:

```bash
export RUA_PERCEPTION_URL=http://127.0.0.1:18114

python rua_arena/harness/external_adapters/run_rpent_roborsigen.py \
  --suite manifests/public_v5.json \
  --task H03_unfold_basket \
  --model gpt-6.3-astra \
  --effort medium \
  --ssh-host local \
  --gpu 1 \
  --out ./eval_outputs/astra_rpent/H03_unfold_basket
```

---

## 4. Output Directory Structure

Every `(harness, task)` evaluation directory writes structured, auditable artifacts:

```text
eval_outputs/<run>/<harness>/<task>/
├── dev_rsi_summary.json          # Stage 1 practice rollouts used, mastery status, SHA-256 freeze manifest
├── frozen_harness/               # Read-only sealed Stage 1 artifacts (skills, code, memory, lessons)
├── results.jsonl                 # Canonical 7-split Stage 2 records (Dev + 6 OOD axes)
├── eval_Dev_00/
│   ├── agent.log                 # Complete agent thought/action transcript
│   ├── result.json               # Deterministic final check + full ProcessMonitor trajectory report
│   └── obs/                      # Saved per-turn front and wrist RGB frames (`t00_front.png`, ...)
├── eval_G-Scene_00/
├── eval_G-Obj_00/
├── eval_G-Task_00/
├── eval_G-Instr_00/
├── eval_G-Emb_00/
└── eval_G-All_00/
```

---

## 5. Scoring, Comparison & Auditing

Compare success rates from one or more JSONL files and audit a run directory:

```bash
# Repeat --jsonl NAME=PATH to compare runs in the same table
rua-arena score --jsonl zero_shot=./eval_outputs/astra_zs_smoke/results.jsonl --out scores.md

# For a smoke test, allow fewer than 210 episodes
rua-arena validate-submission --allow-partial ./eval_outputs/astra_zs_smoke
```

### Mandatory Post-Run Audit Checklist

Before reporting numbers or submitting to the leaderboard, confirm all four invariants:
1. **Zero missing episodes**: All 210 canonical episodes (`30 tasks x 7 splits`) present in `results.jsonl`.
2. **100% `ProcessMonitor` coverage**: Every passing episode's `result.json` has non-empty `process_diag.monitor_samples`, `process_violations == []`, and `strict_failed == []`.
3. **Zero freeze violations**: Post-episode SHA-256 hashes match `frozen_harness` across every Stage 2 split.
4. **Matched inference configuration**: Confirmed pinned backbone slug, matched `medium` reasoning effort, and fast-decoding modes disabled.

---

## 6. Balanced 6-Domain Ablation Panel

To iterate rapidly on protocol or hyperparameter ablations before committing to a full 30-task sweep, RUA-Arena defines a **balanced 6-domain panel** (3 single-arm + 3 bimanual = 42 episodes/condition; Kendall $\tau_b = 0.81$ vs. the full 30-task Astra ranking):

| Domain | Task ID | Task Key | Arm |
|---|---|---|---|
| Articulated | S02 | `H03_unfold_basket` | Single |
| Spatial Alignment | S11 | `H22_cutlery_align` | Single |
| Semantic Sorting | S13 | `H26_trash_bin_dispose` | Single |
| Compliant | D01 | `D2_notebook_from_stack` | Bimanual |
| Bimanual Transport | D05 | `D25_bimanual_tray_carry` | Bimanual |
| Detour / Occlusion | D13 | `D33_bimanual_sweep_dustpan` | Bimanual |
