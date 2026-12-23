# Installation & Asset Setup

This guide covers setting up **RUA-Arena** for both **lightweight offline analysis** (table reproduction, metric scoring, manifest inspection, and CI tests without a GPU) and **full physics simulation** (NVIDIA Isaac Sim + optional RGB-only perception servers).

---

## 1. System Prerequisites

### Offline Mode (No GPU Required)
- Python **3.10+** (3.11 recommended)
- Linux or macOS

### Full Physics Simulation Mode (Verified on RTX Blackwell)
- **OS**: Ubuntu 22.04 / 24.04 LTS (verified on Ubuntu 24.04.4 LTS; recommended for Linux `setpriv` OS-kernel isolation)
- **GPU**: NVIDIA RTX GPU with RT Cores (24 GB+ VRAM per concurrent Isaac Sim instance; verified on **NVIDIA RTX PRO 5000 72GB Blackwell** and RTX 4090 / A6000)
- **NVIDIA Driver**: **580+** (verified on `580.126.09`) with **CUDA 12.8** (`torch==2.7.0+cu128`)
- **Simulator**: **NVIDIA Isaac Sim `5.1.0.0`** (`isaacsim==5.1.0.0`) + **Isaac Lab `0.54.3`** + `Python 3.11` (accept EULA via `OMNI_KIT_ACCEPT_EULA=YES`). Note: `isaacsim==5.1.0.0` is required for native RTX Blackwell (`sm_120`) support.
- **System tools**: `git`, `bash`, `ffmpeg`, `util-linux` (`setpriv` on Linux)

---

## 2. Install the `rua-arena` Package

```bash
git clone https://github.com/xwzhang221/RUA-Arena.git
cd RUA-Arena

# Editable install with test/lint tooling
pip install -e ".[dev]"

# Verify offline installation
pytest
rua-arena info
```

---

## 3. Configure Environment Variables

Copy the provided template and customize paths for your workstation or cluster:

```bash
cp .env.example .env
```

Key environment variables resolved by [`rua_arena/config.py`](../rua_arena/config.py):

| Variable | Default | Purpose |
|---|---|---|
| `RUA_ASSETS_ROOT` | `./assets` | Root directory containing OpenUSD scenes, robot URDFs/USDs, object assets, and `e0/all.tsv` |
| `RUA_ISAAC_PYTHON` | `python` | Python executable inside your NVIDIA Isaac Sim conda/venv environment |
| `RUA_MANIFEST_PATH` | `./manifests/public_v5.json` | Path to the verified benchmark manifest |
| `RUA_EXTERNAL_HARNESS_DIR` | `./external_harnesses` | Directory containing upstream RSI harness repositories (optional) |
| `RUA_MODELS_ROOT` | `./models` | Directory holding SAM 3.1, DA3-GIANT, and GraspGenX weights (optional) |
| `RUA_PERCEPTION_URL` | `http://127.0.0.1:18114` | Endpoint of the RGB-only shared perception server |
| `RUA_PERCEPTION_GPU` | `0` | GPU index for running the perception stack |
| `RUA_CODEX_BIN` / `RUA_AGY_BIN` | auto-detected from `PATH` | CLI binary paths for Codex / Antigravity backbones |
| `RUA_PROXY_URL` | *(empty)* | Optional outbound HTTPS proxy if required by your network |

---

## 4. Download & Configure Simulation Assets

The portable OpenUSD simulation asset bundle (~16 GB, 6,151 files covering all 4 robots, 8 scenes, 100 tabletop objects, articulated rule-shift containers, and HDRI lighting) is hosted publicly on Hugging Face at [**XingwuZhang/RUA-Arena-Assets**](https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets):

```bash
pip install -U huggingface_hub
hf download XingwuZhang/RUA-Arena-Assets --repo-type dataset --local-dir ./rua_assets
export RUA_ASSETS_ROOT=$(pwd)/rua_assets
```

The downloaded directory matches the exact layout expected by `RUA_ASSETS_ROOT` (with portable relative paths in `e0/all.tsv` and all articulated asset metadata):

```text
${RUA_ASSETS_ROOT}/
├── e0/
│   └── all.tsv                       # Canonical asset registry (id -> relative USD path)
└── assets/
    ├── robots/                       # Franka, UR5e (+ Robotiq), Dual ARX X5, Dual I2RT YAM
    ├── Robotiq/                      # Robotiq 2F-85 gripper meshes
    ├── artvip/                       # ArtVIP scenes and articulated tabletop objects (`artvip__*`)
    ├── robodojo/                     # Indoor rooms and rigid manipulation objects
    ├── robowild/                     # RoboWild tabletop items (`rw__*`)
    ├── simready/                     # SimReady tabletop props
    ├── allsides/                     # Rigid household objects
    ├── neoworld10k/                  # Articulated household containers (breadbox, etc.)
    ├── realmobility_gtask/           # Articulated rule-shift assets
    ├── realmobility_trash/           # Swing-lid trash bin assets
    └── hdri/                         # HDRI environment lighting maps
```

The four robot kinematics descriptor YAMLs (`franka_descriptor.yaml`, `ur5e_descriptor.yaml`, `x5_descriptor.yaml`, `yam_descriptor.yaml`) are bundled directly inside [`rua_arena/sim/descriptors/`](../rua_arena/sim/descriptors/).

Verify that Isaac Sim boots cleanly on a single GPU:

```bash
export RUA_ASSETS_ROOT=/path/to/rua_assets
export OMNI_KIT_ACCEPT_EULA=YES

cd rua_arena/sim
${RUA_ISAAC_PYTHON} agent_env.py --port 18200 --gpu 0
```

When ready, the server prints `agent_env ready on 18200` and exposes `/health` on `http://127.0.0.1:18200/health`.

---

## 5. Optional: RGB-Only Shared Perception Stack

Five of the six benchmarked adaptive harnesses (**RPent**, **ENPIRE**, **ASPIRE**, **RoboRSI**, and **SEEK**) natively consume RGB-derived perception tools (**SAM 3.1**, **Depth Anything 3**, and/or **GraspGenX**), whereas **EmbodiedEvo** and **Zero-Shot** operate directly on raw RGB and live pinhole calibration.

> **Fairness Guarantee**: All three perception servers accept **only RGB images and camera intrinsics/extrinsics** (never simulator depth or ground-truth state), and their inference latency is fully included in episode wall-clock time.

Install perception dependencies into a dedicated CUDA virtual environment:

```bash
python3 -m venv .venv_perception
source .venv_perception/bin/activate
pip install -r requirements-perception.txt
```

Download the upstream open-weight checkpoints under `${RUA_MODELS_ROOT}`:
- `sam3.1/sam3.1_multiplex.pt` (SAM 3.1 open-vocabulary segmentation)
- `DA3-GIANT/` (Depth Anything 3 monocular/multi-view depth)
- `GraspGenXModel/` (GraspGenX 6-DoF grasp planner + `gripper_models/`)

Launch all three services together on one GPU (~14–16 GB VRAM total):

```bash
RUA_PERCEPTION_GPU=0 \
RUA_PERCEPTION_PYTHON=.venv_perception/bin/python \
RUA_MODELS_ROOT=./models \
bash examples/start_perception_stack.sh
```

Verify health:

```bash
curl -s http://127.0.0.1:18114/health
```

---

## 6. Optional: External RSI Harness Checkouts

To run the official adapters in `rua_arena/harness/external_adapters/`, clone the corresponding upstream repositories under `${RUA_EXTERNAL_HARNESS_DIR}`:

| Directory Name | Upstream RSI Harness | Visual Input |
|---|---|---|
| `RPent` | RPent (Memory-guided primitive recovery) | RGB + SAM 3.1 / DA3 |
| `NVlabs_ENPIRE` | ENPIRE (Regression-gated policy loop) | RGB + SAM 3.1 / DA3 / Grasp |
| `NVlabs_ASPIRE` | ASPIRE (Verified modular skill discovery) | RGB + SAM 3.1 / DA3 / Grasp |
| `EmbodiedEvo` | EmbodiedEvo (Dual-system code evolution) | Raw RGB + Pinhole Calib. |
| `RoboRSI` | RoboRSI (Hierarchical multi-agent skill trees) | RGB + SAM 3.1 / DA3 / Grasp |
| `SEEK` | SEEK (Structured execution knowledge) | RGB + SAM 3.1 |

---

## 7. Troubleshooting

- **`agent_env.py` hangs on first Isaac Sim launch**: First-time RTX shader compilation takes 1–3 minutes; make sure `TMPDIR` and `OPTIX_CACHE_PATH` point to a writable filesystem with >10 GB free space.
- **`setpriv` permission error on Linux**: OS-kernel unprivileged UID dropping (`--reuid=61000..65534`) requires running the host harness orchestrator with permission to drop UIDs (standard inside Docker/Singularity GPU containers running as root). On macOS, `codex_seal.py` automatically falls back to macOS Seatbelt (`sandbox-exec`).
- **Missing Codex / Antigravity credentials**: Set `OPENAI_API_KEY` or place `~/.codex/auth.json` (for Codex-based harnesses) or authenticate via `agy login --no-browser` (for Gemini 4 Neon via sealed `agy`). Never commit credential files to git.
