<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="website/assets/rua_arena_logo_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="website/assets/rua_arena_logo.png">
  <img alt="RUA-Arena" src="website/assets/rua_arena_logo.png" width="480">
</picture>

<h2 align="center">RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents</h2>

<h2 align="center"><a href="https://xwzhang221.github.io/RUA-Arena/">Webpage</a> | <a href="https://xwzhang221.github.io/RUA-Arena/doc/">Document</a> | <a href="https://arxiv.org/pdf/2612.37516">Paper</a> | <a href="https://huggingface.co/papers/2612.37516">Hugging Face</a> | <a href="https://xwzhang221.github.io/RUA-Arena/#leaderboard">Leaderboard</a></h2>

</div>

<p align="center">
  <a href="https://xwzhang221.github.io/RUA-Arena/">
    <img src="website/assets/posters/hero_showreel.jpg" alt="RUA-Arena Showreel and Anytime Success Curves" width="100%">
  </a>
</p>

## News

- **December 22, 2026** — Released the [RUA-Arena paper](https://arxiv.org/pdf/2612.37516) ([Hugging Face](https://huggingface.co/papers/2612.37516)), code, [OpenUSD simulation assets](https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets), and [documentation](https://xwzhang221.github.io/RUA-Arena/doc/).

## ✨ Highlights

<p align="center">
  <img src="website/assets/figures/fig1_teaser.png" width="100%" alt="Overview of RUA-Arena">
</p>

<p align="center"><em>Overview of RUA-Arena. RUA-Arena benchmarks recursive self-improvement (RSI) harnesses with a frozen foundation model across 30 contact-rich manipulation families, 539 oracle-verified OpenUSD instances, 4 robot embodiments, 6 controlled distribution shifts, OS-kernel isolation, and time-aware evaluation.</em></p>

> RUA-Arena provides the isolated Isaac Sim JSON-RPC simulator server, 30 task families (539 verified layouts), `ProcessMonitor`, OS-kernel confinement seals, offline scoring and reproduction tools, and adapters for six external RSI harnesses. Download the OpenUSD simulation assets from [Hugging Face](https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets) and configure paths via `RUA_*` environment variables.

- 🔁 **Practice -> Freeze -> Transfer protocol** — holds the foundation model, RGB-only observation interface, and 6-DoF action channel fixed while testing whether learned harness artifacts transfer after SHA-256 read-only freezing.
- 🧭 **Six controlled distribution shifts** — pairs `Dev` with five single-factor axes (`G-Scene`, `G-Obj`, `G-Task`, `G-Instr`, `G-Emb`) plus a simultaneous 5-in-1 compositional split (`G-All`).
- 🧗 **Challenging contact-rich tasks** — 30 single-arm and bimanual families (539 oracle-verified OpenUSD instances) spanning 6 capability domains and 8 furnished indoor scenes.
- 🛡️ **Defense-in-depth anti-cheat isolation** — enforces process separation, host-only `X-RG-Host-Secret` grading, OS-kernel sandboxing (`setpriv` / Seatbelt), zero-web/zero-MCP seals, and continuous `ProcessMonitor` trajectory auditing.
- ⏱️ **Time-aware evaluation (including VLM latency)** — pairs untimed transfer (`OOD Macro SR`, `Gap`, `Retention`, `Delta_RSI`) with wall-clock efficiency (`AT-SR(600)`, `Time-SPL`, `SR@300s`, `TTS`).
- 🤖 **Integrate once, evaluate across 4 robots** — narrow HTTP JSON-RPC interface unifies `Franka Panda`, `UR5e`, `Dual ARX X5`, and `Dual I2RT YAM` for zero-shot cross-embodiment transfer.
- 📊 **Reproducible & leaderboard-ready** — seed-controlled SHA-256 manifest, audited 4,410-episode + 546-ablation results, and one-command `rua-arena reproduce-tables` and `rua-arena score`.

## 📚 Documentation

The [RUA-Arena documentation](https://xwzhang221.github.io/RUA-Arena/doc/) is the canonical reference. Key sections:

| Section | Description |
| :-- | :-- |
| [Usage Overview](https://xwzhang221.github.io/RUA-Arena/doc/#usage/overview) | End-to-end walkthrough of the Practice -> Freeze -> Transfer workflow. |
| [Install & Download](https://xwzhang221.github.io/RUA-Arena/doc/#usage/install-and-download) | Environment setup, Isaac Sim configuration, OpenUSD assets, and RGB perception stack. |
| [Quick Evaluation](https://xwzhang221.github.io/RUA-Arena/doc/#usage/quick-evaluation) | Offline table reproduction, smoke tests, 30-task sweeps, and scoring commands. |
| [Model & Harness Integration](https://xwzhang221.github.io/RUA-Arena/doc/#usage/harness-integration) | Plug in any VLM (OpenAI/Claude/Gemini/vLLM) or custom RSI harness (`BaseHarness`). |
| [RUA-Arena Submission](https://xwzhang221.github.io/RUA-Arena/doc/#usage/submission) | Three submission tracks, `validate-submission` audit CLI, and leaderboard intake. |
| [Simulation Tasks Details](https://xwzhang221.github.io/RUA-Arena/doc/#sim-tasks) | All 30 single-arm and bimanual Isaac Sim families across six capability domains. |
| [Configurations](https://xwzhang221.github.io/RUA-Arena/doc/#usage/configurations) | `RUA_*` environment variables, model providers, manifest schema, and budgets. |
| [Common Issues](https://xwzhang221.github.io/RUA-Arena/doc/#common-issue) | Troubleshooting for Isaac Sim startup, `setpriv` seals, SHA-256 checks, and VRAM. |

## 🗂️ Repository Structure

```text
rua_arena/sim/         Isaac Sim JSON-RPC server, 4-robot IK, 30 tasks, ProcessMonitor
rua_arena/perception/  RGB-only perception stack (SAM 3.1, DA3-GIANT, GraspGenX)
rua_arena/harness/     Practice -> Freeze -> Transfer runner, OS seals, 6 RSI adapters
manifests/             SHA-256 verified 30-family / 539-instance manifest (public_v5.json)
results/               4,410-episode leaderboard and 546-episode ablation JSONs
examples/              custom harness template, table reproduction, perception launcher
tests/                 offline test suite (manifest, metrics, security seals, hygiene)
website/               project webpage and online documentation wiki (website/doc/)
```

## 🔌 Model & Harness Integration

RUA-Arena supports evaluating **any foundation model** (OpenAI-compatible APIs, local vLLM/SGLang/Ollama, Gemini, Anthropic Claude, Codex, Antigravity) and **any custom RSI harness** without modifying the simulator:

```text
rua_arena/harness/model_backends.py   # Pluggable VLMClient (OpenAI-compat, Anthropic, vLLM)
rua_arena/harness/harness_api.py      # BaseHarness + `rua-arena eval-custom` runner
examples/custom_harness_template.py   # Minimal Practice -> Freeze -> Transfer starter
POST /look | /camera_info | /move | /gripper | /set_compliance | /park
```

Subclass `BaseHarness` and run `rua-arena eval-custom --adapter <file.py:Class>` (or point `--api-base` at any Vision API) to enforce Stage 1 (`K <= 6`), SHA-256 read-only freezing, and Stage 2 single-rollout grading automatically. See [Model & Harness Integration](https://xwzhang221.github.io/RUA-Arena/doc/#usage/harness-integration).

## 🏆 Leaderboard

View live rankings on the [RUA-Arena Leaderboard](https://xwzhang221.github.io/RUA-Arena/#leaderboard).

**Main Benchmark (4,410 Episodes).** All seven harnesses (`EmbodiedEvo`, `RPent`, `ENPIRE`, `RoboRSI`, `ASPIRE`, `SEEK`, and `Zero-Shot`) are evaluated across 30 task families (210 canonical episodes per harness) on three pinned foundation models (`GPT-6.3 Astra`, `Gemini 4 Neon`, `GPT-6-Luna`) at matched `medium` reasoning effort, alongside 546 audited protocol ablation episodes. Run `rua-arena reproduce-tables --table all` to reproduce all benchmark summary tables offline from `results/`.

**Submission & Verification.** Submissions are open for new foundation models (Track A), new RSI harnesses (Track B), and custom model+harness systems (Track C). Validate any run locally with `rua-arena validate-submission <run_dir>` before opening a PR and leaderboard issue; see [RUA-Arena Submission](https://xwzhang221.github.io/RUA-Arena/doc/#usage/submission).

## 📝 Citation

```bibtex
@misc{zhang2026ruaarenabenchmarkingrecursiveselfimprovement,
      title={RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents},
      author={Xingwu Zhang and Jingyi Zhang and Yuxi Wei and Fan Feng and Duanyang Du and Changxu Wei and Zhiyu Zheng and Dongzhou Cheng and Xiaojuan Qi and Jiangning Zhang and Jiaxing Huang},
      year={2026},
      eprint={2612.37516},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.37516},
}
```

## 🙏 Acknowledgements

RUA-Arena builds on [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim) and [Isaac Lab](https://github.com/isaac-sim/IsaacLab). We thank the authors and maintainers for their open-source contributions to the robotics community.

## ⚖️ License

Released under the [Apache 2.0 License](LICENSE).

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Sim 5.1" src="https://img.shields.io/badge/Isaac_Sim-5.1-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="30 Tasks | 539 Layouts" src="https://img.shields.io/badge/Tasks-30_Families_%7C_539_Layouts-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
