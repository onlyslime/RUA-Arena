# Evaluation Protocol, Interface & Metrics

This document specifies the exact evaluation protocol, observation/action JSON-RPC API, physical trajectory validity checks, and mathematical definitions of all metrics reported in **RUA-Arena**.

---

## 1. The *Practice -> Freeze -> Transfer* Paradigm

RUA-Arena holds the foundation model, observation interface, action interface, and episode budgets fixed while treating the **software harness** as the experimental variable:

1. **Stage 1 (Development Practice)**:
   - Each adaptive harness practices on the `Dev` split of a task family with a fixed budget of **$K = 6$ rollouts per family** (stopping early once two distinct `Dev` seeds pass).
   - Binary completion feedback (`success` / `score`) is permitted after each practice trial so the harness may edit control code, synthesize reusable skills, or record episodic lessons. Foundation model weights remain completely frozen.
   - Stateless **Zero-Shot** skips Stage 1 entirely and proceeds directly to Stage 2.
2. **Freeze Gate (SHA-256 Artifact Seal)**:
   - Immediately after Stage 1, every harness artifact (code, skills, prompts, memory stores) is hashed with **SHA-256** and mounted read-only (`chmod a-w`).
   - After every Stage 2 episode, the evaluator recomputes the full tree digest and fails closed if any file was created, modified, or deleted.
3. **Stage 2 (Frozen Zero-Shot Transfer)**:
   - The frozen harness executes **one autonomous closed-loop rollout** on the canonical `Dev` instance and on each of the **six held-out OOD splits** (`G-Scene`, `G-Obj`, `G-Task`, `G-Instr`, `G-Emb`, `G-All`), totaling **7 canonical episodes per family** (210 episodes across all 30 families).
   - Test-time reward feedback, resets/retries, and persistent writes are strictly disabled (`allow_evaluate=False`).

---

## 2. Six Controlled Generalization Axes

| Split Key | Axis | What Changes Relative to `Dev` | Verified Instances |
|---|---|---|---:|
| `Dev` | In-Distribution | Development room (`dev_wood`), source robot (`Franka` / `Dual ARX X5`), standard objects & instructions | 81 |
| `G-Scene` | Scene Shift | Held-out furnished indoor room (new table height, surface texture, lighting, clutter) | 74 |
| `G-Obj` | Object Shift | Unseen target items / containers of different geometry, scale, and material | 74 |
| `G-Task` | Task Rule Shift | Altered task goal or physical mechanism in the same workspace (e.g., retrieve vs. store, fragile barrier, fan vs. lamp) | 74 |
| `G-Instr` | Instruction Shift | Rewritten instruction across 3 tiers: **I1** direct lexical paraphrase (30 canonical slot-0), **I2** goal-oriented intent (28 hidden pool), **I3** indirect reference (23 hidden pool) | 81 |
| `G-Emb` | Embodiment Shift | Cross-robot transfer: **Franka Panda -> UR5e** (single-arm) and **Dual ARX X5 -> Dual I2RT YAM** (bimanual) | 81 |
| `G-All` | Compositional (5-in-1) | Simultaneous application of all five shifts above | 74 |

- **Public Canonical Leaderboard**: 210 instances (`paired_id_slot == 0`: 30 `Dev` + 180 `OOD`).
- **Additional Practice & Hidden OOD Pool**: 329 additional oracle-verified instances (51 extra `Dev` layouts for Stage 1 practice + 278 hidden held-out OOD layouts).

---

## 3. Observation & Action JSON-RPC Interface

Every agent interacts with the privileged simulator process (`rua_arena/sim/agent_env.py`) exclusively through a narrow HTTP JSON-RPC channel (also wrapped as a CLI in `rua_arena/harness/rg_cli.py`):

### Agent-Permitted Endpoints

| Endpoint | Request Payload | Returns |
|---|---|---|
| `POST /look` | `{"include_depth": false}` | Base64 RGB images (`640x480` front + wrist cameras) and allowlisted EEF proprioception (`x, y, z, roll, pitch, yaw, opening_cm, compliance`) |
| `POST /camera_info` | `{}` | Live camera intrinsics (`fx, fy, cx, cy, K`) and `4x4` `cam_to_world` extrinsics (USD/OpenGL convention: `+X` right, `+Y` up, `-Z` forward) |
| `POST /move` | `{"arm": "right"\|"left", "x": ..., "y": ..., "z": ..., "roll": 0, "pitch": 0, "yaw": 0, "speed": 1.0}` | Executes IK + impedance trajectory to 6-DoF EEF pose target; returns updated EEF state and `steps_used` |
| `POST /gripper` | `{"arm": "right"\|"left", "command": "open"\|"close", "width_cm": ...}` | Opens or closes the gripper; returns contact/opening feedback and `steps_used` |
| `POST /set_compliance` | `{"arm": "right"\|"left", "scale": 0.1..1.0}` | Adjusts impedance stiffness for force-sensitive manipulation |
| `POST /park` | `{"arm": "right"\|"left"}` | Retracts arm to safe neutral clearance pose |

### Host-Only Privileged Endpoints (Requires `X-RG-Host-Secret`)

| Endpoint | Purpose |
|---|---|
| `POST /reset` | Initializes a task layout (`task`, `subset`, `seed`, `allow_evaluate`) and resets `ProcessMonitor` |
| `POST /check` | Evaluates deterministic final-state predicates + full `ProcessMonitor` trajectory history (agent access blocked in Stage 2) |

### Episode Budgets
- **Action Step Cap**: **35** end-effector commands per episode.
- **Wall-Clock Ceiling**: **720 s** (GPT-6.3 Astra) / **1,080 s** (Gemini 4 Neon, accommodating slower API serving latency).

---

## 4. Trajectory-Level Physical Verification (`ProcessMonitor`)

Deterministic final-state checks alone cannot catch physically invalid shortcuts. [`rua_arena/sim/process_monitor.py`](../rua_arena/sim/process_monitor.py) samples rigid-body poses and gripper contacts continuously throughout every simulation step and rejects completions exhibiting:
- **Gripper Entanglement / Carcass Intrusion**: Gripper left inside cabinet interiors or wedged against movable doors/drawers.
- **Excessive Fixture Drift or Yaw Spin**: Heavy fixtures (cabinets, drawers, laptop bases, toolboxes, lamp bases) dragged or spun beyond physical tolerances.
- **Unlatched Lid Clipping**: Forcing a latched container (e.g., toolbox S15) open without unlatching its clasps.
- **Off-Table Drops / Crushing / Knock-Overs**: Target or passive objects knocked off the table or crushed flat.

Across the 2,940 GPT-6.3 Astra and Gemini 4 Neon episodes, `ProcessMonitor` caught and rejected **96 physically invalid raw passes** (41 Astra + 55 Neon = 7.6% of raw passes), and all 1,175 verified passes passed 100% monitor coverage checks.

---

## 5. Evaluation Metrics

Let $\mathcal{F}$ denote the 30 task families and $\mathcal{A}$ the 6 OOD splits. For a harness $h$ and stateless Zero-Shot baseline $h_0$:

### Transfer & Generalization Metrics
- **Per-Split Success Rate**:
  $$\mathrm{SR}_a(h) = \frac{1}{|\mathcal{F}|}\sum_{f \in \mathcal{F}} s_{f,a}(h) \times 100\%$$
- **OOD Macro SR** (Primary Leaderboard Metric):
  $$\mathrm{SR}_{\mathrm{OOD}}(h) = \frac{1}{|\mathcal{A}|}\sum_{a \in \mathcal{A}} \mathrm{SR}_a(h)$$
- **Overfit Gap** (pp): $\mathrm{Gap}(h) = \mathrm{SR}_{\mathrm{Dev}}(h) - \mathrm{SR}_{\mathrm{OOD}}(h)$
- **Retention** (%): $\mathrm{Ret}(h) = \frac{\mathrm{SR}_{\mathrm{OOD}}(h)}{\mathrm{SR}_{\mathrm{Dev}}(h)} \times 100\%$ (computed from exact integer pass ratios, rounded half-up)
- **Net RSI Transfer Gain** (pp): $\Delta_{\mathrm{RSI}}(h) = \mathrm{SR}_{\mathrm{OOD}}(h) - \mathrm{SR}_{\mathrm{OOD}}(h_0)$
- **OOD Score (0–100)**: Macro-average of deterministic sub-goal completion scores across the 180 OOD episodes.

### Time-Aware Efficiency Metrics (Including VLM Thinking Latency)
Let $t_{\mathrm{wall}}$ be total end-to-end episode wall-clock seconds (VLM reasoning + perception inference + simulator physics) and $\mathrm{SR} \in \{0, 1\}$ be binary verified completion:
- **Anytime Success Area** ($\mathrm{AT\text{-}SR}(T_{\max})$, primary $T_{\max} = 600\text{ s}$, strict $300\text{ s}$):
  $$\mathrm{AT\text{-}SR}(T_{\max}) = 100 \cdot \mathrm{SR} \cdot \max\!\left(0,\, 1 - \frac{t_{\mathrm{wall}}}{T_{\max}}\right)$$
- **Time-Weighted Efficiency** ($\mathrm{Time\text{-}SPL}$ / $\mathrm{SPL}_t$, with $T_{\mathrm{ref}} = 120\text{ s}$ single-arm, $180\text{ s}$ bimanual):
  $$\mathrm{SPL}_t = 100 \cdot \mathrm{SR} \cdot \frac{T_{\mathrm{ref}}}{\max(T_{\mathrm{ref}},\, t_{\mathrm{wall}})}$$
- **Deadline-Constrained Success** ($\mathrm{SR}@t$): Fraction of episodes solved within $t$ wall-clock seconds.
- **Time-to-Success** ($\mathrm{TTS}$): $\sum_i t_{\mathrm{wall},i} / \sum_i \mathrm{SR}_i$ (total wall-clock seconds expended per successful episode).

### Statistical Uncertainty
All main leaderboard confidence intervals and pairwise $p$-values use **task-clustered paired bootstrap resampling** ($10{,}000$ resamples over the $N = 30$ task families, two-sided $p$-values). Controlled 6-domain ablation rows report 36-episode **95% Wilson confidence intervals**.
