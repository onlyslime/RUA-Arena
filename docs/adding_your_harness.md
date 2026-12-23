# Adding Your Own Harness

RUA-Arena is designed so any new Robot-Use Agent (RUA) or recursive self-improvement (RSI) harness can be benchmarked cleanly without modifying the simulator or task checkers.

---

## 1. The 3-Step Integration Contract

To integrate a new harness, implement three lifecycle phases around RUA-Arena's HTTP JSON-RPC simulator (`rua_arena/sim/agent_env.py`):

1. **Stage 1 (Dev Practice, $K \le 6$)**:
   - Reset the simulator on `Dev` seeds with `allow_evaluate=True`.
   - Run your agent loop using **only** `/look` (`include_depth: false`), `/camera_info`, `/move`, `/gripper`, `/set_compliance`, and `/park` within the 35-step budget.
   - Read binary completion feedback from `/check` after each practice trial and let your harness update its workspace artifacts (code, skills, prompts, or memory). Stop early if two distinct `Dev` seeds pass.
2. **Freeze Gate (Read-Only SHA-256 Seal)**:
   - Hash every file inside your harness's learned artifact directory with SHA-256 and `chmod a-w` all artifact files and subdirectories.
3. **Stage 2 (Frozen Zero-Shot Transfer)**:
   - For each of the 7 canonical splits (`Dev`, `G-Scene`, `G-Obj`, `G-Task`, `G-Instr`, `G-Emb`, `G-All`), spawn a fresh episode workspace, reset the simulator with `allow_evaluate=False`, run **one** autonomous closed-loop rollout (max 35 steps), assert the artifact SHA-256 tree is unchanged, and record the host-side `/check` result and end-to-end wall-clock seconds.

---

## 2. Starter Template Walkthrough

A minimal, self-contained runnable implementation is provided in [`examples/custom_harness_template.py`](../examples/custom_harness_template.py).

Test the SHA-256 freeze and tamper-detection logic offline first:

```bash
python examples/custom_harness_template.py --dry-run
```

Expected output:

```text
[DRY-RUN PASS] Sealed 1 artifact file(s): {'skills.py': '...'}
```

Then point it at a running `agent_env.py` simulator instance and replace `run_policy_episode(...)` with your agent's observation-to-action loop:

```python
def run_policy_episode(sim: SimClient, artifact_dir: Path, *, allow_write: bool, step_budget: int = 35) -> int:
    obs = sim.post("/look", {"include_depth": False})
    cam_info = sim.post("/camera_info")
    # 1. Load frozen skills/memory from `artifact_dir` (read-only when allow_write=False)
    # 2. Query your pinned VLM backbone using obs["images"] (RGB only) + obs["state"] + cam_info
    # 3. Execute atomic actions via sim.post("/move", ...), sim.post("/gripper", ...), etc.
    ...
```

---

## 3. Using the Optional RGB-Only Perception Server

If your harness natively uses open-vocabulary segmentation, monocular depth, or 6-DoF grasp proposals, you may call the shared RGB-only perception server (`RUA_PERCEPTION_URL`, default `http://127.0.0.1:18114`):

- **Allowed**: Any perception model whose sole runtime inputs are the RGB frames and camera calibration returned by `/look` and `/camera_info`, with inference time included inside episode wall-clock duration.
- **Disallowed**: Simulator ground-truth depth buffers, simulator segmentation masks, simulator object poses, or any direct USD/Isaac Sim introspection.

---

## 4. Anti-Cheat & Reproducibility Checklist

Before submitting your harness to the official leaderboard, confirm every item:

- [ ] **Pinned Model & Effort**: Exact model identifier and matched reasoning effort (`medium`, fast mode disabled).
- [ ] **Strict Isolation**: Agent subprocess runs in a fresh OS-isolated workspace with no web access, no MCP servers, no cross-task state, and no read access to `rua_arena/sim/` or `manifests/`.
- [ ] **No Test-Time Leakage**: `allow_evaluate=False` in Stage 2; host holds `RG_HOST_SECRET` and strips it from the agent's environment.
- [ ] **Zero Stage 2 Writes or Retries**: Single autonomous rollout per canonical split; SHA-256 hash verified identical after every episode.
- [ ] **ProcessMonitor Verified**: All passing episodes contain valid `ProcessMonitor` logs with `process_violations == []` and `strict_failed == []`.
- [ ] **Full Wall-Clock Accounting**: `wall_seconds` includes VLM thinking latency, perception inference, code execution, and simulator stepping.

When ready, open a **[Leaderboard Submission](../.github/ISSUE_TEMPLATE/leaderboard_submission.yml)** issue on GitHub!
