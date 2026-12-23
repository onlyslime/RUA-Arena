# Security & Anti-Cheat Architecture

Because Robot-Use Agent (RUA) harnesses execute arbitrary Python code during both Stage 1 practice and Stage 2 transfer, **RUA-Arena** enforces defense-in-depth isolation so that no agent can read ground-truth simulator state, access grading predicates, leak cross-task memory, or mutate frozen artifacts during evaluation.

---

## 1. Five Layers of Defense-in-Depth

### Layer 1: Process Separation & `X-RG-Host-Secret` Hidden Verifier
- The Isaac Sim physics process (`rua_arena/sim/agent_env.py`) runs in a separate privileged process from the agent harness.
- The agent communicates strictly through a narrow HTTP JSON-RPC channel (`/look`, `/camera_info`, `/move`, `/gripper`, `/set_compliance`, `/park`).
- Privileged endpoints (`/reset`, `/check`) require the per-run `X-RG-Host-Secret` header held exclusively by the host orchestrator (`run_harness.py`) and stripped from every agent subprocess environment.
- During Stage 2 (`allow_evaluate=False`), calling `/check` from an agent process is hard-rejected; the host invokes `/check` exactly once after episode termination.

### Layer 2: OS-Kernel Confinement (`setpriv` on Linux / Seatbelt on macOS)
- Implemented in [`rua_arena/harness/codex_seal.py`](../rua_arena/harness/codex_seal.py) and [`rua_arena/harness/agy_seal.py`](../rua_arena/harness/agy_seal.py).
- **Linux**: Launches every agent subprocess under `/usr/bin/setpriv --reuid=<61000..65534> --regid=<...> --clear-groups --no-new-privs`, physically preventing the agent UID from reading `rua_arena/sim/`, `manifests/`, host credentials, or other concurrent lanes' `/tmp` workspaces.
- **macOS**: Wraps agent execution inside an OS-kernel Seatbelt (`sandbox-exec`) profile blocking reads of the benchmark repository, real `~/.codex`, and unauthorized `/tmp` directories, and blocking writes outside the episode workspace.
- **Fail-Closed Guarantee**: If neither kernel confinement backend is available, the seal refuses execution rather than silently degrading to full host access.

### Layer 3: Hermetic Environment, Zero-MCP & Zero-Web CLI Seals
- Every episode spawns an ephemeral `0700` HOME directory containing only minimal OAuth credentials (zero user conversations, zero skills/plugins, zero memories).
- **Codex Seal (`codex_seal.py`)**: Locks `web_search="disabled"`, `plugins=false`, `browser_use=false`, `computer_use=false`, `skill_search=false`, `memories=false`, `fast_mode=false`, `ultrafast_mode=false`, and `tool_call_mcp_elicitation=false`.
- **Antigravity Seal (`agy_seal.py` & `agy_responses_bridge.py`)**: Writes an empty `mcp_config.json` (`{"mcpServers": {}}`), passes `--include-default-customizations=false` and `mcp_servers=[]`, denies `mcp(*)`, `read_url(*)`, `execute_url(*)`, `download_url(*)` (plus `command(*)`, `write_file(*)`, `read_file(*)` in pure-VLM `rg-sealed-vlm` mode), and auto-cancels all ACP `request_permission` callbacks.

### Layer 4: SHA-256 Read-Only Artifact Freezing
- Before Stage 2 starts, every file inside the harness's learned artifact directory (`skills/`, `lessons/`, policy scripts, memory JSONs) is hashed with SHA-256 and mounted read-only (`chmod a-w`).
- After every Stage 2 episode, the host recomputes the complete directory tree SHA-256 and fails closed on any unexpected modification, creation, or deletion.
- As demonstrated in our controlled ablations (Figure 6 / Table D.1), disabling this freeze allows test-time writes that artificially inflate OOD SR by **+16.7 percentage points** (`61.1% -> 77.8%`).

### Layer 5: Trajectory-Level Physical Validity Auditing (`ProcessMonitor`)
- [`rua_arena/sim/process_monitor.py`](../rua_arena/sim/process_monitor.py) runs continuously inside the physics loop on every simulation step to catch physically invalid completions that pass final-state checks alone (gripper trapped inside cabinets or wedged on movable doors/drawers, excessive fixture drift or yaw spin, unlatched lid clipping, crushed items, or off-table drops).
- Across the 2,940 GPT-6.3 Astra and Gemini 4 Neon episodes, `ProcessMonitor` rejected **96 physically invalid raw passes (7.6%)** while verifying **100% monitor coverage** across all 1,175 final passes.

---

## 2. Running the Automated Security & Hygiene Tests

Run the offline verification suite anytime via `pytest`:

```bash
pytest tests/test_security_seal.py tests/test_repo_hygiene.py -v
```

These tests verify:
- Environment scrubbing (`RG_HOST_SECRET`, service tier overrides, benchmark `PYTHONPATH` removal)
- Mandatory Codex zero-web / zero-MCP / zero-fast-mode locks
- Antigravity `rg-sealed-vlm` empty `mcp_config.json` and full deny-rule matrix
- SHA-256 Stage 2 freeze tamper detection
- Zero hardcoded cluster paths or credentials across the entire repository
