# Contributing to RUA-Arena

Thank you for your interest in **RUA-Arena**! We welcome new Robot-Use Agent (RUA) and recursive self-improvement (RSI) harness adapters, leaderboard submissions, bug reports, and documentation improvements.

## Submitting a New Harness to the Leaderboard

To keep cross-harness comparisons fair and reproducible, every official leaderboard entry must satisfy the **Practice -> Freeze -> Transfer** contract:

1. **Pinned Backbone and Matched Effort**: Evaluate all 30 task families (210 canonical episodes: 30 Dev + 180 OOD) under a pinned foundation model with matched reasoning effort (default `medium`, fast-decoding disabled).
2. **RGB-Only Observation Policy**: Agents receive only the task instruction (plus reference photo for S05), calibrated front and wrist RGB streams, camera parameters, and joint proprioception. Simulator depth maps, segmentation masks, and ground-truth object poses are strictly prohibited.
3. **Strict Stage 1 Budget and Stage 2 Freeze**: Stage 1 practice is capped at $K = 6$ Dev rollouts per task family (early stop after 2 distinct Dev seeds pass). Prior to Stage 2, all learned artifacts (code, skills, prompts, memory) must be SHA-256 hashed and mounted read-only, with zero test-time writes, retries, or reward feedback.
4. **ProcessMonitor Verification**: All passing trajectories must include complete `ProcessMonitor` trajectory logs with zero physical validity violations (`process_violations == []` and `strict_failed == []`).
5. **Wall-Clock Timing**: Report end-to-end episode wall-clock seconds including VLM thinking time, perception inference, and simulator stepping so `AT-SR(600)`, `Time-SPL`, and `TTS` can be computed identically.

Open a **Leaderboard Submission** issue using the repository template and attach your aggregated JSON summary plus a reproducible harness link.

## Code Quality Guidelines

Before opening a pull request:

```bash
# 1. Install dev dependencies
pip install -e ".[dev]"

# 2. Run the offline unit, manifest, security-seal, and repo-hygiene tests
pytest

# 3. Verify all Python modules compile cleanly
python3 -m compileall -q rua_arena examples tests
```

Please make sure pull requests:
- Never hardcode machine-specific paths, user home directories, or credentials.
- Never weaken OS-kernel sandboxing (`codex_seal.py` / `agy_seal.py`) or `ProcessMonitor` checks.
- Update the relevant documentation under `docs/` whenever CLI flags or protocol details change.
