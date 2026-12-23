#!/usr/bin/env python3
"""Minimal starter template for integrating a custom RSI harness and/or custom VLM.

Subclasses ``rua_arena.harness.harness_api.BaseHarness`` so ``rua-arena eval-custom``
automatically enforces:
  1. Stage 1 (Dev Practice, K <= 6) with binary completion feedback.
  2. SHA-256 Read-Only Freeze Gate (chmod a-w) before Stage 2.
  3. Stage 2 (Frozen Transfer) with single rollout per canonical split,
     post-episode SHA-256 verification, ProcessMonitor grading, and wall-clock timing.

Offline self-test (no GPU or API key required):
    python examples/custom_harness_template.py --dry-run

Run against a live Isaac Sim server with any OpenAI-compatible or Anthropic model:
    export RUA_API_BASE=http://127.0.0.1:8000/v1   # vLLM / OpenAI / Gemini / OpenRouter
    export RUA_API_KEY=your-key
    rua-arena eval-custom \\
      --adapter examples/custom_harness_template.py:ExampleCustomHarness \\
      --model Qwen/Qwen2.5-VL-72B-Instruct \\
      --sim-url http://127.0.0.1:18200 \\
      --tasks H03_unfold_basket \\
      --out ./eval_outputs/my_custom_run
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running directly via `python examples/custom_harness_template.py` without install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rua_arena.harness.harness_api import (  # noqa: E402
    BaseHarness,
    SimClient,
    freeze_artifacts,
    unfreeze_for_cleanup,
    verify_frozen,
)
from rua_arena.harness.model_backends import VLMClient  # noqa: E402


class ExampleCustomHarness(BaseHarness):
    """Reference RSI harness combining learned Stage 1 notes with a pluggable VLM."""

    name = "example_custom_harness"
    visual_input = "Raw RGB + Pinhole Calib."

    def __init__(
        self,
        *,
        model: str = "gpt-6.3-astra",
        effort: str = "medium",
        api_base: str | None = None,
        api_key_env: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, effort=effort, **kwargs)
        self.vlm = VLMClient.from_env(
            model,
            api_base=api_base,
            api_key_env=api_key_env,
            reasoning_effort=effort,
        )

    def after_practice_feedback(
        self,
        layout: dict[str, Any],
        artifact_dir: Path,
        *,
        success: bool,
        steps: int,
    ) -> None:
        """Update writable Stage 1 artifacts (skills/lessons) from binary Dev feedback."""
        note = artifact_dir / "lessons.md"
        prev = note.read_text(encoding="utf-8") if note.is_file() else "# Stage 1 Lessons\n"
        note.write_text(
            prev + f"- task={layout.get('task')} seed={layout.get('seed')} success={success} steps={steps}\n",
            encoding="utf-8",
        )

    def act_episode(
        self,
        sim: SimClient,
        layout: dict[str, Any],
        artifact_dir: Path,
        *,
        allow_write: bool,
        step_budget: int = 35,
    ) -> None:
        """Replace this stub with your VLM/policy closed-loop control loop."""
        obs = sim.post("/look", {"include_depth": False})
        cam_info = sim.post("/camera_info")
        lessons_file = artifact_dir / "lessons.md"
        learned_notes = lessons_file.read_text(encoding="utf-8") if lessons_file.is_file() else ""

        # Example: query `self.vlm.complete(system_prompt, user_blocks)` using:
        #   - obs["images"] (base64 RGB frames, never depth or simulator GT)
        #   - obs["state"] (allowlisted 6-DoF EEF proprioception)
        #   - cam_info (live intrinsics + cam_to_world extrinsics)
        #   - learned_notes (read-only during Stage 2 when allow_write=False)
        # Then issue atomic actions via:
        #   sim.post("/move", {"arm": "right", "x": ..., "y": ..., "z": ..., "yaw": 0})
        #   sim.post("/gripper", {"arm": "right", "command": "close"})
        _ = (obs, cam_info, learned_notes, layout, allow_write, step_budget)


def main() -> int:
    ap = argparse.ArgumentParser(description="RUA-Arena custom harness template dry-run check.")
    ap.add_argument("--dry-run", action="store_true", help="Verify BaseHarness + SHA-256 freeze offline")
    args = ap.parse_args()

    if not args.dry_run:
        print("Use `rua-arena eval-custom --adapter examples/custom_harness_template.py:ExampleCustomHarness ...`")
        return 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="rua_dry_run_"))
    try:
        harness = ExampleCustomHarness(model="demo-model", api_base="http://127.0.0.1:8000/v1")
        harness.after_practice_feedback({"task": "H03_unfold_basket", "seed": 1}, tmp_dir, success=True, steps=12)
        manifest = freeze_artifacts(tmp_dir)
        verify_frozen(tmp_dir, manifest)
        print(f"[DRY-RUN PASS] Harness={harness.name} provider={harness.vlm.cfg.provider} sealed={manifest}")
    finally:
        unfreeze_for_cleanup(tmp_dir)
        for p in sorted(tmp_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
        tmp_dir.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
