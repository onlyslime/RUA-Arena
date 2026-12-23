"""Official NVlabs/ENPIRE (arXiv:2606.19980) Adapter for RoboRSI-Gen.

Connects the real upstream `NVlabs/ENPIRE` runtime (`enpire.env.forge.loop.TrialRunner`,
`ArtifactStore`, `StepResult`, `VerificationResult`) and official
`enpire/policy/autoresearch_instruction.md` contract to RoboRSI-Gen's `agent_env.py`
HTTP server under the strict NO-DEPTH, NO-GT observation contract.

Dev-Scene Evolution -> Frozen OOD Transfer Protocol:
  1. Phase 1 (Dev Auto-Research): Agent follows ENPIRE's official Auto-Research Contract
     (falsifiable hypothesis -> minimal policy code diff -> Dev station trials via
     `TrialRunner` -> regression gate -> keep/revert) strictly on `dev_wood`/`dev_living`.
  2. Freeze: Lock `frozen_enpire_policy/` (hypothesis log + winning policy script).
  3. Phase 2 (Zero-Shot OOD Transfer): Evaluate the frozen policy across G-Scene, G-Obj,
     G-Task, G-Instr, G-Emb, and G-All via ENPIRE's `TrialRunner` & `ArtifactStore`.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EVOBENCH = Path(__file__).resolve().parents[3]
ENPIRE_ROOT = Path(os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(EVOBENCH / "external_harnesses"))) / "NVlabs_ENPIRE"
if str(ENPIRE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENPIRE_ROOT))

from enpire.env.forge.artifacts import ArtifactStore
from enpire.env.forge.interface import StepResult, VerificationResult
from enpire.env.forge.loop import TrialRunner


def _http_post(port: int, endpoint: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class RoboRSIGenEnpireEnvironment:
    """Upstream ENPIRE-compatible Environment wrapping RoboRSI-Gen `agent_env.py`.

    Enforces strict NO-DEPTH, NO-GT policy:
      - `include_depth=False` on every observation call
      - Exposes only RGB PNG paths, live pinhole `camera_intrinsics`, live 4x4 `camera_poses`,
        proprioceptive `state`, `instruction`, and (for H06) per-scene `goal_photo`.
      - Read-only `verify()` delegating exclusively to `agent_env.py /check`.
    """

    def __init__(
        self,
        *,
        port: int,
        task: str,
        variant: str = "dev",
        scene: str = "dev_wood",
        instruction: str | None = None,
        step_budget: int = 35,
        obs_dir: Path | str = "obs",
        robot: str | None = None,
    ):
        self.port = int(port)
        self.task = task
        self.variant = variant
        self.scene = scene
        self.instruction_override = instruction
        self.robot_override = robot
        self.step_budget = int(step_budget)
        self.host_secret = str(__import__('os').environ.get('RG_HOST_SECRET', '') or '')
        self.obs_dir = Path(obs_dir)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self._step_idx = 0
        self._instruction = ""
        self._arms: list[str] = []
        self._cameras: list[str] = []
        self._goal_photo_path: str | None = None
        self._last_verify: dict[str, Any] | None = None

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        self._step_idx = 0
        self._last_verify = None
        body: dict[str, Any] = {
            "task": self.task,
            "variant": self.variant,
            "seed": int(seed or 0),
            "allow_evaluate": bool(getattr(self, "allow_evaluate", False)),
            "scene": self.scene,
            "step_budget": self.step_budget,
        }
        if self.robot_override:
            body["robot"] = self.robot_override
        if self.instruction_override:
            body["instruction"] = self.instruction_override
        if self.host_secret:
            body["host_secret"] = self.host_secret
        res = _http_post(self.port, "reset", body)
        if "error" in res:
            raise RuntimeError(f"RoboRSI-Gen reset error: {res['error']}")
        self._instruction = res.get("instruction", "")
        self._arms = list(res.get("arms", []))
        self._cameras = list(res.get("cameras", []))
        if res.get("goal_photo"):
            gp = self.obs_dir / "goal_photo.png"
            gp.write_bytes(base64.b64decode(res["goal_photo"]))
            self._goal_photo_path = str(gp)
        else:
            self._goal_photo_path = None
        return self.observe()

    def observe(self) -> dict[str, Any]:
        look = _http_post(self.port, "look", {"include_depth": False})
        cam_info = _http_post(self.port, "camera_info", {}).get("cameras", {})
        img_paths: dict[str, str] = {}
        for cam, b64_png in (look.get("images") or {}).items():
            p = self.obs_dir / f"step_{self._step_idx:03d}_{cam}.png"
            p.write_bytes(base64.b64decode(b64_png))
            img_paths[cam] = str(p)
        obs: dict[str, Any] = {
            "step_idx": self._step_idx,
            "step_budget": self.step_budget,
            "instruction": self._instruction,
            "arms": self._arms,
            "cameras": self._cameras,
            "rgb_paths": img_paths,
            "camera_intrinsics": {
                k: {kk: v[kk] for kk in ("width", "height", "fx", "fy", "cx", "cy")}
                for k, v in cam_info.items()
            },
            "camera_poses": {k: v["cam_to_world"] for k, v in cam_info.items()},
            "state": look.get("state", {}),
            "depth": None,  # Strictly forbidden in RoboRSI-Gen
        }
        if self._goal_photo_path:
            obs["goal_photo_path"] = self._goal_photo_path
        return obs

    def step(self, action: dict[str, Any]) -> StepResult:
        """Execute one ENPIRE action dict: {'op': 'move'|'gripper'|'set_compliance'|'park'|'done', ...}."""
        op = str(action.get("op", "")).lower()
        if op == "done":
            return StepResult(observation=self.observe(), reward=0.0, terminated=True, info={"op": "done"})
        payload = {k: v for k, v in action.items() if k != "op"}
        if op == "move":
            out = _http_post(self.port, "move", payload)
        elif op == "gripper":
            out = _http_post(self.port, "gripper", payload)
        elif op in ("compliance", "set_compliance"):
            out = _http_post(self.port, "set_compliance", payload)
        elif op == "park":
            out = _http_post(self.port, "park", payload)
        else:
            raise ValueError(f"Unsupported ENPIRE RoboRSI-Gen action op: {op!r}")
        self._step_idx += 1
        terminated = self._step_idx >= self.step_budget
        return StepResult(
            observation=self.observe(),
            reward=0.0,
            terminated=terminated,
            info={"op": op, "transition": {k: v for k, v in out.items() if k != "images"}},
        )

    def verify(self) -> VerificationResult:
        _chk_body = {"host_secret": self.host_secret} if self.host_secret else {}
        chk = _http_post(self.port, "check", _chk_body)
        if not isinstance(chk, dict) or "error" in chk:
            raise RuntimeError(f"RoboRSI-Gen check error: {chk}")
        self._last_verify = chk
        final = chk.get("final") or {}
        ok = bool(final.get("success", False))
        score = float(final.get("score", 0.0)) / 100.0
        return VerificationResult(
            success=ok,
            score=score,
            metrics={
                "steps": int(chk.get("steps", self._step_idx)),
                "score_percent": float(final.get("score", 0.0)),
                "subgoals": final.get("subgoals"),
            },
        )

    def close(self) -> None:
        return None


def load_enpire_contract_text() -> str:
    """Return the verbatim upstream NVlabs/ENPIRE Auto-Research Contract."""
    p = ENPIRE_ROOT / "enpire" / "policy" / "autoresearch_instruction.md"
    return p.read_text() if p.is_file() else ""


def run_enpire_trial(
    env: RoboRSIGenEnpireEnvironment,
    policy: Any,
    output_dir: Path | str,
    *,
    seed: int = 0,
    max_steps: int = 35,
):
    """Run a single trial through upstream `enpire.env.forge.loop.TrialRunner` & `ArtifactStore`."""
    runner = TrialRunner(
        env,
        policy,
        artifacts=ArtifactStore(output_dir),
        max_steps=max_steps,
    )
    try:
        return runner.run(seed=seed)
    finally:
        runner.close()
