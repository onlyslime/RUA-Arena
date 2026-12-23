"""Official SEEK (arXiv:2611.33915) Campaign Runner for RoboRSI-Gen.

Executes the 100% NATIVE upstream `ZeyangGuan/SEEK-Agentic-Robot-Manipulation`
framework (`seek.policy.execution_policy.Model`, SEPP executable mechanism
programs + PAEB persistent action-effect bank, and `tools.review.review()`
post-attempt consolidation) bridged directly to RoboRSI-Gen's `agent_env.py`:
  - Stage 1 (Dev RSI): runs K=2 native SEEK Dev attempts (`dev_wood`, `dev_living`)
    starting from `empty_memory(task)`. After each attempt, invokes upstream
    `tools.review.review(memory_root, report)` to consolidate SEPP programs,
    operations, and lessons into `memory_<k>.json`.
  - Stage 2 (Freeze & Zero-Shot OOD Transfer): snapshots `memory_<K>.json` to
    `memory_frozen.json`, sets `SEEK_FREEZE_LEARNING=1` (strictly frozen SEPP +
    PAEB, zero post-attempt review or cross-episode writes), and evaluates across
    `Dev`, `G-Scene`, `G-Obj`, `G-Task`, `G-All`.
  - Fixed base model (`gpt-6.2-sol`, Codex OAuth Responses API, fast OFF) and
    strictly NO DEPTH / NO GT (calibrated RGB + proprioception only).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EVOBENCH = Path(__file__).resolve().parents[3]
EXT_DIR = Path(os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(EVOBENCH / "external_harnesses")))
SEEK_RUNTIME = EXT_DIR / "SEEK" / "runtime"
SEEK_PY = Path(os.environ.get("RUA_SEEK_PYTHON", os.environ.get("RUA_HARNESS_PYTHON", sys.executable)))
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]
PROVIDER_HOME = Path(os.environ.get("RUA_PROVIDER_HOME", str(Path.home() / ".codex")))

if str(RSI_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_HARNESS_DIR))

from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import RemoteSimServer  # noqa: E402


_WORKER_SCRIPT = r"""
import base64, io, json, math, os, sys, time, urllib.request
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

cfg = json.loads(sys.stdin.read()) if len(sys.argv) < 2 else json.loads(sys.argv[1])
seek_rt = Path(cfg["seek_runtime"])
sys.path.insert(0, str(seek_rt))

# Load local Antigravity bridge credentials or Codex OAuth credentials
if cfg.get("agy_endpoint") and cfg.get("agy_token"):
    access_token = cfg["agy_token"]
    account_id = "agy_local_bridge"
    endpoint_url = cfg["agy_endpoint"]
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
else:
    auth_path = Path(cfg["provider_home"]) / "auth.json"
    if not auth_path.is_file():
        auth_path = Path.home() / ".codex" / "auth.json"
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    tokens = auth_data.get("tokens") or {}
    access_token = tokens.get("access_token")
    account_id = tokens.get("account_id")
    if not access_token or not account_id:
        raise RuntimeError(f"Missing Codex OAuth tokens in {auth_path}")
    endpoint_url = os.environ.get("SEEK_CODEX_URL", "https://chatgpt.com/backend-api/codex/responses")
run_dir = Path(cfg["run_dir"]).resolve()
run_dir.mkdir(parents=True, exist_ok=True)

# Write SEEK harness.json aligned to official SEEK defaults for RoboRSI-Gen world ee_delta control (RGB-only, no depth)
harness_cfg = {
    "predict_horizon": 5,
    "execute_horizon": 5,
    "feedback_frames": 1,
    "action_space": "ee_delta",
    "delta_frame": "world",
    "max_translation_m": 0.35,
    "max_rotation_rad": 1.0,
    "max_joint_increment_rad": 0.50,
    "ik_continuity_guard": False,
    "max_action_corrections": 2,
    "cache_mode": "omit",
    "max_context_images": 24,
    "max_transport_attempts": 3,
    "include_head_calibration": True,
    "fixed_predict_horizon": False,
    "experience_horizon_from_budget": False,
    "image_profile": "native_jpeg",
    "image_detail": "original",
    "image_layout": "separate",
    "reasoning_effort": cfg.get("reasoning_effort", "medium"),
    "max_model_requests": int(cfg.get("max_model_requests", 80)),
    "max_turns": int(cfg.get("max_turns", 36)),
    "max_seconds": int(cfg.get("timeout_s", 900)),
    "max_total_tokens": None,
    "max_output_tokens": None,
    "request_timeout_s": 320,
}
harness_path = run_dir / "harness.json"
harness_path.write_text(json.dumps(harness_cfg, indent=2), encoding="utf-8")

os.environ["ASTRA_API_KEY"] = access_token
os.environ["SEEK_MODEL_KEY"] = access_token
os.environ["ASTRA_ENDPOINT"] = endpoint_url
os.environ["SEEK_MODEL_ENDPOINT"] = endpoint_url
os.environ["SEEK_CODEX_ACCOUNT_ID"] = account_id
os.environ["ASTRA_API_MODE"] = "responses"
os.environ["ASTRA_MODEL"] = cfg["model"]
os.environ["SEEK_MODEL"] = cfg["model"]
os.environ["ASTRA_REASONING_EFFORT"] = cfg.get("reasoning_effort", "medium")
os.environ["ASTRA_HARNESS_CONFIG"] = str(harness_path)
os.environ["ASTRA_LOG_DIR"] = str(run_dir / "model_traces")
os.environ["ASTRA_STREAM"] = "1"
os.environ["ASTRA_NETWORK_MODE"] = "direct"
os.environ["ASTRA_TRACKING_GUARD"] = "1"
os.environ["SEEK_RESILIENT_TRANSPORT"] = "1"
os.environ["SEEK_MEMORY"] = cfg["memory_in"]
os.environ["SEEK_OUTPUT"] = cfg["memory_out"]
os.environ["SEEK_EPISODE"] = str(cfg["episode_idx"])
os.environ["SEEK_SAM_PYTHON"] = sys.executable
if cfg.get("sam3_url"):
    os.environ["SEEK_SAM3_URL"] = cfg["sam3_url"]
    os.environ.pop("SEEK_SAM_FALLBACK", None)
else:
    os.environ["SEEK_SAM_FALLBACK"] = "opencv_grabcut"
if cfg.get("frozen"):
    os.environ["SEEK_FREEZE_LEARNING"] = "1"
    os.environ["SEEK_EPISODE_ADAPTATION"] = "1"  # Official SEEK frozen eval: episode-local adaptation allowed, Dev memory immutable
else:
    os.environ.pop("SEEK_FREEZE_LEARNING", None)
    os.environ.pop("SEEK_EPISODE_ADAPTATION", None)
os.environ["SEEK_ROBORSIGEN_TCP"] = "1"

from seek.policy.execution_policy import Model, empty_memory
from seek.policy.execution_receipt import execution_receipt
from seek.policy.action_feedback import TrackingGuard, tracking_receipt
import tools.review as review_mod

# Ensure initial memory_0.json and profile.json exist (tools/review.py reads profile.json!)
mem_root_p = Path(cfg["memory_root"])
mem_root_p.mkdir(parents=True, exist_ok=True)
(mem_root_p / "profile.json").write_text(
    json.dumps({
        "id": "seek_roborsigen",
        "model": cfg["model"],
        "api_mode": "responses",
        "endpoint": endpoint_url,
        "harness_overrides": {"reasoning_effort": cfg.get("reasoning_effort", "medium")},
    }, indent=2),
    encoding="utf-8",
)
mem_in = Path(cfg["memory_in"])
if not mem_in.is_file():
    mem_in.parent.mkdir(parents=True, exist_ok=True)
    mem_in.write_text(json.dumps(empty_memory(cfg["task"]), indent=2), encoding="utf-8")


def _http_post(endpoint: str, path: str, body: dict, timeout: float = 300.0) -> dict:
    url = endpoint.rstrip("/") + "/" + path.lstrip("/")
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _decode_rgb(b64_png: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(b64_png))) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _rpy_to_wxyz(rpy_deg) -> list[float]:
    r, p, y = [float(v) for v in (rpy_deg or [0.0, 0.0, 0.0])]
    xyzw = Rotation.from_euler("xyz", [r, p, y], degrees=True).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _wxyz_to_rpy_deg(wxyz) -> list[float]:
    qw, qx, qy, qz = [float(v) for v in wxyz]
    rpy = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=True)
    return [float(rpy[0]), float(rpy[1]), float(rpy[2])]


class RoboRSIGenSeekEnv:
    def __init__(self, endpoint: str, reset_body: dict, step_budget: int, instruction_override: str | None):
        self.endpoint = endpoint.rstrip("/")
        self.reset_body = dict(reset_body)
        self.step_lim = int(step_budget)
        self.instruction_override = instruction_override
        self.arms = ["right"]
        self.instruction = ""
        self.goal_photo_rgb = None
        self.steps = 0
        self.success = False
        self.score = 0.0
        self.last_check = {}
        self._last_grip_cmd = {"left": 1.0, "right": 1.0}
        self._arm_max_cm = 8.0

    def reset(self):
        body = dict(self.reset_body)
        res = {}
        for _ri in range(4):
            res = _http_post(self.endpoint, "/reset", body)
            if (
                res.get("error")
                and bool(body.get("allow_evaluate"))
                and body.get("variant") == "dev"
                and "RENDER_INCOMPLETE" in str(res["error"])
                and _ri < 3
            ):
                body["seed"] = int(body.get("seed", 101)) + 100
                continue
            break
        if res.get("error"):
            raise RuntimeError(f"agent_env /reset failed: {res['error']}")
        base_instr = str(self.instruction_override or res.get("instruction") or "")
        self.arms = list(res.get("arms") or ["right"])
        gp = res.get("goal_photo")
        self.goal_photo_rgb = _decode_rgb(gp) if isinstance(gp, str) and gp else None
        notes = []
        if len(self.arms) == 1:
            notes.append(
                f"Embodiment note: SINGLE-ARM robot; ONLY the {self.arms[0]} arm exists and is actuated. "
                f"Always command {self.arms[0]}_ee_pose / {self.arms[0]}_ee_joint_state; do NOT command the other arm."
            )
            if self.goal_photo_rgb is None:
                notes.append("Camera note: cam_left_wrist is unavailable/blank on this single-arm robot; use cam_head and cam_right_wrist only.")
        if self.goal_photo_rgb is not None:
            notes.append(
                "Reference goal photo note: The static target reference photo is displayed in the cam_left_wrist panel ONLY as a visual goal layout "
                "(NOT a live robot camera). Compare live cam_head against cam_left_wrist to identify moved objects and target poses; "
                "NEVER run live camera projection/tracking on cam_left_wrist."
            )
        self.instruction = f"{base_instr} [{' '.join(notes)}]" if notes else base_instr
        self.steps = 0
        self.success = False
        self.score = 0.0
        self.last_check = {}
        self._last_grip_cmd = {"left": 1.0, "right": 1.0}

    def _arm_state(self, raw_state: dict, arm: str) -> tuple[list[float], float]:
        info = raw_state.get(arm) if isinstance(raw_state.get(arm), dict) else None
        if info is None:
            # Dummy parked pose for unused left arm on single-arm robots
            return [-0.45, -0.35, 0.35, 1.0, 0.0, 0.0, 0.0], 1.0
        pos = info.get("position") or info.get("xyz") or [info.get("x", 0.0), info.get("y", 0.0), info.get("z", 0.25)]
        rpy = info.get("rpy_deg") or [info.get("roll", 0.0), info.get("pitch", 0.0), info.get("yaw", 0.0)]
        wxyz = _rpy_to_wxyz(rpy)
        pose7 = [float(pos[0]), float(pos[1]), float(pos[2]), *wxyz]
        opening_cm = float(info.get("opening_cm", 8.0))
        norm = max(0.0, min(1.0, opening_cm / self._arm_max_cm))
        return pose7, norm

    def get_obs(self) -> dict:
        look = _http_post(self.endpoint, "/look", {"include_depth": False})
        cam_info = {}
        try:
            cam_info = (_http_post(self.endpoint, "/camera_info", {}) or {}).get("cameras") or {}
        except Exception:
            cam_info = {}
        imgs = look.get("images") or {}
        front_rgb = _decode_rgb(imgs["front"]) if "front" in imgs else np.zeros((480, 640, 3), dtype=np.uint8)
        rw_rgb = _decode_rgb(imgs["right_wrist"]) if "right_wrist" in imgs else front_rgb.copy()
        if "left_wrist" in imgs:
            lw_rgb = _decode_rgb(imgs["left_wrist"])
            lw_key = "left_wrist"
        elif self.goal_photo_rgb is not None:
            lw_rgb = self.goal_photo_rgb.copy()
            lw_key = "front"
        else:
            # Single-arm task: NEVER duplicate front_rgb into cam_left_wrist (causes duplicate-view SAM3 ambiguity)!
            lw_rgb = np.zeros_like(front_rgb)
            lw_key = "front"

        def _cal(key: str, rgb_arr: np.ndarray) -> dict:
            v = cam_info.get(key) or {}
            h_px, w_px = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
            fx = float(v.get("fx", w_px))
            fy = float(v.get("fy", h_px))
            cx = float(v.get("cx", w_px / 2.0))
            cy = float(v.get("cy", h_px / 2.0))
            c2w = v.get("cam_to_world") or np.eye(4).tolist()
            # Exact schema expected by SEEK head_calibration_capture.camera_arrays() (USD -Z forward, +Y up)
            return {
                "intrinsic_matrix": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                "camera_to_environment": c2w,
                "shape": [h_px, w_px, 3],
            }

        raw_state = look.get("state") or {}
        l_pose, l_open = self._arm_state(raw_state, "left")
        r_pose, r_open = self._arm_state(raw_state, "right")
        state = {
            "left_ee_pose": l_pose,
            "right_ee_pose": r_pose,
            "left_ee_joint_state": [float(self._last_grip_cmd["left"])],
            "right_ee_joint_state": [float(self._last_grip_cmd["right"])],
            "left_gripper_target": [float(self._last_grip_cmd["left"])],
            "right_gripper_target": [float(self._last_grip_cmd["right"])],
            "left_gripper_aperture": [float(l_open)],
            "right_gripper_aperture": [float(r_open)],
            "left_gripper_joint_positions": [float(l_open * 0.04), float(l_open * 0.04)],
            "right_gripper_joint_positions": [float(r_open * 0.04), float(r_open * 0.04)],
            "left_arm_joint_state": [0.0] * 6,
            "right_arm_joint_state": [0.0] * 6,
        }
        return {
            "instruction": self.instruction,
            "vision": {
                "cam_head": {"color": front_rgb, "rgb_calibration": _cal("front", front_rgb)},
                "cam_left_wrist": (
                    {"color": lw_rgb, "rgb_calibration": _cal(lw_key, lw_rgb)}
                    if "left_wrist" in imgs
                    else {"color": lw_rgb, "rgb_calibration": None}
                ),
                "cam_right_wrist": {"color": rw_rgb, "rgb_calibration": _cal("right_wrist", rw_rgb)},
            },
            "state": state,
        }

    def take_action(self, action: dict, prev_state: dict) -> None:
        server_steps = self.steps
        acted = False
        for arm in self.arms:
            if self.steps >= self.step_lim:
                break
            pose_key = f"{arm}_ee_pose"
            grip_key = f"{arm}_ee_joint_state"
            if pose_key in action:
                tgt = [float(v) for v in action[pose_key]]
                prev = [float(v) for v in prev_state[pose_key]]
                dist = math.dist(tgt[:3], prev[:3])
                rpy = _wxyz_to_rpy_deg(tgt[3:7])
                prev_rpy = _wxyz_to_rpy_deg(prev[3:7])
                ang_diff = max(abs(a - b) for a, b in zip(rpy, prev_rpy))
                if dist > 0.004 or ang_diff > 3.0:
                    mres = _http_post(self.endpoint, "/move", {
                        "arm": arm,
                        "x": tgt[0], "y": tgt[1], "z": max(0.0, tgt[2]),
                        "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
                        "speed": 0.25,
                    })
                    if not isinstance(mres, dict):
                        raise RuntimeError(f"sim_move_error: {mres}")
                    if mres.get("error"):
                        err_s = str(mres.get("error"))
                        if any(k in err_s.lower() for k in ("unreachable", "no ik", "workspace", "limit", "collision", "out of bounds", "step budget", "budget")):
                            if "steps_used" in mres:
                                server_steps = max(server_steps, int(mres["steps_used"]))
                            else:
                                server_steps += 1
                            self.steps = server_steps
                            acted = True
                            if self.steps >= self.step_lim:
                                break
                            continue
                        raise RuntimeError(f"sim_move_error: {mres}")
                    acted = True
                    server_steps = max(server_steps + 1, int(mres.get("steps_used", server_steps + 1)))
                    self.steps = server_steps
                    if self.steps >= self.step_lim:
                        break
            if grip_key in action and self.steps < self.step_lim:
                gval = float(action[grip_key][0]) if isinstance(action[grip_key], (list, tuple, np.ndarray)) else float(action[grip_key])
                prev_g = self._last_grip_cmd[arm]
                if (gval < 0.45 and prev_g >= 0.45) or (gval >= 0.55 and prev_g < 0.55):
                    cmd = "close" if gval < 0.5 else "open"
                    gres = _http_post(self.endpoint, "/gripper", {"arm": arm, "command": cmd})
                    if not isinstance(gres, dict) or gres.get("error"):
                        raise RuntimeError(f"sim_gripper_error: {gres}")
                    acted = True
                    server_steps = max(server_steps + 1, int(gres.get("steps_used", server_steps + 1)))
                    self.steps = server_steps
                self._last_grip_cmd[arm] = gval
        if not acted:
            # Do NOT fabricate server control steps on no-op actions; rollout turn guard enforces termination
            pass
        if not self.frozen:
            self._refresh_check(force_host=True)

    def _refresh_check(self, force_host: bool = False) -> None:
        if force_host:
            self.last_check = {}
            self.success = False
            self.score = 0.0
        try:
            body = {"host_secret": self.host_secret} if (force_host and self.host_secret) else {}
            chk = _http_post(self.endpoint, "/check", body)
            self.last_check = chk
            final = chk.get("final") if isinstance(chk.get("final"), dict) else chk
            self.success = bool(final.get("success", final.get("task_complete", False)))
            self.score = float(final.get("score", 100.0 if self.success else 0.0))
        except Exception:
            pass

    def is_episode_end(self) -> bool:
        if self.frozen:
            return self.steps >= self.step_lim
        return self.success or self.steps >= self.step_lim


t0 = time.time()
env = RoboRSIGenSeekEnv(
    cfg["env_endpoint"],
    cfg["reset_body"],
    int(cfg["step_budget"]),
    cfg.get("instruction"),
)
env.frozen = bool(cfg.get("frozen", False))
env.host_secret = str(cfg.get("host_secret") or "")
env.reset()

model = Model({
    "policy_name": "SEEK",
    "model": cfg["model"],
    "bench_name": "RoboRSI-Gen",
    "task_name": cfg["task"],
    "seed": int(cfg["seed"]),
    "action_type": "ee",
    "max_chunk": 5,
    "reasoning_effort": cfg.get("reasoning_effort", "medium"),
    "official_task_prompt": str(env.instruction or cfg.get("instruction") or ""),
    "official_task_documentation_version": "roborsigen-v5.7",
    "official_task_documentation_source": "RoboRSI-Gen runtime reset instruction",
})
model.reset()

err = ""
step = 0
obs = env.get_obs()
head_cal = obs["vision"]["cam_head"]["rgb_calibration"]
obs["model_meta"] = {
    "step": step,
    "max_episode_steps": env.step_lim,
    "motion_query_available": False,
    "tracking_guard_enabled": True,
    "head_calibration_context": {
        "source": "ROBORSIGEN_RUNTIME",
        "head_reference": head_cal,
        "initial_sample": {"step": 0, "state": obs["state"], "head": head_cal},
        "camera_source": "Live pinhole intrinsics + USD camera_to_environment (-Z forward, +Y up)",
    },
}
model.update_obs(obs)

max_turns_lim = int(cfg.get("max_turns", 36))
turns_used = 0
consec_zero_act = 0
try:
    while not env.is_episode_end() and turns_used < max_turns_lim:
        turns_used += 1
        steps_before_turn = int(env.steps)
        actions = model.get_action()
        reference = None
        if isinstance(actions, dict):
            kind = actions.get("kind")
            if kind == "episode_outcome":
                break
            if kind in ("planned_action", "probed_action"):
                if kind == "planned_action":
                    reference = deepcopy(actions.get("reference"))
                actions = [actions["action"]]
            else:
                raise RuntimeError(f"Unexpected SEEK policy response kind: {kind}")

        tracking = TrackingGuard() if reference is None else None
        for idx, act in enumerate(actions):
            if env.is_episode_end():
                break
            before = deepcopy(obs["state"])
            env.take_action(act, before)
            step += 1
            obs = env.get_obs()
            plain_act = {k: np.asarray(v).tolist() for k, v in act.items()}
            obs["model_meta"] = {
                "step": step,
                "max_episode_steps": env.step_lim,
                "executed_action": plain_act,
                "motion_query_available": False,
                "tracking_guard_enabled": True,
                "commanded_grippers": {arm: float(plain_act[f"{arm}_ee_joint_state"][0]) for arm in ("left", "right") if f"{arm}_ee_joint_state" in plain_act},
            }
            interrupted = tracking is not None and tracking.observe(tracking_receipt(act, obs["state"]))
            if interrupted:
                obs["model_meta"]["controller_event"] = {
                    "type": "chunk_interrupted_tracking_error",
                    "discarded_commands": len(actions) - idx - 1,
                    "reason": "Two consecutive large arm target residuals; reobserve and replan.",
                }
            if reference is not None:
                obs["model_meta"]["execution_receipt"] = execution_receipt(
                    reference, step, plain_act, before, obs["state"], None,
                    obs["model_meta"].get("controller_event"),
                )
            fb = model.update_obs(obs)
            if interrupted or (isinstance(fb, dict) and fb.get("stop_chunk") is True):
                break
        if int(env.steps) == steps_before_turn:
            consec_zero_act += 1
            if actions and consec_zero_act >= 4:
                # Deliberate zero-delta hold (e.g. phase=hold_settled): terminate cleanly for final /check
                break
            if consec_zero_act >= 6:
                err = "seek_no_action_stall"
                break
        else:
            consec_zero_act = 0
except Exception as exc:
    err = f"{type(exc).__name__}: {str(exc)[:300]}"
finally:
    try:
        model.finalize()
    except Exception:
        pass

env._refresh_check(force_host=True)
if isinstance(env.last_check, dict) and env.last_check.get("steps") is not None:
    env.steps = max(int(env.steps), int(env.last_check["steps"]))
verdict_ok = bool(isinstance(env.last_check, dict) and not env.last_check.get("error") and isinstance(env.last_check.get("final"), dict))
if not verdict_ok and not err:
    err = f"host_check_failed: {env.last_check.get('error') if isinstance(env.last_check, dict) else env.last_check}"
wall_s = round(time.time() - t0, 1)

# Post-attempt SEEK consolidation review (Dev RSI phase only!)
review_outcome = None
if cfg.get("run_review") and not cfg.get("frozen"):
    try:
        ep_num = int(cfg["episode_idx"])
        mem_path = Path(cfg["memory_root"]) / f"memory_{ep_num}.json"
        # Strict anti-leak: expose ONLY binary task_complete (0.0 or 100.0), NEVER privileged partial subgoal score!
        bin_score = 100.0 if env.success else 0.0
        if mem_path.is_file():
            mdata = json.loads(mem_path.read_text(encoding="utf-8"))
            eps_list = list(mdata.get("episodes") or [])
            ep_entry = {
                "episode": ep_num,
                "task": cfg["task"],
                "seed": int(cfg["seed"]),
                "success": bool(env.success),
                "score": bin_score,
                "steps": int(env.steps),
            }
            eps_list = [x for x in eps_list if not (isinstance(x, dict) and x.get("episode") == ep_num)]
            eps_list.append(ep_entry)
            mdata["episodes"] = eps_list
            mem_path.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
        report = {
            "episode": ep_num,
            "task": cfg["task"],
            "seed": int(cfg["seed"]),
            "success": bool(env.success),
            "score": bin_score,
            "steps": int(env.steps),
            "trace": str(model.episode_dir),
            "error": err,
        }
        # Ensure post-attempt consolidation review always has dedicated request headroom even if rollout hit max_model_requests
        rb_path = Path(model.episode_dir) / "model_request_budget.json"
        if rb_path.is_file():
            rb = json.loads(rb_path.read_text(encoding="utf-8"))
            used_r = int(rb.get("used", 0))
            rb["limit"] = max(int(rb.get("limit", 50)), used_r + 12)
            rb["exhausted"] = False
            rb_path.write_text(json.dumps(rb, indent=2), encoding="utf-8")
        _stale_rev = Path(cfg["memory_root"]) / f"review_{ep_num}"
        if _stale_rev.exists():
            import shutil as _shutil
            _shutil.rmtree(_stale_rev, ignore_errors=True)
        review_outcome = review_mod.review(Path(cfg["memory_root"]), report)
    except Exception as rexc:
        review_outcome = {"error": f"{type(rexc).__name__}: {str(rexc)[:300]}"}

result = {
    "success": bool(env.success),
    "score": float(env.score),
    "steps": int(env.steps),
    "verdict_ok": verdict_ok,
    "wall_seconds": wall_s,
    "model_requests": int(getattr(model, "request_count", 0)),
    "trace_dir": str(model.episode_dir),
    "review": review_outcome,
    "error": err,
    "check": env.last_check,
}
Path(cfg["out_json"]).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
"""


def _run_seek_episode(
    *,
    env_endpoint: str,
    task: str,
    variant: str,
    scene: str,
    seed: int,
    model: str,
    step_budget: int,
    episode_idx: int,
    memory_root: Path,
    memory_in: Path,
    memory_out: Path,
    run_dir: Path,
    frozen: bool,
    run_review: bool,
    instruction: str | None = None,
    timeout_s: int = 480,
    reasoning_effort: str = "medium",
    robot: str | None = None,
    sam3_url: str | None = None,
    host_secret: str | None = None,
    layout_hash: str | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_json = run_dir / "seek_result.json"
    out_json.unlink(missing_ok=True)
    reset_body: dict[str, Any] = {
        "task": task,
        "variant": variant,
        "scene": scene,
        "seed": int(seed),
        "step_budget": int(step_budget),
        "allow_evaluate": bool(not frozen),
    }
    if host_secret:
        reset_body["host_secret"] = host_secret
    if robot:
        reset_body["robot"] = robot
    if instruction:
        reset_body["instruction"] = instruction
    if layout_hash:
        reset_body["layout_hash"] = layout_hash

    eff_mem_root = memory_root
    eff_mem_in = memory_in
    if frozen:
        # Strict Stage-2 isolation: each eval episode gets its own read-only memory snapshot copy
        eff_mem_root = run_dir / "seek_mem_iso"
        eff_mem_root.mkdir(parents=True, exist_ok=True)
        eff_mem_in = eff_mem_root / "memory_frozen.json"
        if memory_in.is_file():
            if eff_mem_in.exists():
                try:
                    eff_mem_in.chmod(eff_mem_in.stat().st_mode | 0o600)
                except OSError:
                    pass
            shutil.copyfile(memory_in, eff_mem_in)
            # Keep Stage-2 frozen memory 100% byte-identical (no post-freeze rewrite)
            try:
                eff_mem_in.chmod(eff_mem_in.stat().st_mode & ~0o222)
            except OSError:
                pass
        elif eff_mem_in.exists() or eff_mem_in.is_symlink():
            try:
                if not eff_mem_in.is_symlink():
                    eff_mem_in.chmod(eff_mem_in.stat().st_mode | 0o600)
            except OSError:
                pass
            eff_mem_in.unlink(missing_ok=True)

    from agy_seal import is_antigravity_model
    agy_bridge = None
    eff_model = model
    if is_antigravity_model(model):
        from agy_responses_bridge import AgyResponsesBridge
        agy_bridge = AgyResponsesBridge(model=model, effort=reasoning_effort or "medium")
        eff_model = agy_bridge.cli_slug
    cfg = {
        "seek_runtime": str(SEEK_RUNTIME),
        "provider_home": str(PROVIDER_HOME),
        "env_endpoint": env_endpoint,
        "reset_body": reset_body,
        "task": task,
        # Strict anti-leak: keep real layout seed strictly inside reset_body; Model sees opaque episode index / 0
        "seed": 0 if frozen else int(episode_idx),
        "model": eff_model,
        "reasoning_effort": reasoning_effort,
        "step_budget": int(step_budget),
        "episode_idx": int(episode_idx),
        "memory_root": str(eff_mem_root),
        "memory_in": str(eff_mem_in),
        "memory_out": str(memory_out),
        "run_dir": str(run_dir),
        "frozen": bool(frozen),
        "run_review": bool(run_review),
        "instruction": instruction,
        "timeout_s": int(timeout_s),
        "out_json": str(out_json),
        "sam3_url": sam3_url or "",
        "host_secret": host_secret or "",
    }
    if agy_bridge is not None:
        cfg["agy_endpoint"] = agy_bridge.responses_url
        cfg["agy_token"] = agy_bridge.token
    worker_env = dict(os.environ)
    if agy_bridge is not None:
        worker_env["NO_PROXY"] = "127.0.0.1,localhost"
        worker_env["no_proxy"] = "127.0.0.1,localhost"
    t0 = time.time()
    import tempfile as _tf_sk
    _sk_wf_fd, _sk_wf_path = _tf_sk.mkstemp(prefix="rg_sk_worker_", suffix=".py", dir="/tmp")
    os.fchmod(_sk_wf_fd, 0o700)
    with os.fdopen(_sk_wf_fd, "w", encoding="utf-8") as _sk_wfh:
        _sk_wfh.write(_WORKER_SCRIPT)
    try:
        from codex_seal import run_subprocess_pgrp as _sk_run_pgrp
        rc, _sk_out, _sk_err, _sk_to = _sk_run_pgrp(
            [str(SEEK_PY), "-u", _sk_wf_path],
            input=json.dumps(cfg),
            cwd=str(SEEK_RUNTIME),
            env=worker_env,
            timeout=timeout_s + 420,
        )
        (run_dir / "worker_stdout.log").write_text(_sk_out[-15000:], encoding="utf-8")
        (run_dir / "worker_stderr.log").write_text(_sk_err[-15000:], encoding="utf-8")
        if _sk_to:
            rc = -9
            err_tail = f"worker subprocess timeout after {timeout_s + 420}s"
        else:
            err_tail = (_sk_err or _sk_out)[-300:]
    finally:
        if agy_bridge is not None:
            agy_bridge.close()
        try:
            os.unlink(_sk_wf_path)
        except OSError:
            pass
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "success": False,
        "score": 0.0,
        "steps": 0,
        "verdict_ok": False,
        "wall_seconds": round(time.time() - t0, 1),
        "error": f"worker failed (rc={rc}): {err_tail}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 100% native official SEEK (arXiv:2611.33915) on RoboRSI-Gen")
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--subsets", default="Dev,G-Scene,G-Obj,G-Task,G-All")
    ap.add_argument("--dev-episodes", type=int, default=2)
    ap.add_argument("--max-per-subset", type=int, default=1)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--ssh-host", default="robodojo-pro5k-8gpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--timeout-s", type=int, default=1800)
    ap.add_argument("--frozen-memory", default="", help="Optional pre-frozen SEEK memory_k.json (skip Dev RSI)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text())
    from metrics import atomic_write_text as _sk_atomic, build_manifest_map as _sk_mmap, valid_completed_keys as _sk_valid_keys
    _sk_manifest = _sk_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _sk_valid_keys(results_jsonl, task=args.task, harness="seek_official", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_sk_manifest)
        if args.skip_existing else set()
    )
    layouts = [x for x in suite["layouts"] if x["task"] == args.task]
    want_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_jsonl.is_file():
        _want_keys = {(s, k) for s in want_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[SEEK] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    sim = RemoteSimServer(ssh_host=args.ssh_host, gpu=args.gpu, robot=args.robot, log_path=out_dir / "sim_server.log")
    sim.start()
    endpoint = f"http://127.0.0.1:{sim.port}"
    sam3_url = f"http://127.0.0.1:{sim.sam3_port}/seek_segment"
    print(f"[SEEK] Real N3 SAM 3.1 wired at {sam3_url}", flush=True)
    try:
        mem_root = out_dir / "seek_memory"
        mem_root.mkdir(parents=True, exist_ok=True)
        if args.frozen_memory:
            frozen_mem = Path(args.frozen_memory).resolve()
            eval_ep_idx = 100
        elif args.skip_existing and (mem_root / "memory_frozen.json").is_file() and __import__("metrics").dev_summary_matches_model(out_dir / "dev_rsi_summary.json", args.model, required_framework="seek_official") is not None:
            frozen_mem = mem_root / "memory_frozen.json"
            eval_ep_idx = 100
            print(f"[SEEK] Stage 1: Reusing existing frozen SEPP+PAEB -> {frozen_mem}", flush=True)
        else:
            (out_dir / "dev_rsi_summary.json").unlink(missing_ok=True)
            results_jsonl.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            shutil.rmtree(mem_root, ignore_errors=True)
            mem_root.mkdir(parents=True, exist_ok=True)
            from v31_budget import effective_dev_rollouts
            eff_dev = effective_dev_rollouts(args.task, args.dev_episodes)
            print(
                f"[SEEK] Stage 1: up to {eff_dev} native Dev RSI attempt(s) + post-attempt review (reasoning=medium) on {args.task}...",
                flush=True,
            )
            dev_scenes = ["dev_wood"]
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            dev_used = 0
            for k in range(1, eff_dev + 1):
                sc = dev_scenes[(k - 1) % len(dev_scenes)]
                sd = 100 + k
                mem_in = next(
                    (mem_root / f"memory_{j}.json" for j in range(k - 1, -1, -1) if (mem_root / f"memory_{j}.json").is_file()),
                    mem_root / "memory_0.json",
                )
                mem_out = mem_root / f"memory_{k}.json"
                sim.ensure_healthy()
                endpoint = f"http://127.0.0.1:{sim.port}"
                sam3_url = f"http://127.0.0.1:{sim.sam3_port}/seek_segment"
                res = _run_seek_episode(
                    env_endpoint=endpoint,
                    task=args.task,
                    variant="dev",
                    scene=sc,
                    seed=sd,
                    model=args.model,
                    step_budget=args.step_budget,
                    episode_idx=k,
                    memory_root=mem_root,
                    memory_in=mem_in,
                    memory_out=mem_out,
                    run_dir=out_dir / f"dev_attempt_{k:02d}",
                    frozen=False,
                    run_review=True,
                    robot=args.robot,
                    timeout_s=args.timeout_s,
                    reasoning_effort=args.reasoning_effort,
                    sam3_url=sam3_url,
                    host_secret=sim.host_secret,
                )
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"SEEK Dev provider/auth outage (steps=0, err={res.get('error')})")
                dev_used += 1
                if res.get("success"):
                    passed_scenes.add(sc)
                    passed_seeds.add(sd)
                rev_st = (res.get("review") or {}).get("outcome", {}).get("decision") if isinstance(res.get("review"), dict) else None
                print(
                    f"  [SEEK Dev Attempt {k} ({sc})] ok={res.get('success')} score={res.get('score')} "
                    f"steps={res.get('steps')} reqs={res.get('model_requests')} review={rev_st} "
                    f"({res.get('wall_seconds')}s) err={str(res.get('error', ''))[:80]}",
                    flush=True,
                )
                if len(passed_seeds) >= 2:
                    print(f"  [SEEK] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; freezing early.", flush=True)
                    break
            frozen_mem = mem_root / "memory_frozen.json"
            latest_mem = next(
                (mem_root / f"memory_{j}.json" for j in range(dev_used, -1, -1) if (mem_root / f"memory_{j}.json").is_file()),
                mem_root / "memory_0.json",
            )
            _sk_atomic(frozen_mem, latest_mem.read_text(encoding="utf-8"))
            eval_ep_idx = dev_used + 1
            _sk_atomic(out_dir / "dev_rsi_summary.json", json.dumps({
                "framework": "seek_official",
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "max_dev_rollouts": eff_dev,
                "dev_rollouts_used": dev_used,
                "passed_dev_scenes": sorted(passed_scenes),
                "dev_mastery": bool(len(passed_seeds) >= 2),
            }, indent=2))
            print(f"[SEEK] Frozen SEPP+PAEB snapshot -> {frozen_mem}", flush=True)

        print(f"[SEEK] Stage 2: Frozen zero-shot OOD evaluation on {want_subsets}...", flush=True)
        for subset in want_subsets:
            eval_items = [x for x in layouts if x["subset"] == subset][: args.max_per_subset]
            if subset == "Dev" and not eval_items:
                eval_items = [
                    {
                        "id": f"{args.task}__Dev__{k}",
                        "subset": "Dev",
                        "variant": "dev",
                        "scene": "dev_wood",
                        "seed": 10000 + k,
                        "instruction": None,
                    }
                    for k in range(args.max_per_subset)
                ]

            for k, item in enumerate(eval_items):
                if (subset, k) in existing_keys:
                    print(f"  [Skip existing {subset} {k}]", flush=True)
                    continue
                eval_dir = out_dir / f"eval_{subset}_{k:02d}"
                ep_robot = item.get("robot") or args.robot
                sim.ensure_healthy()
                for _sk_try in range(2):
                    if eval_dir.exists():
                        shutil.rmtree(eval_dir, ignore_errors=True)
                    sim.ensure_healthy()
                    endpoint = f"http://127.0.0.1:{sim.port}"
                    sam3_url = f"http://127.0.0.1:{sim.sam3_port}/seek_segment"
                    res = _run_seek_episode(
                        env_endpoint=endpoint,
                        task=args.task,
                        variant=item["variant"],
                        scene=item["scene"],
                        seed=int(item["seed"]),
                        model=args.model,
                        step_budget=args.step_budget,
                        episode_idx=eval_ep_idx,
                        memory_root=mem_root,
                        memory_in=frozen_mem,
                        memory_out=eval_dir / "memory_out.json",
                        run_dir=eval_dir,
                        frozen=True,
                        run_review=False,
                        instruction=item.get("instruction"),
                        timeout_s=args.timeout_s,
                        reasoning_effort=args.reasoning_effort,
                        robot=ep_robot,
                        sam3_url=sam3_url,
                        host_secret=sim.host_secret,
                        layout_hash=item.get("layout_hash"),
                    )
                    _err_l = str(res.get("error") or "").lower()
                    _zero_step_transport = (
                        int(res.get("steps") or 0) == 0
                        and any(t in _err_l for t in ("401", "policy_rpc_error", "render_incomplete", "timeout", "connection", "502", "503", "504"))
                    )
                    if bool(res.get("verdict_ok", False)) and not _zero_step_transport:
                        break
                    if _sk_try == 0:
                        print(f"  [SEEK] Missing valid host verdict ({res.get('error')}); restarting GPU {sim.gpu} sim and retrying once...", flush=True)
                        sim.restart()
                        continue
                    raise RuntimeError(f"SEEK missing valid host verdict on GPU {sim.gpu}: {res.get('error')}")
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"SEEK Eval provider/auth outage (steps=0, err={res.get('error')})")
                rec = EpisodeRecord(
                    harness="seek_official",
                    model=args.model,
                    task=args.task,
                    subset=subset,
                    robot=ep_robot,
                    scene=item["scene"],
                    variant=item["variant"],
                    layout_id=k,
                    success=bool(res.get("success", False)),
                    score=float(res.get("score", 0.0)),
                    steps=int(res.get("steps", 0)),
                    wall_seconds=float(res.get("wall_seconds", 0.0)),
                    error=str(res.get("error", "")),
                )
                append_jsonl(results_jsonl, rec)
                print(
                    f"  [SEEK Eval {subset} {k} ({item['scene']}/{item['variant']})] "
                    f"ok={rec.success} score={rec.score} steps={rec.steps} reqs={res.get('model_requests')} "
                    f"({rec.wall_seconds}s) {rec.error[:80]}",
                    flush=True,
                )

        all_recs = load_jsonl(results_jsonl)
        summ = summarize_records(all_recs)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        md = format_markdown_table({"seek_official": summ})
        (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md, flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
