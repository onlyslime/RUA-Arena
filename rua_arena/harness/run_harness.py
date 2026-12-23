"""Unified Embodied Harness-RSI Benchmark Runner (Zero-Shot & Embodied-Reflexion).

Runs head-to-head with RAX on the exact same:
  - Fixed base model (local Codex CLI with gpt-6.2-sol, fast OFF via provider_home/custom.config.toml)
  - Strictly NO-DEPTH, NO-GT observation contract (RGB + live camera calibration + proprioception)
  - Identical Dev exploration & Frozen OOD shift transfer layouts.

Supported harnesses:
  - zero_shot:          Direct test-time execution with zero Dev exploration / no cross-episode memory.
  - embodied_reflexion: Online Dev exploration -> structured verbal/procedural self-reflection into
                        lessons.md (NO persistent controller codebase) -> frozen transfer on shifts.
  - embodied_voyager:   Voyager / ASPIRE / RACaP-style verified Python Skill Library RSI -> distills
                        reusable parameterized geometry/control primitives into skill_library/{skills.py,
                        catalog.json} (compile-verified) -> frozen skill composition on shifts.
  - embodied_gepa:      GEPA / Darwin-Godel-Machine-style Pareto Reflective Archive RSI -> maintains
                        an evolutionary archive of (strategy.md, helper.py) harness candidates scored on
                        (Dev success, score, step efficiency), mutates from execution traces, and freezes
                        the Pareto champion for zero-shot OOD transfer.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records

EVOBENCH = Path(__file__).resolve().parents[2]
SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
PROVIDER_HOME = Path(os.environ.get("RUA_PROVIDER_HOME", str(Path.home() / ".codex")))
RG_CLI_SRC = Path(__file__).resolve().parent / "rg_cli.py"
from codex_seal import CODEX_BIN, NODE_DIR  # noqa: E402
VENV_PY = os.environ.get("RUA_PYTHON", sys.executable)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http(port: int, ep: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{ep}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class RemoteSimServer:
    """Manages a remote N3 agent_env.py process + SSH local port forward."""

    def __init__(self, ssh_host: str, gpu: int, robot: str, log_path: Path):
        import platform as _pf
        if _pf.system() == "Linux" and ssh_host in ("robodojo-pro5k", "robodojo-pro5k-8gpu", "local", "localhost", "127.0.0.1"):
            ssh_host = "local"
        self.ssh_host = ssh_host
        self.gpu = gpu
        self.robot = robot
        self.log_path = log_path
        self.port = _free_port()
        self.sam3_port = _free_port()
        self.host_secret = secrets.token_hex(16)
        self.proc: subprocess.Popen | None = None

    def start(self, timeout: float = 180.0, max_attempts: int = 4) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        transient_tokens = (
            "connection closed",
            "connection reset",
            "kex_exchange_identification",
            "ssh_exchange_identification",
            "banner exchange",
            "broken pipe",
            "could not request local forwarding",
            "address already in use",
            "timed out",
        )
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                self.port = _free_port()
                self.sam3_port = _free_port()
            is_local = self.ssh_host in ("local", "localhost", "127.0.0.1")
            if is_local:
                self.sam3_port = 18114
            home_dir = f"/dev/shm/e0home_g{self.gpu}_p{self.port}"
            secret_export = "RG_REQUIRE_HOST_SECRET=1 " if is_local else f"RG_REQUIRE_HOST_SECRET=1 RG_HOST_SECRET={self.host_secret} "
            remote_cmd = (
                f"mkdir -p /dev/shm/tmp {home_dir}/kitcache_v52 {home_dir}/kitdata_v52 && export TMPDIR=/dev/shm/tmp "
                f"HOME={home_dir} OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "
                f"EVOTABLE_ROBOT={self.robot} {secret_export}PYTHONUNBUFFERED=1 && "
                f"cd {os.environ.get('RUA_SIM_DIR', str(SIM_DIR))} && "
                f"exec {os.environ.get('RUA_ISAAC_PYTHON', 'python')} agent_env.py --port {self.port} --gpu {self.gpu}"
            )
            proc_env = None
            if is_local:
                cmd = ["bash", "-lc", remote_cmd]
                proc_env = dict(os.environ)
                proc_env["RG_HOST_SECRET"] = self.host_secret
            else:
                cmd = [
                    "ssh", "-tt", "-o", "ConnectTimeout=20",
                    "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
                    "-L", f"127.0.0.1:{self.port}:127.0.0.1:{self.port}",
                    "-L", f"127.0.0.1:{self.sam3_port}:127.0.0.1:18114",
                    self.ssh_host, remote_cmd,
                ]
            self._log_f = self.log_path.open("wb")
            self.proc = subprocess.Popen(cmd, env=proc_env, stdout=self._log_f, stderr=subprocess.STDOUT, start_new_session=True)
            marker = f"agent_env ready on {self.port}"
            t0 = time.monotonic()
            early_tail = None
            while time.monotonic() - t0 < timeout:
                if self.proc.poll() is not None:
                    early_tail = self.log_path.read_text(errors="replace")[-600:]
                    break
                txt = self.log_path.read_text(errors="replace")
                if marker in txt:
                    time.sleep(0.6)
                    if self.is_alive():
                        return
                    early_tail = "SSH tunnel /ping failed after ready marker"
                    break
                time.sleep(0.5)
            self.stop()
            if early_tail is not None:
                last_err = RuntimeError(f"Remote agent_env exited early: {early_tail}")
                low = early_tail.lower()
                if attempt < max_attempts and (not low.strip() or any(tok in low for tok in transient_tokens)):
                    delay = 1.5 * attempt + (self.gpu % 5) * 0.4
                    print(f"  [RemoteSimServer] GPU {self.gpu} transient SSH boot failure (attempt {attempt}/{max_attempts}); retrying in {delay:.1f}s...", flush=True)
                    time.sleep(delay)
                    continue
                raise last_err
            last_err = TimeoutError(f"Remote agent_env did not start within {timeout}s")
            if attempt < max_attempts:
                delay = 2.0 * attempt
                print(f"  [RemoteSimServer] GPU {self.gpu} start timed out (attempt {attempt}/{max_attempts}); retrying in {delay:.1f}s...", flush=True)
                time.sleep(delay)
                continue
            raise last_err
        if last_err is not None:
            raise last_err

    def restart(self, timeout: float = 180.0) -> None:
        self.stop()
        self.port = _free_port()
        self.sam3_port = _free_port()
        self.host_secret = secrets.token_hex(16)
        self.start(timeout=timeout)

    def is_alive(self) -> bool:
        if self.proc is None or self.proc.poll() is not None:
            return False
        try:
            resp = _http(self.port, "ping", {}, timeout=10.0)
            return isinstance(resp, dict) and not resp.get("error")
        except Exception:
            return False

    def ensure_healthy(self, timeout: float = 180.0) -> bool:
        """Verify remote agent_env HTTP loop + SSH tunnel are alive; restart transparently if dead."""
        if self.is_alive():
            return False
        print(f"  [RemoteSimServer] GPU {self.gpu} server unreachable; restarting cleanly...", flush=True)
        self.restart(timeout=timeout)
        return True

    def req(self, ep: str, body: dict | None = None, timeout: float = 300.0) -> dict:
        return _http(self.port, ep.lstrip("/"), body if body is not None else {}, timeout=timeout)

    def stop(self) -> None:
        _home_shm = Path(f"/dev/shm/e0home_g{self.gpu}_p{self.port}")
        if self.proc is not None:
            try:
                _http(self.port, "close", {"host_secret": self.host_secret}, timeout=8.0)
            except Exception:
                pass
            try:
                import signal as _sig_rh
                try:
                    os.killpg(self.proc.pid, _sig_rh.SIGTERM)
                except OSError:
                    self.proc.terminate()
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    import signal as _sig_rh2
                    os.killpg(self.proc.pid, _sig_rh2.SIGKILL)
                except OSError:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            try:
                import signal as _sig_rh3
                os.killpg(self.proc.pid, _sig_rh3.SIGKILL)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                pass
            self.proc = None
        if hasattr(self, "_log_f"):
            try:
                self._log_f.close()
            except Exception:
                pass
        # Reclaim per-port Kit cache in /dev/shm (1.3-1.7 GB each) after sim exits
        if self.port and _home_shm.is_dir():
            shutil.rmtree(_home_shm, ignore_errors=True)


def _run_codex(prompt: str, workdir: Path, port: int, timeout: float = 900.0, log_file: Path | None = None, allow_evaluate: bool = False, model: str = "gpt-6.2-sol", perception_port: int = 0) -> tuple[int, str]:
    import tempfile
    from agy_seal import is_antigravity_model, run_agy_cli
    from codex_seal import create_sealed_codex_home, run_subprocess_pgrp, safe_copy_back, sanitize_env, sealed_codex_args, wrap_codex_command
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    iso_dir = Path(tempfile.mkdtemp(prefix="rg_codex_iso_", dir="/tmp")).resolve()
    _HOST_ONLY_FILES = {"result.json", "sim_check.json", "roborsigen_result.json", "embodiedevo_result.json", "seek_result.json", "dev_rsi_summary.json", "summary.json", "results.jsonl"}
    for item in workdir.iterdir():
        if item.name in _HOST_ONLY_FILES or item.is_symlink():
            continue
        dst = iso_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, symlinks=False)
        else:
            shutil.copy2(item, dst)
    if is_antigravity_model(model):
        env_extra: dict[str, str] = {
            "RG_IMG_DIR": str(iso_dir / "obs"),
            "RG_ALLOW_EVALUATE": "1" if allow_evaluate else "0",
        }
        if int(port) > 0:
            env_extra["RG_ENV_PORT"] = str(port)
        if int(perception_port) > 0:
            env_extra["RG_PERCEPTION_PORT"] = str(int(perception_port))
        try:
            return run_agy_cli(
                prompt,
                iso_dir,
                model=model,
                effort="medium",
                timeout=timeout,
                allowed_rw_dirs=[iso_dir],
                env_extra=env_extra,
                log_file=log_file,
                sim_port=port,
            )
        finally:
            safe_copy_back(iso_dir, workdir, skip_names=_HOST_ONLY_FILES)
            shutil.rmtree(iso_dir, ignore_errors=True)
    sealed_home = create_sealed_codex_home(prefix="rg_codex_")
    env = sanitize_env(dict(os.environ), sealed_home, workdir=iso_dir)
    if int(port) > 0:
        env["RG_ENV_PORT"] = str(port)
    else:
        env.pop("RG_ENV_PORT", None)
    env["RG_IMG_DIR"] = str(iso_dir / "obs")
    env["RG_ALLOW_EVALUATE"] = "1" if allow_evaluate else "0"
    if int(perception_port) > 0:
        env["RG_PERCEPTION_PORT"] = str(int(perception_port))
    else:
        env.pop("RG_PERCEPTION_PORT", None)
    raw_cmd = [
        CODEX_BIN, "exec",
        *sealed_codex_args(model=model, effort="medium", sandbox="workspace-write"),
        "-C", str(iso_dir),
        "-",
    ]
    cmd = wrap_codex_command(raw_cmd, sealed_home=sealed_home, allowed_rw_dirs=[iso_dir])
    _TRANSIENT_API_TOKS = (
        "space routing discovery failed",
        "reconnecting... 5/5",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway timeout",
        "connection reset by peer",
        "remote end closed connection",
    )
    try:
        out = ""
        rc = 1
        for attempt in range(3):
            rc, _so, _se, _to = run_subprocess_pgrp(cmd, cwd=str(iso_dir), env=env, input=prompt, timeout=timeout)
            out = _so + ("\n" + _se if _se else "")
            if _to:
                out += "\n[TIMEOUT_EXPIRED]"
                rc = 124
                break
            if rc == 0:
                break
            out_l = out.lower()
            is_transient = any(tok in out_l for tok in _TRANSIENT_API_TOKS)
            if not is_transient or attempt >= 2:
                break
            # Strictly never retry if the robot already moved (steps > 0) — zero double-rollout bias!
            sim_steps = 0
            if int(port) > 0:
                try:
                    st = _http(int(port), "state", {}, timeout=5.0)
                    sim_steps = int(st.get("steps", st.get("steps_used", 0)) or 0)
                except Exception:
                    sim_steps = 0
            if sim_steps > 0:
                break
            wait_s = 30 * (attempt + 1)
            print(f"  [_run_codex] transient API/routing error at steps=0 (rc={rc}); retrying in {wait_s}s ({attempt+1}/2)...", flush=True)
            time.sleep(wait_s)
        if log_file:
            log_file.write_text(out)
        return rc, out
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace"))
        out += "\n[TIMEOUT_EXPIRED]"
        if log_file:
            log_file.write_text(out)
        return 124, out
    finally:
        safe_copy_back(iso_dir, workdir, skip_names=_HOST_ONLY_FILES)
        shutil.rmtree(iso_dir, ignore_errors=True)
        shutil.rmtree(sealed_home, ignore_errors=True)


def _build_episode_prompt(
    *,
    instruction: str,
    arms: list[str],
    cameras: list[str],
    step_budget: int,
    goal_photo_path: str | None,
    lessons_text: str | None,
    mode: str,
    skill_catalog_text: str | None = None,
    gepa_strategy_text: str | None = None,
    has_helper_py: bool = False,
    allow_evaluate: bool = False,
    enable_perception_tools: bool = False,
) -> str:
    lines = [
        "You are controlling a physical robot arm in Isaac Sim via `./rg_cli.py`.",
        f"Task instruction: {instruction}",
        f"Available arms: {arms} | Available RGB cameras: {cameras} | Step budget: {step_budget}.",
        "Observation policy: RGB images + live camera intrinsics/extrinsics + robot state ONLY (NO depth, NO simulator GT, NO test-time success oracle).",
        "",
        "Commands (run via python3 ./rg_cli.py ...):",
        "  python3 ./rg_cli.py look --tag <name>            # saves RGB PNGs in ./obs/ + prints camera_intrinsics, camera_poses, state",
        "  python3 ./rg_cli.py move --arm right --x X --y Y --z Z [--roll R --pitch P --yaw Y --speed S --compliance C]",
        "  python3 ./rg_cli.py gripper --arm right --action open|close [--width_cm W]",
        "  python3 ./rg_cli.py compliance --arm right --value 0.3",
        "  python3 ./rg_cli.py park [--arm right]",
    ]
    if enable_perception_tools:
        lines += [
            '  python3 ./rg_cli.py detect --query "<object>" [--camera front]   # SAM 3.1 + DA3-GIANT pure-RGB 3D localization',
            '  python3 ./rg_cli.py unproject --u U --v V [--camera front]         # DA3-GIANT pure-RGB pixel-to-3D world point',
            '  python3 ./rg_cli.py grasp --query "<object>" [--camera front]    # SAM 3.1 + DA3-GIANT + GraspGenX 6-DoF grasps',
        ]
    if allow_evaluate:
        lines.append("  python3 ./rg_cli.py evaluate                     # Dev-only binary task_complete feedback")
    lines += [
        "",
        "Guidelines:",
        "- Start with `python3 ./rg_cli.py look --tag init` and inspect the saved PNG images carefully.",
        "- Use camera intrinsics/extrinsics, multi-view geometry (front + wrist camera), and iterative visual servoing.",
    ]
    if allow_evaluate:
        lines.append("- Before stopping, run `python3 ./rg_cli.py evaluate` to verify completion (if false and budget remains, refine and retry).")
    else:
        lines.append("- Test-time evaluator is strictly hidden: before finishing, run `python3 ./rg_cli.py look --tag final` and visually confirm from RGB cameras that every goal condition is physically satisfied.")
    if goal_photo_path:
        lines.append(f"- Goal target photo saved at: {goal_photo_path} (inspect it to match target positions & orientations).")
    if lessons_text:
        lines += [
            "",
            "=== FROZEN LESSONS FROM DEV EXPLORATION (Embodied-Reflexion) ===",
            lessons_text.strip(),
            "=== END LESSONS ===",
            "Apply the generalizable geometric/control principles above, adapting to the current scene, table height, objects, and robot.",
        ]
    if skill_catalog_text:
        lines += [
            "",
            "=== FROZEN VERIFIED PYTHON SKILL LIBRARY (Embodied-Voyager / ASPIRE) ===",
            "Reusable verified primitives are available in `./skill_library/skills.py` (import via `from skill_library import skills`).",
            "Do NOT rely on hardcoded Dev coordinates; pass live observations/intrinsics/poses to these skills and compose them for the current instruction:",
            skill_catalog_text.strip(),
            "=== END SKILL LIBRARY ===",
        ]
    if gepa_strategy_text:
        if mode == "enpire_official":
            lines += [
                "",
                "=== EVOLVED ENPIRE POLICY (`policy.md`) ===",
                gepa_strategy_text.strip(),
                "=== END ENPIRE POLICY ===",
            ]
            if has_helper_py:
                lines.append("- Evolved Python helper module is available at `./enpire_helper.py` (import or invoke for live calibrated geometry/servoing).")
        else:
            lines += [
                "",
                "=== PARETO-EVOLVED HARNESS STRATEGY (Embodied-GEPA / DGM) ===",
                gepa_strategy_text.strip(),
                "=== END EVOLVED STRATEGY ===",
            ]
            if has_helper_py:
                lines.append("- Evolved Python helper module is available at `./gepa_helper.py` (import or invoke for live calibrated geometry/servoing).")
    if mode == "zero_shot":
        lines.append("- Solve this episode cleanly from scratch within the step budget.")
    return "\n".join(lines)


def _distill_voyager_skills(
    *,
    ep_dir: Path,
    skill_dir: Path,
    instruction: str,
    success: bool,
    steps: int,
    agent_log: str,
    port: int,
    model: str = "gpt-6.2-sol",
) -> None:
    """Voyager/ASPIRE-style verified skill library synthesizer (compile-gated)."""
    prev_code = (skill_dir / "skills.py").read_text() if (skill_dir / "skills.py").is_file() else ""
    prev_cat = (skill_dir / "catalog.json").read_text() if (skill_dir / "catalog.json").is_file() else "[]"
    prompt = f"""You are the Skill Library Synthesizer for Embodied-Voyager (Voyager / ASPIRE / RACaP paradigm).
A Dev rollout just finished:
- Instruction: {instruction}
- Outcome: task_complete={success}, steps={steps}
- Existing skill_library/catalog.json:
{prev_cat[:2500]}
- Existing skill_library/skills.py (excerpt):
{prev_code[:3500]}
- Execution log excerpt:
{agent_log[-4000:]}

Task:
1. Write/upgrade reusable, parameterized, scene-agnostic Python helper functions in `./next_skills.py` (e.g., pinhole ray unprojection using live camera_intrinsics/camera_poses, two-view triangulation, tabletop plane estimation, wrist-camera servo residual calculation, compliant grasp/place/push helpers via `rg_cli.py` subprocess or pure geometry).
2. NEVER hardcode Dev table height, fixed pixel coordinates, or fixed object colors/zones—every skill MUST take live intrinsics, poses, or image arrays as parameters.
3. Write a concise JSON list `./next_catalog.json` where each item has `{{"name": ..., "signature": ..., "purpose": ..., "verified_on_dev": true|false}}`.
4. Test `python3 -m py_compile ./next_skills.py` before finishing."""
    _run_codex(prompt, ep_dir, port=0, timeout=240.0, log_file=ep_dir / "voyager_synth.log", model=model)
    next_py = ep_dir / "next_skills.py"
    next_cat = ep_dir / "next_catalog.json"
    if next_py.is_file() and next_py.read_text().strip():
        chk = subprocess.run([sys.executable, "-m", "py_compile", str(next_py)], capture_output=True)
        if chk.returncode == 0:
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "__init__.py").write_text("")
            shutil.copy2(next_py, skill_dir / "skills.py")
            if next_cat.is_file() and next_cat.read_text().strip():
                shutil.copy2(next_cat, skill_dir / "catalog.json")


def _mutate_gepa_candidate(
    *,
    ep_dir: Path,
    parent_strategy: str,
    parent_helper: str,
    archive_summary: str,
    instruction: str,
    success: bool,
    score: float,
    steps: int,
    agent_log: str,
    port: int,
    model: str = "gpt-6.2-sol",
) -> tuple[str, str]:
    """GEPA / Darwin-Godel-Machine-style reflective Pareto mutator."""
    prompt = f"""You are the Reflective Evolutionary Optimizer of Embodied-GEPA / Darwin-Godel-Machine.
You evolve a robot agent harness consisting of:
  (a) `./next_strategy.md` — a concise (<400 words) execution & verification protocol injected into the agent prompt
  (b) `./next_helper.py`   — a clean, scene-agnostic Python geometry/control helper module the agent can import

Current Pareto Archive Summary:
{archive_summary}

Parent Harness Strategy:
{parent_strategy or '(seed baseline)'}

Parent Helper Code (excerpt):
{parent_helper[:2500] or '(none yet)'}

Latest Dev Rollout Trace:
- Instruction: {instruction}
- Outcome: task_complete={success}, steps={steps}
- Execution log excerpt:
{agent_log[-4000:]}

Mutation Goal (Pareto-optimize Dev success AND step efficiency WITHOUT overfitting to Dev):
1. Diagnose exact failure modes or wasted steps in the rollout trace.
2. Produce an improved `./next_strategy.md` and `./next_helper.py` that generalize across unseen rooms, table heights, unseen objects, swapped task instructions, and different robot arms.
3. Verify `./next_helper.py` compiles cleanly with `python3 -m py_compile ./next_helper.py`."""
    _run_codex(prompt, ep_dir, port=0, timeout=240.0, log_file=ep_dir / "gepa_mutate.log", model=model)
    ns = (ep_dir / "next_strategy.md").read_text().strip() if (ep_dir / "next_strategy.md").is_file() else parent_strategy
    nh = parent_helper
    nh_f = ep_dir / "next_helper.py"
    if nh_f.is_file() and nh_f.read_text().strip():
        chk = subprocess.run([sys.executable, "-m", "py_compile", str(nh_f)], capture_output=True)
        if chk.returncode == 0:
            nh = nh_f.read_text().strip()
    return ns or parent_strategy, nh


def _reflect_on_episode(
    *,
    ep_dir: Path,
    instruction: str,
    success: bool,
    steps: int,
    agent_log: str,
    prev_lessons: str,
    port: int,
    model: str = "gpt-6.2-sol",
) -> str:
    refl_prompt = f"""You are the self-reflection module of Embodied-Reflexion (Memory-Only RSI).
An embodied episode just finished on a Dev scene.
- Instruction: {instruction}
- Outcome: task_complete={success} (steps used: {steps})
- Prior lessons:
{prev_lessons or '(none yet)'}

- Excerpt of the episode execution log:
{agent_log[-4500:]}

Task: Write an UPDATED, concise, generalizable `lessons.md` (max 450 words) capturing:
1. Reliable perception / RGB-to-3D geometric calibration & wrist-camera servoing rules (NEVER hardcode a fixed table z, fixed pixel coordinates, or fixed object color/pose!).
2. Effective grasp/push/contact/compliance strategies and exact failure modes to avoid.
3. Short step-by-step verification checklist before calling evaluate.

Write ONLY the updated markdown content directly to `./lessons_next.md`."""
    _run_codex(refl_prompt, ep_dir, port=0, timeout=240.0, log_file=ep_dir / "reflection.log", model=model)
    next_f = ep_dir / "lessons_next.md"
    if next_f.is_file() and next_f.read_text().strip():
        return next_f.read_text().strip()
    return prev_lessons


def run_episode(
    *,
    sim: RemoteSimServer,
    harness: str,
    model: str,
    task: str,
    subset: str,
    variant: str,
    scene: str,
    seed: int,
    layout_id: int,
    instruction: str | None,
    ep_dir: Path,
    lessons_text: str | None,
    step_budget: int = 35,
    skill_dir: Path | None = None,
    gepa_strategy: str | None = None,
    gepa_helper: str | None = None,
    robot_override: str | None = None,
    allow_evaluate: bool | None = None,
    layout_hash: str | None = None,
) -> tuple[EpisodeRecord, str]:
    if ep_dir.exists():
        shutil.rmtree(ep_dir, ignore_errors=True)
    ep_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RG_CLI_SRC, ep_dir / "rg_cli.py")
    (ep_dir / "obs").mkdir(exist_ok=True)
    if allow_evaluate is None:
        allow_evaluate = str(subset).startswith("Dev-") or str(subset) == "DevExplore"

    skill_catalog_text = None
    if skill_dir and (skill_dir / "skills.py").is_file():
        dst_lib = ep_dir / "skill_library"
        if dst_lib.exists():
            shutil.rmtree(dst_lib)
        shutil.copytree(skill_dir, dst_lib)
        cat_f = skill_dir / "catalog.json"
        skill_catalog_text = cat_f.read_text() if cat_f.is_file() else (skill_dir / "skills.py").read_text()[:1800]

    has_helper_py = False
    if gepa_helper:
        helper_name = "enpire_helper.py" if harness == "enpire_official" else "gepa_helper.py"
        (ep_dir / helper_name).write_text(gepa_helper)
        has_helper_py = True

    t0 = time.monotonic()
    reset_body: dict[str, Any] = {
        "task": task, "variant": variant, "seed": int(seed), "scene": scene, "step_budget": step_budget,
        "allow_evaluate": bool(allow_evaluate), "host_secret": sim.host_secret,
    }
    if robot_override:
        reset_body["robot"] = robot_override
    if instruction:
        reset_body["instruction"] = instruction
    if layout_hash:
        reset_body["layout_hash"] = layout_hash
    try:
        res = _http(sim.port, "reset", reset_body)
        if isinstance(res, dict) and "RENDER_INCOMPLETE" in str(res.get("error", "")) and str(reset_body.get("variant") or "") != "dev":
            raise RuntimeError(str(res["error"]))
    except Exception as exc:
        print(f"  [RemoteSimServer] /reset error ({type(exc).__name__}: {exc}); restarting sim server once...", flush=True)
        sim.restart()
        reset_body["host_secret"] = sim.host_secret
        res = _http(sim.port, "reset", reset_body)
    if "error" in res:
        raise RuntimeError(f"reset error: {res['error']}")

    goal_photo_path = None
    if res.get("goal_photo"):
        gp = ep_dir / "obs" / "goal_photo.png"
        gp.write_bytes(base64.b64decode(res["goal_photo"]))
        goal_photo_path = str(gp)

    if harness == "zero_shot":
        # Pure VLM direct-action Zero-Shot (ZERO Codex, ZERO Bash/Python, ZERO MCP/search, ZERO evaluate!)
        from vlm_zeroshot import run_vlm_zeroshot_episode
        (ep_dir / "prompt.txt").write_text(res.get("instruction", ""))
        rc, agent_log = run_vlm_zeroshot_episode(
            sim=sim,
            ep_dir=ep_dir,
            instruction=res.get("instruction", ""),
            arms=res.get("arms", []),
            cameras=res.get("cameras", []),
            step_budget=int(res.get("step_budget", step_budget)),
            goal_photo_path=goal_photo_path,
            model=model,
            reasoning_effort=os.environ.get("RUA_REASONING_EFFORT", "medium"),
            provider=os.environ.get("RUA_MODEL_PROVIDER", "auto"),
            api_base=os.environ.get("RUA_API_BASE") or None,
            api_key_env=os.environ.get("RUA_API_KEY_ENV") or None,
        )
    else:
        prompt = _build_episode_prompt(
            instruction=res.get("instruction", ""),
            arms=res.get("arms", []),
            cameras=res.get("cameras", []),
            step_budget=int(res.get("step_budget", step_budget)),
            goal_photo_path="./obs/goal_photo.png" if goal_photo_path else None,
            lessons_text=lessons_text,
            mode=harness,
            skill_catalog_text=skill_catalog_text,
            gepa_strategy_text=gepa_strategy,
            has_helper_py=has_helper_py,
            allow_evaluate=bool(allow_evaluate),
            enable_perception_tools=(harness == "enpire_official"),
        )
        (ep_dir / "prompt.txt").write_text(prompt)
        _p_port = int(getattr(sim, "sam3_port", 18114) or 18114) if harness == "enpire_official" else 0
        from agy_seal import is_antigravity_model as _is_agy_m
        _ep_timeout = 1080.0 if _is_agy_m(model) else 720.0
        rc, agent_log = _run_codex(prompt, ep_dir, port=sim.port, timeout=_ep_timeout, log_file=ep_dir / "agent.log", allow_evaluate=bool(allow_evaluate), model=model, perception_port=_p_port)
    chk = _http(sim.port, "check", {"host_secret": sim.host_secret})
    if not isinstance(chk, dict) or chk.get("error") or not isinstance(chk.get("final"), dict):
        raise RuntimeError(f"Host /check returned invalid verdict: {chk}")
    final = chk["final"]
    ep_steps = int(chk.get("steps", chk.get("steps_used", 0)))
    if rc != 0 and ep_steps == 0:
        raise RuntimeError(f"{harness} provider/auth outage (rc={rc}, steps=0); refusing to record bogus failure")
    wall = round(time.monotonic() - t0, 1)
    rec = EpisodeRecord(
        harness=harness,
        model=model,
        task=task,
        subset=subset,
        robot=robot_override or sim.robot,
        scene=scene,
        variant=variant,
        layout_id=layout_id,
        success=bool(final.get("success", False)),
        score=float(final.get("score", 0.0)),
        steps=int(chk.get("steps", chk.get("steps_used", 0))),
        wall_seconds=wall,
        error="" if rc == 0 else f"codex_rc={rc}",
    )
    (ep_dir / "result.json").write_text(json.dumps({"record": rec.__dict__, "check": chk}, indent=2, default=float))
    return rec, agent_log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", choices=["zero_shot", "embodied_reflexion", "embodied_voyager", "embodied_gepa"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", default=str(EVOBENCH / "manifests" / "public_v5.json"), help="Path to benchmark manifest JSON (default: manifests/public_v5.json)")
    ap.add_argument("--subsets", default="G-Scene,G-Obj,G-Task,G-All")
    ap.add_argument("--dev-episodes", type=int, default=3, help="Dev exploration episodes for RSI harnesses")
    ap.add_argument("--max-per-subset", type=int, default=2)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ssh-host", default="local")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default="medium", help="VLM reasoning effort (default: medium)")
    ap.add_argument("--provider", default="auto", choices=["auto", "openai_compat", "anthropic", "codex_oauth", "agy_bridge"], help="VLM backend provider")
    ap.add_argument("--api-base", default="", help="OpenAI-compatible /v1 API base URL (e.g. vLLM, OpenRouter, Gemini, OpenAI)")
    ap.add_argument("--api-key-env", default="", help="Environment variable holding the API key for --api-base")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--lessons-file", default=None, help="Load pre-frozen lessons.md and skip Dev exploration (for G-Emb / resume)")
    ap.add_argument("--subset-alias", default=None, help="Override recorded subset name (e.g. G-Emb when running held-out robot on Dev layouts)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip (subset, layout_id) pairs already present in results.jsonl")
    ap.add_argument("--include-dev", action="store_true", help="For zero_shot, also evaluate Dev subset (default: OOD-only)")
    args = ap.parse_args()

    os.environ["RUA_REASONING_EFFORT"] = args.effort
    if args.provider != "auto":
        os.environ["RUA_MODEL_PROVIDER"] = args.provider
    if args.api_base:
        os.environ["RUA_API_BASE"] = args.api_base
    if args.api_key_env:
        os.environ["RUA_API_KEY_ENV"] = args.api_key_env

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = json.loads(Path(args.suite).read_text())
    wanted_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.harness == "zero_shot" and not args.include_dev:
        wanted_subsets = [s for s in wanted_subsets if s != "Dev"]
    from metrics import build_manifest_map as _rh_mmap, valid_completed_keys as _rh_valid_keys
    _rh_manifest = _rh_mmap(suite, args.task, args.max_per_subset)
    results_file_pre = out_dir / "results.jsonl"
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_file_pre.is_file():
        _want_keys = {((args.subset_alias or "Dev") if s == "Dev" else s, k) for s in wanted_subsets for k in range(args.max_per_subset)}
        _clean_keys = _rh_valid_keys(
            results_file_pre,
            task=args.task,
            harness=args.harness,
            model=args.model,
            max_per_subset=args.max_per_subset,
            manifest_map=None if args.subset_alias else _rh_manifest,
        )
        if _want_keys.issubset(_clean_keys):
            print(f"[{args.harness}] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    sim = RemoteSimServer(args.ssh_host, args.gpu, args.robot, out_dir / "sim_server.log")
    sim.start()
    try:
        lessons = ""
        frozen_skill_dir: Path | None = None
        frozen_gepa_strategy: str | None = None
        frozen_gepa_helper: str | None = None

        if args.harness in ("embodied_reflexion", "embodied_voyager", "embodied_gepa") and not args.lessons_file:
            (out_dir / "results.jsonl").unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
        if args.lessons_file:
            lessons = Path(args.lessons_file).read_text().strip()
            print(f"[{args.harness}] Loaded pre-frozen lessons from {args.lessons_file} ({len(lessons)} chars).", flush=True)
        elif args.harness == "embodied_reflexion":
            print(f"[{args.harness}] Running {args.dev_episodes} Dev RSI exploration episodes on {args.task}...", flush=True)
            dev_scenes = ["dev_wood"]
            for k in range(args.dev_episodes):
                sc = dev_scenes[k % len(dev_scenes)]
                ep_dir = out_dir / f"dev_explore_ep{k+1:02d}"
                rec, alog = run_episode(
                    sim=sim, harness=args.harness, model=args.model,
                    task=args.task, subset="Dev-Explore", variant="dev", scene=sc,
                    seed=100 + k, layout_id=k, instruction=None,
                    ep_dir=ep_dir, lessons_text=lessons or None,
                )
                print(f"  Dev-Explore ep{k+1} ({sc}): success={rec.success} score={rec.score} steps={rec.steps}", flush=True)
                lessons = _reflect_on_episode(
                    ep_dir=ep_dir, instruction=f"{args.task} (dev)", success=rec.success,
                    steps=rec.steps, agent_log=alog, prev_lessons=lessons, port=sim.port, model=args.model,
                )
                (out_dir / "frozen_lessons.md").write_text(lessons)
            print(f"[{args.harness}] Frozen lessons.md ({len(lessons)} chars) ready for zero-shot transfer.", flush=True)
        elif args.harness == "embodied_voyager":
            print(f"[{args.harness}] Running {args.dev_episodes} Dev Skill-Library RSI episodes on {args.task}...", flush=True)
            skill_dir = out_dir / "frozen_skill_library"
            dev_scenes = ["dev_wood"]
            for k in range(args.dev_episodes):
                sc = dev_scenes[k % len(dev_scenes)]
                ep_dir = out_dir / f"dev_voyager_ep{k+1:02d}"
                rec, alog = run_episode(
                    sim=sim, harness=args.harness, model=args.model,
                    task=args.task, subset="Dev-Explore", variant="dev", scene=sc,
                    seed=100 + k, layout_id=k, instruction=None,
                    ep_dir=ep_dir, lessons_text=None,
                    skill_dir=skill_dir if (skill_dir / "skills.py").is_file() else None,
                )
                print(f"  Dev-Voyager ep{k+1} ({sc}): success={rec.success} score={rec.score} steps={rec.steps}", flush=True)
                _distill_voyager_skills(
                    ep_dir=ep_dir, skill_dir=skill_dir, instruction=f"{args.task} (dev)",
                    success=rec.success, steps=rec.steps, agent_log=alog, port=sim.port, model=args.model,
                )
            frozen_skill_dir = skill_dir if (skill_dir / "skills.py").is_file() else None
            print(f"[{args.harness}] Frozen skill_library ready: {frozen_skill_dir is not None}", flush=True)
        elif args.harness == "embodied_gepa":
            print(f"[{args.harness}] Running {args.dev_episodes}-gen Pareto Reflective Archive RSI on {args.task}...", flush=True)
            archive: list[dict[str, Any]] = []
            dev_scenes = ["dev_wood"]
            cur_strategy = ""
            cur_helper = ""
            for k in range(args.dev_episodes):
                sc = dev_scenes[k % len(dev_scenes)]
                ep_dir = out_dir / f"dev_gepa_gen{k:02d}"
                rec, alog = run_episode(
                    sim=sim, harness=args.harness, model=args.model,
                    task=args.task, subset="Dev-Explore", variant="dev", scene=sc,
                    seed=100 + k, layout_id=k, instruction=None,
                    ep_dir=ep_dir, lessons_text=None,
                    gepa_strategy=cur_strategy or None,
                    gepa_helper=cur_helper or None,
                )
                entry = {
                    "gen": k, "scene": sc, "success": rec.success,
                    "score": rec.score, "steps": rec.steps,
                    "strategy": cur_strategy, "helper": cur_helper,
                }
                archive.append(entry)
                (out_dir / "gepa_archive.json").write_text(json.dumps(archive, indent=2))
                print(f"  Dev-GEPA gen{k} ({sc}): success={rec.success} score={rec.score} steps={rec.steps}", flush=True)
                # Select Pareto-best parent so far (strictly binary task_complete, -steps — zero partial score!)
                best = max(archive, key=lambda x: (1 if x["success"] else 0, -x["steps"], x["gen"]))
                summary = "\n".join(
                    f"  gen{a['gen']}: task_complete={a['success']} steps={a['steps']}"
                    for a in archive
                )
                cur_strategy, cur_helper = _mutate_gepa_candidate(
                    ep_dir=ep_dir, parent_strategy=best["strategy"], parent_helper=best["helper"],
                    archive_summary=summary, instruction=f"{args.task} (dev)",
                    success=rec.success, score=rec.score, steps=rec.steps, agent_log=alog, port=sim.port, model=args.model,
                )
            # Freeze final evolved candidate (prefer best verified or latest mutated if all succeeded)
            champ = max(archive, key=lambda x: (1 if x["success"] else 0, -x["steps"], x["gen"]))
            frozen_gepa_strategy = cur_strategy or champ["strategy"]
            frozen_gepa_helper = cur_helper or champ["helper"]
            champ_dir = out_dir / "frozen_champion"
            champ_dir.mkdir(exist_ok=True)
            (champ_dir / "strategy.md").write_text(frozen_gepa_strategy)
            if frozen_gepa_helper:
                (champ_dir / "gepa_helper.py").write_text(frozen_gepa_helper)
            print(f"[{args.harness}] Frozen Pareto champion ready (strategy={len(frozen_gepa_strategy)}c, helper={len(frozen_gepa_helper)}c).", flush=True)

        # Evaluate frozen harness on Dev + requested shift subsets
        results_file = out_dir / "results.jsonl"
        done_keys = (
            _rh_valid_keys(
                results_file,
                task=args.task,
                harness=args.harness,
                model=args.model,
                max_per_subset=args.max_per_subset,
                manifest_map=None if args.subset_alias else _rh_manifest,
            )
            if args.skip_existing else set()
        )
        layouts = [x for x in suite["layouts"] if x.get("task") == args.task]
        # 1. Strictly paired Dev evaluation layouts from suite JSON (NEVER silently synthesize unpaired 10000+k Dev layouts!)
        if "Dev" in wanted_subsets:
            dev_lays = [x for x in layouts if x.get("subset") == "Dev"][:args.max_per_subset]
            if len(dev_lays) < args.max_per_subset:
                raise RuntimeError(
                    f"Suite missing required Dev layouts for {args.task}: found {len(dev_lays)} < {args.max_per_subset}. "
                    f"Refusing to synthesize unpaired Dev seeds; pass a valid public_v5.json manifest."
                )
            for k, lay in enumerate(dev_lays):
                sc = lay["scene"]
                rec_sub = args.subset_alias or "Dev"
                if (rec_sub, k) in done_keys:
                    print(f"  [Skip existing {rec_sub} {k}]", flush=True)
                    continue
                ep_dir = out_dir / f"eval_{rec_sub}_{k:02d}"
                rec, _ = run_episode(
                    sim=sim, harness=args.harness, model=args.model,
                    task=args.task, subset=rec_sub, variant=lay.get("variant", "dev"), scene=sc,
                    seed=int(lay["seed"]), layout_id=k, instruction=lay.get("instruction"),
                    ep_dir=ep_dir, lessons_text=lessons or None,
                    step_budget=args.step_budget,
                    skill_dir=frozen_skill_dir,
                    gepa_strategy=frozen_gepa_strategy,
                    gepa_helper=frozen_gepa_helper,
                    robot_override=lay.get("robot") or args.robot,
                    layout_hash=lay.get("layout_hash"),
                )
                append_jsonl(results_file, rec)
                print(f"  [Eval {rec_sub} {k}] ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s)", flush=True)

        # 2. Shift subsets from suite JSON
        for sub in wanted_subsets:
            if sub == "Dev":
                continue
            sub_layouts = [x for x in layouts if x.get("subset") == sub][:args.max_per_subset]
            if len(sub_layouts) < args.max_per_subset:
                raise RuntimeError(
                    f"Suite missing required {sub} layouts for {args.task}: found {len(sub_layouts)} < {args.max_per_subset}."
                )
            for idx, lay in enumerate(sub_layouts):
                if (sub, idx) in done_keys:
                    print(f"  [Skip existing {sub} {idx}]", flush=True)
                    continue
                ep_dir = out_dir / f"eval_{sub}_{idx:02d}"
                rec, _ = run_episode(
                    sim=sim, harness=args.harness, model=args.model,
                    task=args.task, subset=sub, variant=lay["variant"], scene=lay["scene"],
                    seed=int(lay["seed"]), layout_id=idx, instruction=lay.get("instruction"),
                    ep_dir=ep_dir, lessons_text=lessons or None,
                    step_budget=args.step_budget,
                    skill_dir=frozen_skill_dir,
                    gepa_strategy=frozen_gepa_strategy,
                    gepa_helper=frozen_gepa_helper,
                    robot_override=lay.get("robot") or args.robot,
                    layout_hash=lay.get("layout_hash"),
                )
                append_jsonl(results_file, rec)
                print(f"  [Eval {sub} {idx} ({lay['scene']}/{lay['variant']})] ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s)", flush=True)

        records = load_jsonl(results_file)
        summary = summarize_records(records)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n" + format_markdown_table({args.harness: summary}), flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
