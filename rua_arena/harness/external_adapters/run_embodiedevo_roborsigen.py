"""Official Einsia/EmbodiedEvo (arXiv:2610.18867) Campaign Runner for RoboRSI-Gen.

Executes the 100% NATIVE upstream `Einsia/EmbodiedEvo` self-evolving coding agent
architecture (`orchestrator.session.Session`, `simulators.execution.CodeTask`,
`orchestrator.session_client.py`, upstream `playground.md` & `test.md`, and
`codex exec` with `skills/` + `lessons/` freeze):
  - Stage 1 (Playground / Dev RSI): runs native EmbodiedEvo Playground session(s)
    on Dev scene(s) (`dev_wood`, `dev_living`) where Codex iteratively observes
    RGB + live pinhole calibration, writes `submission/solution.py`, executes via
    `python scripts/env.py exec submission/solution.py`, may `reset()`, and
    distills transferable code into `skills/` and diagnostic notes into `lessons/`.
  - Freeze: snapshots `skills/` and `lessons/` into `frozen_harness/` with SHA-256
    integrity records.
  - Stage 2 (Frozen Test / Zero-Shot OOD Transfer): for each held-out evaluation
    episode (`Dev`, `G-Scene`, `G-Obj`, `G-Task`, `G-All`), launches a fresh
    workspace with `frozen_harness/{skills,lessons}` mounted read-only (`chmod a-w`)
    and `reset()` strictly forbidden (`phase="test"`).
  - Strictly fixed base model (`gpt-6.2-sol`, fast/ultrafast OFF) and NO DEPTH / NO GT.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

EVOBENCH = Path(__file__).resolve().parents[3]
EXT_DIR = Path(os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(EVOBENCH / "external_harnesses")))
EMBODIEDEVO_ROOT = EXT_DIR / "EmbodiedEvo"
EMBODIEDEVO_PY = Path(os.environ.get("RUA_EMBODIEDEVO_PYTHON", os.environ.get("RUA_HARNESS_PYTHON", sys.executable)))
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]
PROVIDER_HOME = Path(os.environ.get("RUA_PROVIDER_HOME", str(Path.home() / ".codex")))

if str(RSI_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_HARNESS_DIR))

from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import RemoteSimServer  # noqa: E402
from v31_budget import effective_dev_rollouts, effective_playground_timeout  # noqa: E402


# Worker script executed inside `.venv_embodiedevo` (Python 3.11) so it imports
# EmbodiedEvo's genuine upstream `Session`, `CodeTask`, `session_client`, and `launch_agent`.
_WORKER_SCRIPT = r"""
import contextlib, hashlib, json, os, shutil, socket, stat, subprocess, sys, tempfile, threading, time
from pathlib import Path

cfg = json.loads(sys.stdin.read())
ee_root = Path(cfg["embodiedevo_root"])
sys.path.insert(0, str(ee_root))

from orchestrator.session import ExecutionTimeout, Session
from orchestrator.session_client import receive, send
from orchestrator.launch_agent import agent_argv
from simulators.roborsigen import RoboRSIGenCodeTask


def _chmod_readonly(path: Path) -> None:
    if path.is_symlink() or not path.exists():
        return
    if path.is_file():
        path.chmod(path.stat().st_mode & ~0o222)
        return
    for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
        for name in files:
            p = Path(root) / name
            if p.is_symlink():
                continue
            with contextlib.suppress(OSError):
                p.chmod(p.stat().st_mode & ~0o222)
        for name in dirs:
            p = Path(root) / name
            if p.is_symlink():
                continue
            with contextlib.suppress(OSError):
                p.chmod(p.stat().st_mode & ~0o222)
    with contextlib.suppress(OSError):
        path.chmod(path.stat().st_mode & ~0o222)


def _chmod_writable(path: Path) -> None:
    if path.is_symlink() or not path.exists():
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        root_p = Path(root)
        if not root_p.is_symlink():
            with contextlib.suppress(OSError):
                root_p.chmod(root_p.stat().st_mode | 0o700)
        kept = []
        for name in dirs:
            p = root_p / name
            if p.is_symlink():
                continue
            with contextlib.suppress(OSError):
                p.chmod(p.stat().st_mode | 0o700)
            kept.append(name)
        dirs[:] = kept
        for name in files:
            p = root_p / name
            if p.is_symlink():
                continue
            with contextlib.suppress(OSError):
                p.chmod(p.stat().st_mode | 0o600)


def _prepare_workspace(run_dir: Path, phase: str, frozen_harness: str | None) -> Path:
    ws = run_dir / "workspace"
    if ws.exists():
        _chmod_writable(ws)
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    for d in ("primitives", "scripts", "skills", "lessons", "submission", "observations", "scratch"):
        (ws / d).mkdir(exist_ok=True)

    # Copy EmbodiedEvo's genuine upstream templates & client
    tpl_root = ee_root / "tasks" / "RoboDojo" / "Workspace"
    shutil.copyfile(tpl_root / f"{phase}.md", ws / "instruction.md")
    shutil.copyfile(ee_root / "tasks" / "RoboRSIGen" / "primitives.md", ws / "primitives" / "primitives.md")
    shutil.copyfile(ee_root / "orchestrator" / "session_client.py", ws / "scripts" / "env.py")
    (ws / "scripts" / "env.py").chmod(0o755)
    (ws / "submission" / "solution.py").write_text(
        "# Task understanding and next-step rationale:\n"
        "# Read the current task instruction and inspect initial observations.\n\n"
        "print(get_instruction())\n",
        encoding="utf-8",
    )

    if frozen_harness and Path(frozen_harness).is_dir():
        fh = Path(frozen_harness)
        for comp in ("skills", "lessons"):
            src = fh / comp
            if src.is_dir():
                shutil.rmtree(ws / comp)
                shutil.copytree(src, ws / comp)
    else:
        for comp in ("skills", "lessons"):
            ex = tpl_root / comp / "example.md"
            if ex.is_file():
                shutil.copyfile(ex, ws / comp / "example.md")
    return ws


final_run_dir = Path(cfg["run_dir"]).resolve()
final_run_dir.mkdir(parents=True, exist_ok=True)
# Run Codex inside an isolated /tmp directory physically detached from evobench/tools/
run_dir = Path(cfg["iso_run_dir"]).resolve() if cfg.get("iso_run_dir") else Path(tempfile.mkdtemp(prefix="rg_ee_iso_", dir="/tmp")).resolve()
run_dir.mkdir(parents=True, exist_ok=True)
phase = cfg["phase"]
ws = _prepare_workspace(run_dir, phase, cfg.get("frozen_harness"))

env = RoboRSIGenCodeTask(
    env_endpoint=cfg["env_endpoint"],
    reset_body=cfg["reset_body"],
    max_steps=int(cfg["step_budget"]),
    max_rollouts=int(cfg.get("max_rollouts", 4 if phase == "playground" else 1)),
    instruction_override=cfg.get("instruction"),
    host_secret=cfg.get("host_secret"),
)

session = Session(
    env,
    run_dir,
    phase=phase,
    seed=int(cfg["seed"]),
    budget=int(cfg["exec_budget"]),
    seconds=float(cfg["timeout_s"]),
    execution_seconds=180.0,
    fps=4,
)

(run_dir / ".reset_confirmed").write_text("1", encoding="utf-8")
if not bool(cfg.get("reset_body", {}).get("allow_evaluate", False)):
    _inst_pre = ws / "instruction.md"
    if _inst_pre.is_file():
        _txt_pre = _inst_pre.read_text(encoding="utf-8").replace(
            "The environment reports official task success.",
            "During Test evaluation, official task success is hidden; verify task completion visually from camera observations.",
        )
        _inst_pre.write_text(_txt_pre, encoding="utf-8")

# Enforce EmbodiedEvo's read-only boundaries (frozen skills/lessons in Test!)
for ro_name in ("instruction.md", "primitives", "scripts"):
    _chmod_readonly(ws / ro_name)
if phase == "test":
    for ro_name in ("skills", "lessons"):
        _chmod_readonly(ws / ro_name)

# Unix domain socket must have a short path on macOS (<104 bytes)
sock_path = Path(f"/tmp/ee_rg_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
if sock_path.exists():
    sock_path.unlink()

prompt = (
    "Read instruction.md and primitives/primitives.md first. "
    "Work autonomously toward the phase goal. "
    "Interact using `python3 scripts/env.py exec submission/solution.py` (or `status`, `finish`). "
    "Camera frames in observations/ are native-resolution PNGs (`current_cam_*.png`); inspect them "
    "and use live camera_calibration in observations/<step>/observation.json to compute accurate 3D targets. "
    "Never hardcode Dev coordinates. Finish the session with `python3 scripts/env.py finish` when done."
)
if phase == "playground":
    prompt += (
        " Remember: this is Playground (Dev RSI). Before finishing, distill general, observation-driven "
        "Python helper routines into `skills/` and failure/recovery diagnostics into `lessons/` so a fresh "
        "Test agent in unseen rooms/objects/task variants can reuse them without your chat history. "
        "Note: the robot snippet sandbox allows ONLY `numpy`, `math`, and local `skills.<module>` imports, and disallows `_` variable names and `divmod`."
    )
else:
    prompt += (
        " Remember: this is Stage-2 frozen Test evaluation (`reset()` and simulator `evaluate` are strictly forbidden). "
        "Compose your evolved `skills/` and `lessons/` cleanly; each `submission/solution.py` submission shares the single "
        "episode native action step budget (`steps_remaining`). "
        "Note: the robot snippet sandbox allows ONLY `numpy`, `math`, and local `skills.<module>` imports, and disallows `_` variable names and `divmod`."
    )

sys.path.insert(0, str(Path(cfg["rsi_harness_dir"])))
from agy_seal import (
    agy_stream_cli_args,
    create_sealed_agy_home,
    is_antigravity_model,
    parse_agy_stream_output,
    sanitize_agy_env,
    wrap_agy_command,
)
from codex_seal import CODEX_BIN, create_sealed_codex_home, sanitize_env, sealed_codex_args, wrap_codex_command
use_agy = is_antigravity_model(cfg["model"])
os.chmod(ws.parent, 0o711)
os.environ["EMBODIEDEVO_WORKSPACE"] = str(ws.resolve())
os.environ["EMBODIEDEVO_SKILLS_DIR"] = str((ws / "skills").resolve())
_ro_ws_paths = [ws / n for n in ("instruction.md", "primitives", "scripts") if (ws / n).exists()]
if phase == "test":
    _ro_ws_paths.extend(ws / n for n in ("skills", "lessons") if (ws / n).exists())
if use_agy:
    sealed_home, agy_settings_path, agy_agent_name = create_sealed_agy_home(prefix="rg_ee_agy_", mode="cli")
    raw_argv = agy_stream_cli_args(
        model=cfg["model"],
        effort=cfg.get("reasoning_effort", "medium"),
        agent_name=agy_agent_name,
        settings_path=agy_settings_path,
    )
    argv = wrap_agy_command(
        raw_argv,
        sealed_home=sealed_home,
        allowed_rw_dirs=[ws],
        allowed_ro_dirs=_ro_ws_paths,
        allowed_sockets=[sock_path],
    )
    agent_env = sanitize_agy_env(dict(os.environ), sealed_home, workdir=ws)
else:
    sealed_home = create_sealed_codex_home(prefix="rg_ee_codex_")
    raw_argv = [
        CODEX_BIN, "exec",
        *sealed_codex_args(model=cfg["model"], effort=cfg.get("reasoning_effort", "medium"), sandbox="workspace-write"),
        "-C", str(ws),
        "-",
    ]
    argv = wrap_codex_command(
        raw_argv,
        sealed_home=sealed_home,
        allowed_rw_dirs=[ws],
        allowed_ro_dirs=_ro_ws_paths,
        allowed_sockets=[sock_path],
    )
    agent_env = sanitize_env(dict(os.environ), sealed_home, workdir=ws)
if os.geteuid() == 0:
    from codex_seal import LINUX_UNPRIV_GID as _EE_GID
    for _rp in _ro_ws_paths:
        if _rp.is_symlink():
            continue
        try:
            os.chown(_rp, 0, _EE_GID)
            os.chmod(_rp, 0o550 if _rp.is_dir() else 0o440)
        except OSError:
            pass
        if _rp.is_dir():
            for _sub in _rp.rglob("*"):
                if _sub.is_symlink():
                    continue
                try:
                    os.chown(_sub, 0, _EE_GID)
                    os.chmod(_sub, 0o550 if _sub.is_dir() else 0o440)
                except OSError:
                    pass
agent_env.pop("EMBODIEDEVO_SKILLS_DIR", None)
agent_env["EMBODIEDEVO_SOCKET"] = str(sock_path)
agent_env["EMBODIEDEVO_WORKSPACE"] = str(ws)

t0 = time.time()
rc = -1
err = ""
stdout_file = sealed_home / "codex_stdout.log"
stderr_file = sealed_home / "codex_stderr.log"

# Serve the Unix socket on the MAIN thread so EmbodiedEvo's upstream SIGALRM deadline() works natively!
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
    listener.bind(str(sock_path))
    ws_st = ws.stat()
    try:
        os.chown(sock_path, ws_st.st_uid, ws_st.st_gid)
    except OSError:
        pass
    os.chmod(sock_path, 0o600)
    listener.listen(8)
    listener.settimeout(0.25)

    prompt_file = sealed_home / "codex_prompt.txt"
    if use_agy:
        prompt_file.write_text(json.dumps({"event": "user", "message": {"content": prompt}}) + "\n", encoding="utf-8")
    else:
        prompt_file.write_text(prompt, encoding="utf-8")
    os.chmod(prompt_file, 0o600)
    with prompt_file.open("r", encoding="utf-8") as fin, stdout_file.open("w", encoding="utf-8") as fout, stderr_file.open("w", encoding="utf-8") as ferr:
        import signal as _sig_inner
        proc = subprocess.Popen(
            argv,
            cwd=str(ws),
            env=agent_env,
            stdin=fin,
            stdout=fout,
            stderr=ferr,
            text=True,
            start_new_session=True,
        )
        def _reap_inner_pgrp(*_a):
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, _sig_inner.SIGKILL)
        def _on_worker_term(_sn, _fr):
            _reap_inner_pgrp()
            raise SystemExit(143)
        _sig_inner.signal(_sig_inner.SIGTERM, _on_worker_term)
        deadline_at = t0 + float(cfg["timeout_s"]) + 30.0
        try:
            while proc.poll() is None:
                if time.time() > deadline_at:
                    err = f"codex timeout after {cfg['timeout_s']}s"
                    with contextlib.suppress(OSError):
                        os.killpg(proc.pid, _sig_inner.SIGTERM)
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=10)
                    # ALWAYS SIGKILL the entire inner process group even if leader already exited on SIGTERM!
                    _reap_inner_pgrp()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=5)
                    break
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn, contextlib.suppress(BrokenPipeError, ConnectionResetError, TimeoutError):
                    conn.settimeout(10)
                    with conn.makefile("rwb") as stream:
                        req = None
                        try:
                            # Anti-symlink-traversal guard: strip any agent-planted symlinks inside workspace before host writes
                            for _sp in list(ws.rglob("*")):
                                if _sp.is_symlink():
                                    with contextlib.suppress(OSError):
                                        _sp.unlink()
                            req = receive(stream)
                            resp = session.handle(req)
                        except (ValueError, PermissionError, ConnectionError, OSError) as exc:
                            import re as _re_rpc
                            _m = _re_rpc.sub(r"/(?:mnt|Users|root)/[^\s\x27\x22:,)]+", "<host-path>", str(exc)[:180])
                            resp = {"ok": False, "error": f"{type(exc).__name__}: {_m}", "status": session.status()}
                        except ExecutionTimeout as exc:
                            import re as _re_rpc
                            _m = _re_rpc.sub(r"/(?:mnt|Users|root)/[^\s\x27\x22:,)]+", "<host-path>", str(exc)[:180])
                            resp = {"ok": False, "error": f"ExecutionTimeout: {_m}", "status": session.status()}
                        except Exception as exc:
                            resp = {"ok": False, "error": f"{type(exc).__name__}: internal_exec_error", "status": session.status()}
                        if req is not None:
                            session.record_rpc(req, resp)
                        send(stream, resp)
            rc = proc.wait(timeout=15) if proc.poll() is None else proc.returncode
        finally:
            import signal as _sig_ee_fin
            try:
                os.killpg(proc.pid, _sig_ee_fin.SIGTERM)
            except OSError:
                pass
            time.sleep(0.15)
            try:
                os.killpg(proc.pid, _sig_ee_fin.SIGKILL)
            except OSError:
                pass
            session.closed = True
            if sock_path.exists():
                with contextlib.suppress(OSError):
                    sock_path.unlink()
            session.save()
            _chmod_writable(ws)
            for log_f in (stdout_file, stderr_file):
                if log_f.is_file():
                    shutil.copy2(log_f, final_run_dir / log_f.name)
            shutil.rmtree(sealed_home, ignore_errors=True)
            # Persist isolated artifacts back into final_run_dir (strictly reject symlinks!)
            from codex_seal import safe_copy_back
            safe_copy_back(run_dir, final_run_dir)
            shutil.rmtree(run_dir, ignore_errors=True)

wall_s = round(time.time() - t0, 1)
stdout_final = final_run_dir / "codex_stdout.log"
stderr_final = final_run_dir / "codex_stderr.log"
stdout_txt = stdout_final.read_text(encoding="utf-8", errors="ignore") if stdout_final.is_file() else ""
stderr_txt = stderr_final.read_text(encoding="utf-8", errors="ignore") if stderr_final.is_file() else ""
if use_agy and stdout_txt:
    _agy_ok, _agy_resp, _agy_meta, _agy_trace = parse_agy_stream_output(stdout_txt)
    (final_run_dir / "agy_trace.log").write_text(
        "\n".join(_agy_trace) + ("\n=== FINAL ===\n" + _agy_resp if _agy_resp else ""),
        encoding="utf-8",
    )
    if rc == 0 and not _agy_ok:
        rc = 1
        if not err:
            err = f"agy_rc=1: {_agy_meta.get('error') or _agy_meta.get('status') or 'failed'}"

ok, score, chk = env.final_check()
verdict_ok = bool(isinstance(chk, dict) and not chk.get("error") and isinstance(chk.get("final"), dict))
if not verdict_ok and not err:
    err = f"host_check_failed: {chk.get('error') if isinstance(chk, dict) else chk}"
# Strictly trust host final_check() ONLY (never override failed final state with stale mid-episode latch!)

result = {
    "success": bool(ok),
    "score": float(score),
    "steps": int(env.control_steps),
    "verdict_ok": verdict_ok,
    "rollouts_used": int(getattr(env, "rollouts_used", 1)),
    "final_scene": str(getattr(env, "current_scene", "") or ""),
    "final_seed": int(getattr(env, "current_seed", 0) or 0),
    "executions_used": int(session.used),
    "wall_seconds": wall_s,
    "returncode": rc,
    "error": err or ("" if rc == 0 else f"codex rc={rc}: {(stderr_txt or stdout_txt)[-250:]}"),
    "check": chk,
}
Path(cfg["out_json"]).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
"""


def _run_native_embodiedevo_episode(
    *,
    env_endpoint: str,
    task: str,
    variant: str,
    scene: str,
    seed: int,
    robot: str,
    model: str,
    step_budget: int,
    exec_budget: int,
    phase: str,
    run_dir: Path,
    frozen_harness: Path | None = None,
    instruction: str | None = None,
    timeout_s: int = 720,
    reasoning_effort: str = "medium",
    max_rollouts: int = 4,
    host_secret: str | None = None,
    layout_hash: str | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_json = run_dir / "embodiedevo_result.json"
    out_json.unlink(missing_ok=True)
    reset_body: dict[str, Any] = {
        "task": task,
        "variant": variant,
        "scene": scene,
        "seed": int(seed),
        "robot": robot,
        "step_budget": int(step_budget),
        "allow_evaluate": bool(phase == "playground"),
        "host_secret": host_secret,
    }
    if instruction:
        reset_body["instruction"] = instruction
    if layout_hash:
        reset_body["layout_hash"] = layout_hash

    cfg = {
        "embodiedevo_root": str(EMBODIEDEVO_ROOT),
        "provider_home": str(PROVIDER_HOME),
        "rsi_harness_dir": str(RSI_HARNESS_DIR),
        "env_endpoint": env_endpoint,
        "reset_body": reset_body,
        # Strict anti-leak: Session metadata receives opaque seed=0 during Test (true seed stays in reset_body)
        "seed": int(seed) if phase == "playground" else 0,
        "step_budget": int(step_budget),
        "exec_budget": int(exec_budget),
        "max_rollouts": int(max_rollouts),
        "phase": phase,
        "run_dir": str(run_dir),
        "frozen_harness": str(frozen_harness) if frozen_harness else None,
        "instruction": instruction,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "timeout_s": int(timeout_s),
        "host_secret": host_secret,
        "out_json": str(out_json),
    }
    t0 = time.time()
    import tempfile as _tf_ee
    iso_run_dir = Path(_tf_ee.mkdtemp(prefix="rg_ee_iso_", dir="/tmp")).resolve()
    cfg["iso_run_dir"] = str(iso_run_dir)
    _wf_fd, _wf_path = _tf_ee.mkstemp(prefix="rg_ee_worker_", suffix=".py", dir="/tmp")
    proc_rc = -1
    proc_stdout = ""
    proc_stderr = ""
    timeout_err = ""
    outer_timeout = int(timeout_s) + 300
    try:
        os.fchmod(_wf_fd, 0o700)
        with os.fdopen(_wf_fd, "w", encoding="utf-8") as _wfh:
            _wfh.write(_WORKER_SCRIPT)
        _reset_confirmed = False
        _wproc = subprocess.Popen(
            [str(EMBODIEDEVO_PY), "-u", _wf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(EMBODIEDEVO_ROOT),
            text=True,
            start_new_session=True,
        )
        try:
            proc_stdout, proc_stderr = _wproc.communicate(input=json.dumps(cfg), timeout=outer_timeout)
            proc_rc = _wproc.returncode
        except subprocess.TimeoutExpired as _te:
            import signal as _sig_ee
            # First send SIGTERM so worker's _on_worker_term reaps inner agent pgrp cleanly, then SIGKILL worker pgrp!
            try:
                os.killpg(_wproc.pid, _sig_ee.SIGTERM)
                _wproc.wait(timeout=4)
            except Exception:
                pass
            try:
                os.killpg(_wproc.pid, _sig_ee.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                _wproc.kill()
            try:
                _out_k, _err_k = _wproc.communicate(timeout=15)
            except Exception:
                _out_k, _err_k = "", ""
            proc_rc = 124
            _te_out = (_te.stdout or "") if isinstance(_te.stdout, str) else (_te.stdout or b"").decode(errors="replace")
            _te_err = (_te.stderr or "") if isinstance(_te.stderr, str) else (_te.stderr or b"").decode(errors="replace")
            proc_stdout = _te_out + (_out_k or "")
            proc_stderr = _te_err + (_err_k or "")
            timeout_err = f"worker subprocess timeout after {outer_timeout}s"
            _reset_confirmed = (iso_run_dir / ".reset_confirmed").is_file()
            # Best-effort copy back AFTER entire worker process group is dead (zero copy-back race!)
            if iso_run_dir.is_dir():
                try:
                    from codex_seal import safe_copy_back as _ee_safe_cb
                    _ee_safe_cb(iso_run_dir, run_dir)
                except Exception:
                    pass
        except BaseException:
            import signal as _sig_ee_c
            try:
                os.killpg(_wproc.pid, _sig_ee_c.SIGTERM)
                _wproc.wait(timeout=3)
            except Exception:
                pass
            try:
                os.killpg(_wproc.pid, _sig_ee_c.SIGKILL)
            except OSError:
                try:
                    _wproc.kill()
                except OSError:
                    pass
            try:
                _wproc.wait(timeout=5)
            except Exception:
                pass
            raise
    finally:
        try:
            os.unlink(_wf_path)
        except OSError:
            pass
        shutil.rmtree(iso_run_dir, ignore_errors=True)
    (run_dir / "worker_stdout.log").write_text(proc_stdout[-15000:], encoding="utf-8")
    (run_dir / "worker_stderr.log").write_text(proc_stderr[-15000:], encoding="utf-8")
    if proc_rc == 0 and out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    if timeout_err:
        # Query live host-authenticated /check ONLY if current episode reset was confirmed!
        chk_ok, chk_score, chk_steps, verdict_ok = False, 0.0, 0, False
        if _reset_confirmed:
            try:
                import urllib.request as _ur_ee
                _req = _ur_ee.Request(
                    f"{env_endpoint.rstrip('/')}/check",
                    data=json.dumps({"host_secret": host_secret}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with _ur_ee.urlopen(_req, timeout=20) as _resp:
                    _chk = json.loads(_resp.read().decode("utf-8"))
                if isinstance(_chk, dict) and not _chk.get("error") and isinstance(_chk.get("final"), dict):
                    verdict_ok = True
                    chk_ok = bool(_chk["final"].get("success", _chk["final"].get("task_complete", False)))
                    chk_score = float(_chk["final"].get("score", 0.0) or 0.0)
                    chk_steps = int(_chk.get("steps", _chk.get("steps_used", 0)) or 0)
            except Exception:
                pass
        return {
            "success": chk_ok,
            "score": chk_score,
            "steps": chk_steps,
            "verdict_ok": verdict_ok,
            "rollouts_used": int(max_rollouts),
            "wall_seconds": round(time.time() - t0, 1),
            "returncode": 124,
            "error": timeout_err if (not verdict_ok or chk_steps == 0) else f"timeout_scored: {timeout_err}",
        }
    return {
        "success": False,
        "score": 0.0,
        "steps": 0,
        "verdict_ok": False,
        "wall_seconds": round(time.time() - t0, 1),
        "returncode": proc_rc,
        "error": f"worker failed (rc={proc_rc}): {(proc_stderr or proc_stdout)[-300:]}",
    }


def _freeze_harness(playground_ws: Path, frozen_dir: Path) -> dict[str, str]:
    if frozen_dir.exists():
        shutil.rmtree(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for comp in ("skills", "lessons"):
        src = playground_ws / comp
        dst = frozen_dir / comp
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(dst.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(frozen_dir))
                digests[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    (frozen_dir / "freeze_manifest.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")
    return digests


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 100% native official Einsia/EmbodiedEvo on RoboRSI-Gen")
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--subsets", default="Dev,G-Scene,G-Obj,G-Task,G-All")
    ap.add_argument("--dev-episodes", type=int, default=1, help="Number of Dev Playground sessions (default 1)")
    ap.add_argument("--max-dev-rollouts", type=int, default=4, help="Hard cap on total Dev rollouts inside Playground (unified 4-rollout protocol)")
    ap.add_argument("--max-per-subset", type=int, default=1)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--ssh-host", default="robodojo-pro5k-8gpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--playground-exec-budget", type=int, default=30)
    ap.add_argument("--test-exec-budget", type=int, default=25)
    ap.add_argument("--timeout-s", type=int, default=720)
    ap.add_argument("--frozen-harness-dir", default="", help="Optional pre-frozen EmbodiedEvo skills/lessons dir (skip Playground)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    from agy_seal import is_antigravity_model as _is_agy_ee
    if _is_agy_ee(args.model) and int(args.timeout_s) == 720:
        args.timeout_s = 1080
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text())
    from metrics import atomic_write_text as _ee_atomic, build_manifest_map as _ee_mmap, valid_completed_keys as _ee_valid_keys
    _ee_manifest = _ee_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _ee_valid_keys(results_jsonl, task=args.task, harness="embodiedevo_official", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_ee_manifest)
        if args.skip_existing else set()
    )
    layouts = [x for x in suite["layouts"] if x["task"] == args.task]
    want_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_jsonl.is_file():
        _want_keys = {(s, k) for s in want_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[EmbodiedEvo] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    sim = RemoteSimServer(ssh_host=args.ssh_host, gpu=args.gpu, robot=args.robot, log_path=out_dir / "sim_server.log")
    sim.start()
    endpoint = f"http://127.0.0.1:{sim.port}"
    try:
        if args.frozen_harness_dir:
            frozen_dir = Path(args.frozen_harness_dir).resolve()
        elif args.skip_existing and (out_dir / "frozen_harness" / "freeze_manifest.json").is_file() and __import__("metrics").dev_summary_matches_model(out_dir / "dev_rsi_summary.json", args.model, required_framework="embodiedevo_official") is not None:
            frozen_dir = out_dir / "frozen_harness"
            print(f"[EmbodiedEvo] Stage 1: Reusing existing frozen_harness -> {frozen_dir}", flush=True)
        else:
            (out_dir / "dev_rsi_summary.json").unlink(missing_ok=True)
            shutil.rmtree(out_dir / "frozen_harness", ignore_errors=True)
            results_jsonl.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            eff_max_rollouts = effective_dev_rollouts(args.task, args.max_dev_rollouts)
            # Symmetric chained Playground sessions (2 rollouts/session, carrying skills/lessons forward)
            # matching RPent's 2-attempt sessions so hard tasks never starve at 2 rollouts due to a single timeout!
            rollouts_per_session = 2
            max_sessions = eff_max_rollouts  # Dynamic top-up: up to 1 session per remaining rollout if sessions use <2 rollouts!
            eff_pg_timeout = max(args.timeout_s, 720)
            eff_pg_execs = max(args.playground_exec_budget, 25)
            print(
                f"[EmbodiedEvo] Stage 1: dynamic chained Playground sessions on {args.task} "
                f"(max_rollouts={eff_max_rollouts}, up to {rollouts_per_session}/session, timeout={eff_pg_timeout}s/session)...",
                flush=True,
            )
            dev_scenes = ["dev_wood"]
            carry_harness: Path | None = None
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            total_rollouts_used = 0
            last_pg_idx = 0
            pg_history: list[dict[str, Any]] = []
            for i in range(max_sessions):
                rem = eff_max_rollouts - total_rollouts_used
                if rem <= 0:
                    break
                sess_cap = min(rollouts_per_session, rem)
                sc = dev_scenes[total_rollouts_used % len(dev_scenes)]
                sd = 101 + total_rollouts_used
                pg_dir = out_dir / f"playground_{i:02d}"
                for _ri in range(4):
                    if pg_dir.exists():
                        shutil.rmtree(pg_dir, ignore_errors=True)
                    sim.ensure_healthy()
                    endpoint = f"http://127.0.0.1:{sim.port}"
                    res = _run_native_embodiedevo_episode(
                        env_endpoint=endpoint,
                        task=args.task,
                        variant="dev",
                        scene=sc,
                        seed=sd,
                        robot=args.robot,
                        model=args.model,
                        step_budget=args.step_budget,
                        exec_budget=eff_pg_execs,
                        phase="playground",
                        run_dir=pg_dir,
                        frozen_harness=carry_harness,
                        timeout_s=eff_pg_timeout,
                        reasoning_effort=args.reasoning_effort,
                        max_rollouts=sess_cap,
                        host_secret=sim.host_secret,
                    )
                    if "RENDER_INCOMPLETE" in str(res.get("error") or "") and int(res.get("steps") or 0) == 0 and _ri < 3:
                        sd += 100
                        print(f"  [EmbodiedEvo Playground sess={i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                        continue
                    break
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"EmbodiedEvo Playground provider/auth outage (steps=0, err={res.get('error')})")
                used_now = max(1, int(res.get("rollouts_used", 1)))
                total_rollouts_used += used_now
                last_pg_idx = i
                if res.get("success"):
                    passed_scenes.add(str(res.get("final_scene") or sc))
                    passed_seeds.add(int(res.get("final_seed") or sd))
                pg_history.append({
                    "session": i, "scene": sc, "seed": sd,
                    "success": bool(res.get("success")), "score": float(res.get("score", 0.0)),
                    "steps": int(res.get("steps", 0)), "rollouts_used": used_now,
                    "wall_seconds": float(res.get("wall_seconds", 0.0)),
                })
                print(
                    f"  [EmbodiedEvo Playground sess={i+1} ({sc})] ok={res.get('success')} score={res.get('score')} "
                    f"steps={res.get('steps')} rollouts={used_now} (cum={total_rollouts_used}/{eff_max_rollouts}) "
                    f"execs={res.get('executions_used')} ({res.get('wall_seconds')}s) err={str(res.get('error', ''))[:80]}",
                    flush=True,
                )
                if (pg_dir / "workspace").is_dir():
                    snap_dir = out_dir / f"playground_{i:02d}_snapshot"
                    snap_digests = _freeze_harness(pg_dir / "workspace", snap_dir)
                    if snap_digests or carry_harness is None:
                        carry_harness = snap_dir
                        last_pg_idx = i
                __import__("metrics").atomic_write_text(out_dir / "dev_rsi_summary.json", json.dumps({
                    "framework": "embodiedevo_official",
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "max_dev_rollouts": eff_max_rollouts,
                    "dev_rollouts_used": total_rollouts_used,
                    "passed_dev_scenes": sorted(passed_scenes),
                    "passed_dev_seeds": sorted(passed_seeds),
                    "dev_mastery": bool(len(passed_seeds) >= 2),
                    "sessions": pg_history,
                }, indent=2))
                if len(passed_seeds) >= 2:
                    print(f"  [EmbodiedEvo] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; freezing early.", flush=True)
                    break

            frozen_dir = out_dir / "frozen_harness"
            src_ws = out_dir / f"playground_{last_pg_idx:02d}" / "workspace"
            if src_ws.is_dir():
                digests = _freeze_harness(src_ws, frozen_dir)
            elif carry_harness is not None and carry_harness.is_dir():
                digests = _freeze_harness(carry_harness, frozen_dir)
            else:
                digests = _freeze_harness(src_ws, frozen_dir)
            print(
                f"[EmbodiedEvo] Frozen skills/lessons snapshot -> {frozen_dir} ({len(digests)} files: {list(digests.keys())[:10]})",
                flush=True,
            )

        print(f"[EmbodiedEvo] Stage 2: Frozen zero-shot OOD Test evaluation on {want_subsets}...", flush=True)
        for subset in want_subsets:
            eval_items = [x for x in layouts if x["subset"] == subset][: args.max_per_subset]
            if len(eval_items) < args.max_per_subset:
                raise RuntimeError(f"Suite missing required {subset} layouts for {args.task}: found {len(eval_items)} < {args.max_per_subset}")

            for k, item in enumerate(eval_items):
                if (subset, k) in existing_keys:
                    print(f"  [Skip existing {subset} {k}]", flush=True)
                    continue
                ep_robot = item.get("robot") or args.robot
                for _ee_try in range(2):
                    _test_dir = out_dir / f"test_{subset}_{k:02d}"
                    if _test_dir.exists():
                        for _p in _test_dir.rglob("*"):
                            if not _p.is_symlink():
                                try:
                                    _p.chmod(_p.stat().st_mode | 0o700)
                                except OSError:
                                    pass
                        shutil.rmtree(_test_dir, ignore_errors=True)
                    sim.ensure_healthy()
                    endpoint = f"http://127.0.0.1:{sim.port}"
                    res = _run_native_embodiedevo_episode(
                        env_endpoint=endpoint,
                        task=args.task,
                        variant=item["variant"],
                        scene=item["scene"],
                        seed=int(item["seed"]),
                        robot=ep_robot,
                        model=args.model,
                        step_budget=args.step_budget,
                        exec_budget=args.test_exec_budget,
                        phase="test",
                        run_dir=out_dir / f"test_{subset}_{k:02d}",
                        frozen_harness=frozen_dir,
                        instruction=item.get("instruction"),
                        timeout_s=args.timeout_s,
                        reasoning_effort=args.reasoning_effort,
                        host_secret=sim.host_secret,
                        layout_hash=item.get("layout_hash"),
                    )
                    _err_l = str(res.get("error") or "").lower()
                    _verdict_ok = bool(res.get("verdict_ok", False))
                    _sim_alive = sim.is_alive()
                    _is_sim = (not _sim_alive) or (not _verdict_ok) or any(t in _err_l for t in ("connection refused", "connection reset", "remotedisconnected", "host_check_failed"))
                    _is_api = any(t in _err_l for t in ("space routing discovery failed", "reconnecting... 5/5", "502 bad gateway", "503 service unavailable"))
                    _premature_prose = (int(res.get("steps") or 0) == 0 and int(res.get("executions_used") or 0) == 0 and not bool(res.get("success", False)))
                    if _ee_try == 0 and ((not _verdict_ok) or (int(res.get("steps") or 0) == 0 and (_is_sim or _is_api)) or _premature_prose):
                        if _is_sim:
                            print(f"  [EmbodiedEvo] Sim/verdict failure (sim_alive={_sim_alive}, verdict_ok={_verdict_ok}); restarting GPU {sim.gpu} sim and retrying once...", flush=True)
                            sim.restart()
                        elif _is_api:
                            print(f"  [EmbodiedEvo] Transient API outage at steps=0; retrying in 30s...", flush=True)
                            time.sleep(30)
                        else:
                            print(f"  [EmbodiedEvo] Premature 0-step/0-exec prose exit; retrying once...", flush=True)
                        continue
                    if not _verdict_ok:
                        raise RuntimeError(f"EmbodiedEvo missing valid host verdict on GPU {sim.gpu}: {res.get('error')}")
                    break
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"EmbodiedEvo Test provider/auth outage (steps=0, err={res.get('error')})")
                rec = EpisodeRecord(
                    harness="embodiedevo_official",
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
                    f"  [EmbodiedEvo Test {subset} {k} ({item['scene']}/{item['variant']})] "
                    f"ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s) {rec.error[:80]}",
                    flush=True,
                )

        all_recs = load_jsonl(results_jsonl)
        summ = summarize_records(all_recs)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        md = format_markdown_table({"embodiedevo_official": summ})
        (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md, flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
