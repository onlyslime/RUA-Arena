"""100% Native Official NVlabs/ASPIRE (arXiv:2607.00272) Runner for RoboRSI-Gen.

Upgraded native architecture:
  - Uses our native `cap_harness.roborsigen` embodiment plugin (`RoboRSIGenAdapter`,
    `RoboRSIGenMotionPlanner`) registered inside `external_harnesses/NVlabs_ASPIRE/src/cap_harness/`
  - Connects ASPIRE's upstream `Sam3Provider` -> REAL N3 GPU SAM 3.1 (`sam3.1_multiplex.pt`)
    and `ContactGraspNetProvider` -> N3 6-DoF grasp planner
  - Executes generated policies & probes through ASPIRE's native `CapApi`, `ToolRegistry`,
    `ProgramExecutor`, `RunRecorder`, and `TracedProvider` via `cap_exec.py` (while also
    allowing direct `rg_cli.py` low-level step control when fine servoing is needed)
  - Follows upstream `.claude/skills/iterative-debugging/` (`SKILL.md`, `subagent-prompt.md`,
    `verifier-prompt.md`):
      Stage 1A (Worker/Proposer): explores Dev scenes with real SAM 3.1 + native `cap_harness`,
        debugs by failure mode, writes reusable skills + `skill_report.json`.
      Stage 1B (Independent Verifier Gate): fresh agent (no proposer logs!) verifies proposed
        skills on an unseen Dev seed -> promotes ONLY verified skills into `frozen_skill_library/`.
      Stage 2 (Frozen Zero-Shot OOD Transfer): evaluates frozen promoted skills + real SAM 3.1
        across Dev, G-Scene, G-Obj, G-Task, G-Instr, G-Emb, and true 5-in-1 G-All.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EVOBENCH = Path(__file__).resolve().parents[3]
ASPIRE_ROOT = Path(os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(EVOBENCH / "external_harnesses"))) / "NVlabs_ASPIRE"
ASPIRE_SRC = ASPIRE_ROOT / "src"
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]
VENV_PY = os.environ.get("RUA_ASPIRE_PYTHON", os.environ.get("RUA_HARNESS_PYTHON", sys.executable))

for p in (ASPIRE_SRC, RSI_HARNESS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cap_harness import contracts as aspire_contracts  # noqa: E402
from cap_harness.providers.sam3.client import Sam3Provider  # noqa: E402
from cap_harness.roborsigen.adapter import RoboRSIGenAdapter  # noqa: E402
from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import CODEX_BIN, NODE_DIR, PROVIDER_HOME, RG_CLI_SRC, RemoteSimServer, _http  # noqa: E402


def load_aspire_canonical_docs() -> dict[str, str]:
    base = ASPIRE_ROOT / ".claude" / "skills" / "iterative-debugging"
    docs: dict[str, str] = {}
    for name in ("SKILL.md", "subagent-prompt.md", "verifier-prompt.md"):
        f = base / name
        if f.is_file():
            docs[name] = f.read_text(encoding="utf-8")
    return docs


_CAP_EXEC_CLIENT_SRC = r"""#!/usr/bin/env python3
# Opaque RPC client for native cap_harness runtime (zero host paths exposed).
import json, os, socket, sys, time

def main():
    sock_path = os.environ.get("ASPIRE_RPC_SOCKET", "")
    if not sock_path:
        sys.stderr.write("ASPIRE_RPC_SOCKET is not set\n")
        sys.exit(2)
    req = json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd()}).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(360.0)
        for _att in range(40):
            try:
                s.connect(sock_path)
                break
            except BlockingIOError:
                if _att == 39:
                    raise
                time.sleep(0.25)
        s.sendall(req)
        s.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
    resp = json.loads(b"".join(chunks).decode("utf-8"))
    if resp.get("stdout"):
        sys.stdout.write(resp["stdout"])
    if resp.get("stderr"):
        sys.stderr.write(resp["stderr"])
    sys.exit(int(resp.get("rc", 1)))

if __name__ == "__main__":
    main()
"""


def _scrub_host_paths(text: str) -> str:
    ev = str(EVOBENCH)
    return text.replace(ev, "<harness>").replace(str(EVOBENCH.parent), "<workspace>")


def _snapshot_skill_tree(skill_dir: Path, *, require_root_ro: bool = False) -> dict[str, str] | None:
    """Snapshot regular non-symlink files & sha256 under skill_dir (overlayfs index=off safe: no non-persistent st_ino!)."""
    import hashlib as _hl_st
    if not skill_dir.is_dir() or skill_dir.is_symlink():
        return None
    if require_root_ro and os.geteuid() == 0:
        dst = skill_dir.lstat()
        if dst.st_uid != 0 or (dst.st_mode & 0o222) != 0:
            return None
    files: dict[str, str] = {}
    for p in sorted(skill_dir.rglob("*")):
        rel = str(p.relative_to(skill_dir))
        if p.is_symlink():
            return None
        if require_root_ro and os.geteuid() == 0:
            pst = p.lstat()
            if pst.st_uid != 0 or (pst.st_mode & 0o222) != 0:
                return None
        if p.is_file():
            files[rel] = _hl_st.sha256(p.read_bytes()).hexdigest()
    return files


def _verify_skill_tree(skill_dir: Path, snap: dict[str, str], *, require_root_ro: bool = False) -> bool:
    cur = _snapshot_skill_tree(skill_dir, require_root_ro=require_root_ro)
    return cur is not None and cur == snap


def _start_aspire_rpc_server(
    *,
    sock_path: Path,
    iso_dir: Path,
    port: int,
    sam3_port: int,
    task: str,
    seed: int,
    allow_evaluate: bool,
    instruction: str = "",
    ro_skill_snap: dict[str, str] | None = None,
    tampered_flag: list[bool] | None = None,
) -> tuple[Any, Any, Any, Path]:
    import socket as _sock
    import threading as _th

    if sock_path.exists():
        sock_path.unlink()
    srv = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(8)
    srv.settimeout(0.3)
    stop_ev = _th.Event()
    active_lock = _th.Lock()
    active_procs: set[subprocess.Popen] = set()
    active_threads: list[_th.Thread] = []

    from codex_seal import sanitize_env as _san_env
    host_env = _san_env(os.environ, iso_dir, workdir=iso_dir)
    host_env["RG_ENV_PORT"] = str(port)
    host_env["RG_IMG_DIR"] = str(iso_dir / "obs")
    host_env["RG_ALLOW_EVALUATE"] = "1" if allow_evaluate else "0"
    host_env["RG_TASK_NAME"] = task if allow_evaluate else "roborsigen_eval_task"
    host_env["RG_TASK_INSTRUCTION"] = str(instruction or "Solve the tabletop manipulation task.")
    host_env["RG_TASK_SEED"] = str(seed if allow_evaluate else 0)
    host_env["CAP_HARNESS_SAM3_PORT"] = str(sam3_port)
    host_env["CAP_HARNESS_SAM3_URL"] = f"http://127.0.0.1:{sam3_port}"
    host_env["CAP_HARNESS_GRASPNET_URL"] = f"http://127.0.0.1:{sam3_port}"
    host_env["NO_PROXY"] = "127.0.0.1,localhost"
    host_env["PYTHONPATH"] = f"{ASPIRE_SRC}"

    from codex_seal import LINUX_UNPRIV_GID, LINUX_UNPRIV_UID, _prep_linux_unpriv_paths, build_seatbelt_profile, can_use_linux_setpriv, can_use_seatbelt
    use_linux_setpriv = can_use_linux_setpriv()
    if not use_linux_setpriv and not can_use_seatbelt():
        raise RuntimeError("macOS Seatbelt (sandbox-exec) or Linux setpriv is required for ASPIRE host-side runtime_cli confinement.")
    import tempfile as _tf
    host_sb_dir = Path(_tf.mkdtemp(prefix="rg_aspire_sb_", dir="/tmp")).resolve()
    rt_sb_file = host_sb_dir / "aspire_rt.sb"
    if use_linux_setpriv:
        _prep_linux_unpriv_paths(
            allowed_rw_dirs=[iso_dir],
            allowed_ro_dirs=[ASPIRE_SRC, ASPIRE_ROOT / "configs", Path(VENV_PY).parent.parent],
        )
    else:
        rt_sb_file.write_text(
            build_seatbelt_profile(
                allowed_rw_dirs=[iso_dir],
                allowed_ro_dirs=[ASPIRE_SRC, ASPIRE_ROOT / "configs", Path(VENV_PY).parent.parent],
            ),
            encoding="utf-8",
        )

    def _handle_conn(conn) -> None:
            with conn:
                try:
                    conn.settimeout(30.0)
                    raw = b""
                    while not raw.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        raw += chunk
                    req = json.loads(raw.decode("utf-8"))
                    argv = [str(a) for a in (req.get("argv") or [])]
                    # Confine cwd strictly inside iso_dir
                    req_cwd = Path(str(req.get("cwd") or iso_dir)).resolve()
                    try:
                        req_cwd.relative_to(iso_dir)
                        run_cwd = req_cwd
                    except ValueError:
                        run_cwd = iso_dir
                    # Strictly validate RPC argv: only allowed subcommands and no path escaping iso_dir!
                    _allowed_sub = {"inspect", "sam3", "unproject", "grasp", "exec", "look", "move", "gripper", "compliance", "park", "evaluate", "--help", "-h"}
                    if not argv or argv[0] not in _allowed_sub:
                        raise PermissionError(f"disallowed runtime_cli subcommand: {argv[:1]}")
                    _path_flags = {"--program", "--out", "--output", "--run-out", "--image", "--file", "--path"}
                    for _i, _tok in enumerate(argv):
                        _val = _tok
                        _is_eq_path = False
                        if _tok.startswith("--") and "=" in _tok:
                            _fk, _fv = _tok.split("=", 1)
                            if _fk in _path_flags or "/" in _fv or ".." in _fv:
                                _val = _fv
                                _is_eq_path = True
                        _is_path = _is_eq_path or (_i > 0 and argv[_i - 1] in _path_flags) or ("/" in _tok) or (".." in _tok)
                        if _is_path and (_is_eq_path or not _tok.startswith("--")):
                            _cand = (run_cwd / _val).resolve() if not Path(_val).is_absolute() else Path(_val).resolve()
                            try:
                                _cand.relative_to(iso_dir)
                            except ValueError:
                                raise PermissionError(f"path escapes episode workspace: {_tok}")
                    if ro_skill_snap is not None and not _verify_skill_tree(iso_dir / "skill_library", ro_skill_snap, require_root_ro=use_linux_setpriv):
                        if tampered_flag is not None:
                            tampered_flag[0] = True
                        raise PermissionError("skill_library tampered or replaced during read-only verification/evaluation")
                    if use_linux_setpriv:
                        rt_cmd = [
                            "setpriv", f"--reuid={LINUX_UNPRIV_UID}", f"--regid={LINUX_UNPRIV_GID}",
                            "--clear-groups", "--no-new-privs",
                            VENV_PY, "-m", "cap_harness.roborsigen.runtime_cli", *argv,
                        ]
                    else:
                        if not rt_sb_file.is_file():
                            raise RuntimeError("ASPIRE Seatbelt profile missing; refusing unsealed runtime_cli execution.")
                        rt_cmd = ["sandbox-exec", "-f", str(rt_sb_file), VENV_PY, "-m", "cap_harness.roborsigen.runtime_cli", *argv]
                    with active_lock:
                        if stop_ev.is_set():
                            raise RuntimeError("ASPIRE RPC server shutting down; refusing new runtime_cli call.")
                        _p = subprocess.Popen(
                            rt_cmd,
                            cwd=str(run_cwd),
                            env=host_env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            start_new_session=True,
                        )
                        active_procs.add(_p)
                    try:
                        _so, _se = _p.communicate(timeout=300.0)
                        _rc = _p.returncode
                    except subprocess.TimeoutExpired:
                        try:
                            import signal as _sig_asp
                            os.killpg(_p.pid, _sig_asp.SIGKILL)
                        except OSError:
                            _p.kill()
                        _so, _se = _p.communicate(timeout=15)
                        _rc = 124
                        _se = (_se or "") + "\n[RPC_TIMEOUT]"
                    finally:
                        import signal as _sig_asp_fin
                        try:
                            os.killpg(_p.pid, _sig_asp_fin.SIGKILL)
                        except OSError:
                            pass
                        with active_lock:
                            active_procs.discard(_p)
                    if ro_skill_snap is not None and not _verify_skill_tree(iso_dir / "skill_library", ro_skill_snap, require_root_ro=use_linux_setpriv):
                        if tampered_flag is not None:
                            tampered_flag[0] = True
                        raise PermissionError("skill_library tampered or replaced during RPC execution")
                    resp = {
                        "rc": _rc,
                        "stdout": _scrub_host_paths(_so or ""),
                        "stderr": _scrub_host_paths(_se or ""),
                    }
                except Exception as exc:
                    resp = {"rc": 1, "stdout": "", "stderr": _scrub_host_paths(f"{type(exc).__name__}: {exc}\n")}
                try:
                    conn.sendall(json.dumps(resp).encode("utf-8"))
                except OSError:
                    pass

    def _serve() -> None:
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            _wt = _th.Thread(target=_handle_conn, args=(conn,), daemon=True)
            with active_lock:
                active_threads.append(_wt)
            _wt.start()

    th = _th.Thread(target=_serve, daemon=True)
    th.start()
    def _drain_rpc() -> None:
        stop_ev.set()
        for _round in range(2):
            with active_lock:
                procs = list(active_procs)
                threads = list(active_threads)
            import signal as _sig_dr
            for _pp in procs:
                try:
                    if _round == 0:
                        os.killpg(_pp.pid, _sig_dr.SIGTERM)
                    else:
                        os.killpg(_pp.pid, _sig_dr.SIGKILL)
                except OSError:
                    try:
                        if _round == 0:
                            _pp.terminate()
                        else:
                            _pp.kill()
                    except OSError:
                        pass
            for _pp in procs:
                try:
                    _pp.wait(timeout=2.0)
                except Exception:
                    try:
                        _pp.kill()
                        _pp.wait(timeout=1.0)
                    except Exception:
                        pass
            for _wt_i in threads:
                _wt_i.join(timeout=5.0)
    th._drain_rpc = _drain_rpc  # type: ignore[attr-defined]
    return srv, stop_ev, th, host_sb_dir


def _run_aspire_codex(
    prompt: str,
    workdir: Path,
    *,
    port: int,
    sam3_port: int,
    task: str,
    seed: int,
    model: str = "gpt-6.2-sol",
    allow_evaluate: bool = False,
    instruction: str = "",
    timeout: float = 900.0,
    log_file: Path | None = None,
    ro_skill_dir: bool = False,
) -> tuple[int, str]:
    import secrets
    import tempfile
    from codex_seal import create_sealed_codex_home, safe_copy_back, sanitize_env, sealed_codex_args, wrap_codex_command
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    iso_dir = Path(tempfile.mkdtemp(prefix="rg_aspire_iso_", dir="/tmp")).resolve()
    _HOST_ONLY_FILES = {"result.json", "sim_check.json", "roborsigen_result.json", "embodiedevo_result.json", "seek_result.json", "dev_rsi_summary.json", "summary.json", "results.jsonl"}
    for item in workdir.iterdir():
        if item.name in _HOST_ONLY_FILES or item.is_symlink():
            continue
        dst = iso_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, symlinks=False)
        else:
            shutil.copy2(item, dst)
    from agy_seal import is_antigravity_model, run_agy_cli
    use_agy = is_antigravity_model(model)
    sealed_home = None if use_agy else create_sealed_codex_home(prefix="rg_aspire_codex_")
    online_sim = int(port) > 0
    sock_path: Path | None = None
    rpc_srv = None
    rpc_stop = None
    rpc_th = None
    host_sb_dir: Path | None = None
    _ro_skill_snap = _snapshot_skill_tree(iso_dir / "skill_library") if (ro_skill_dir and (iso_dir / "skill_library").is_dir()) else None
    _tampered_flag = [False]
    if online_sim:
        sock_path = Path(f"/tmp/asp_rpc_{os.getpid()}_{secrets.token_hex(4)}.sock")
        rpc_srv, rpc_stop, rpc_th, host_sb_dir = _start_aspire_rpc_server(
            sock_path=sock_path,
            iso_dir=iso_dir,
            port=port,
            sam3_port=sam3_port,
            task=task,
            seed=seed,
            allow_evaluate=allow_evaluate,
            instruction=instruction,
            ro_skill_snap=_ro_skill_snap,
            tampered_flag=_tampered_flag,
        )
    try:
        if use_agy:
            env_extra: dict[str, str] = {
                "RG_IMG_DIR": str(iso_dir / "obs"),
                "RG_ALLOW_EVALUATE": "1" if allow_evaluate else "0",
            }
            if online_sim and sock_path is not None:
                env_extra["RG_ENV_PORT"] = str(port)
                env_extra["ASPIRE_RPC_SOCKET"] = str(sock_path)
            _ro_dirs = [iso_dir / "skill_library"] if (ro_skill_dir and (iso_dir / "skill_library").is_dir()) else []
            return run_agy_cli(
                prompt,
                iso_dir,
                model=model,
                effort="medium",
                timeout=timeout,
                allowed_rw_dirs=[iso_dir],
                allowed_ro_dirs=_ro_dirs,
                allowed_sockets=[sock_path] if sock_path is not None else (),
                env_extra=env_extra,
                log_file=log_file,
                sim_port=port,
            )
        assert sealed_home is not None
        env = sanitize_env(dict(os.environ), sealed_home, workdir=iso_dir)
        if online_sim and sock_path is not None:
            env["RG_ENV_PORT"] = str(port)
            env["ASPIRE_RPC_SOCKET"] = str(sock_path)
        else:
            env.pop("RG_ENV_PORT", None)
            env.pop("ASPIRE_RPC_SOCKET", None)
        env["RG_IMG_DIR"] = str(iso_dir / "obs")
        env["RG_ALLOW_EVALUATE"] = "1" if allow_evaluate else "0"
        raw_cmd = [
            CODEX_BIN, "exec",
            *sealed_codex_args(model=model, effort="medium", sandbox="workspace-write"),
            "-C", str(iso_dir),
            "-",
        ]
        _ro_dirs_c = [iso_dir / "skill_library"] if (ro_skill_dir and (iso_dir / "skill_library").is_dir()) else []
        cmd = wrap_codex_command(
            raw_cmd,
            sealed_home=sealed_home,
            allowed_rw_dirs=[iso_dir],
            allowed_ro_dirs=_ro_dirs_c,
            allowed_sockets=[sock_path] if sock_path is not None else (),
        )
        _TRANSIENT_TOKS = (
            "space routing discovery failed",
            "reconnecting... 5/5",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway timeout",
            "connection reset by peer",
            "remote end closed connection",
        )
        rc = 1
        out = ""
        from codex_seal import run_subprocess_pgrp as _asp_run_pgrp
        for _att in range(3):
            rc, _so, _se, _to = _asp_run_pgrp(cmd, cwd=str(iso_dir), env=env, input=prompt, timeout=timeout)
            out = _so + ("\n" + _se if _se else "")
            if _to:
                out += "\n[TIMEOUT_EXPIRED]"
                rc = 124
                break
            if rc == 0:
                break
            out_l = out.lower()
            if not any(tok in out_l for tok in _TRANSIENT_TOKS) or _att >= 2:
                break
            sim_steps = 0
            if int(port) > 0:
                try:
                    st = _http(int(port), "state", {}, timeout=5.0)
                    sim_steps = int(st.get("steps", st.get("steps_used", 0)) or 0)
                except Exception:
                    sim_steps = 0
            if sim_steps > 0:
                break
            wait_s = 30 * (_att + 1)
            print(f"  [_run_aspire_codex] transient API/routing error at steps=0 (rc={rc}); retrying in {wait_s}s ({_att+1}/2)...", flush=True)
            time.sleep(wait_s)
        if log_file:
            log_file.write_text(out, encoding="utf-8")
        return rc, out
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace"))
        out += "\n[TIMEOUT_EXPIRED]"
        if log_file:
            log_file.write_text(out, encoding="utf-8")
        return 124, out
    finally:
        if rpc_stop is not None:
            rpc_stop.set()
        if rpc_srv is not None:
            try:
                rpc_srv.close()
            except OSError:
                pass
        if sock_path is not None and sock_path.exists():
            sock_path.unlink(missing_ok=True)
        # Join RPC thread BEFORE deleting host_sb_dir so an in-flight handler never races with teardown!
        if rpc_th is not None:
            rpc_th.join(timeout=10.0)
            if hasattr(rpc_th, "_drain_rpc"):
                rpc_th._drain_rpc()
        if _ro_skill_snap is not None:
            if not _verify_skill_tree(iso_dir / "skill_library", _ro_skill_snap, require_root_ro=(os.geteuid() == 0 and not use_agy)):
                _tampered_flag[0] = True
            if _tampered_flag[0]:
                (workdir / ".skill_library_tampered").write_text("1", encoding="utf-8")
        try:
            _skip_cb = set(_HOST_ONLY_FILES) | ({"skill_library"} if ro_skill_dir else set())
            safe_copy_back(iso_dir, workdir, skip_names=_skip_cb)
        finally:
            if host_sb_dir is not None:
                shutil.rmtree(host_sb_dir, ignore_errors=True)
            shutil.rmtree(iso_dir, ignore_errors=True)
            if sealed_home is not None:
                shutil.rmtree(sealed_home, ignore_errors=True)


def _stage_native_workspace(ep_dir: Path, skill_dir: Path | None) -> str | None:
    if ep_dir.exists():
        shutil.rmtree(ep_dir, ignore_errors=True)
    ep_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RG_CLI_SRC, ep_dir / "rg_cli.py")
    (ep_dir / "obs").mkdir(exist_ok=True)
    # Stage 100% path-free stdlib Unix-socket RPC proxy (ZERO host/repo paths exposed to Codex!)
    (ep_dir / "cap_exec.py").write_text(_CAP_EXEC_CLIENT_SRC, encoding="utf-8")
    os.chmod(ep_dir / "cap_exec.py", 0o755)
    skill_catalog = None
    if skill_dir and (skill_dir / "skills.py").is_file():
        dst = ep_dir / "skill_library"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(skill_dir, dst)
        cat_f = skill_dir / "catalog.json"
        skill_catalog = cat_f.read_text() if cat_f.is_file() else (skill_dir / "skills.py").read_text()[:2000]
    return skill_catalog


def _run_native_aspire_episode(
    *,
    sim: RemoteSimServer,
    model: str,
    task: str,
    subset: str,
    variant: str,
    scene: str,
    seed: int,
    layout_id: int,
    instruction: str | None,
    ep_dir: Path,
    skill_dir: Path | None,
    robot_override: str | None,
    role_banner: str,
    step_budget: int = 35,
    layout_hash: str | None = None,
) -> tuple[EpisodeRecord, str]:
    skill_catalog = _stage_native_workspace(ep_dir, skill_dir)
    t0 = time.monotonic()
    allow_evaluate = bool(str(subset).startswith("Dev_"))
    reset_body: dict[str, Any] = {
        "task": task, "variant": variant, "seed": int(seed), "scene": scene, "step_budget": step_budget,
        "allow_evaluate": allow_evaluate, "host_secret": sim.host_secret,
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
        print(f"  [ASPIRE RemoteSimServer] /reset error ({type(exc).__name__}: {exc}); restarting sim server once...", flush=True)
        sim.restart()
        reset_body["host_secret"] = sim.host_secret
        res = _http(sim.port, "reset", reset_body)
    if "error" in res:
        raise RuntimeError(f"reset error: {res['error']}")

    goal_photo_path = None
    if res.get("goal_photo"):
        import base64
        gp = ep_dir / "obs" / "goal_photo.png"
        gp.write_bytes(base64.b64decode(res["goal_photo"]))
        goal_photo_path = str(gp)

    arms = res.get("arms", ["right"])
    cameras = res.get("cameras", ["front", "right_wrist"])
    actual_instr = res.get("instruction") or instruction or ""

    eval_tool_note = "`roborsigen.set_compliance(v, arm=...)`, `roborsigen.evaluate_task()`." if allow_evaluate else "`roborsigen.set_compliance(v, arm=...)`."
    cli_cmds = "{look,move,gripper,compliance,park,evaluate}" if allow_evaluate else "{look,move,gripper,compliance,park}"
    finish_note = (
        "- Combine SAM 3.1 masks + live pinhole intrinsics/poses + wrist-camera visual servoing; ALWAYS run `evaluate` before finishing."
        if allow_evaluate else
        "- Combine SAM 3.1 masks + live pinhole intrinsics/poses + wrist-camera visual servoing; test-time `evaluate` is disabled, so verify completion visually from RGB cameras before finishing."
    )
    prompt_lines = [
        f"You are running **Official NVlabs/ASPIRE** (`cap_harness`, native `roborsigen` adapter + REAL N3 SAM 3.1 + DA3-GIANT + GraspGenX neural grasp planner) — Role: {role_banner}.",
        f"Task instruction: {actual_instr}",
        f"Available arms: {arms} | Cameras: {cameras} | Step budget: {step_budget}.",
        "Observation policy: Strictly NO simulator depth, NO simulator GT (RGB + live camera calibration + proprioception + REAL SAM 3.1 segmentation ONLY).",
        "",
        "=== NATIVE NVlabs/ASPIRE `cap_harness` TOOLS ===",
        "1. Inspect live RGB & calibration via native `cap_harness`: `python3 ./cap_exec.py inspect --tag init`",
        "2. Segment ANY object with REAL SAM 3.1 + multi-view DA3-GIANT calibrated 3D depth (NO sim depth): `python3 ./cap_exec.py sam3 --query \"apple\" --camera front` (also `python3 ./cap_exec.py unproject --camera front --u U --v V`)",
        "3. Plan 6-DoF grasps via REAL SAM 3.1 + DA3-GIANT 3D point cloud + GraspGenX neural grasp planner (NO sim depth): `python3 ./cap_exec.py grasp --query \"apple\" --camera front`",
        "4. Execute a generated CaP policy through native `CapApi` + `ProgramExecutor` + `RunRecorder`: `python3 ./cap_exec.py exec --program ./policy.py`",
        "   Inside `./policy.py`, native ASPIRE public tools are injected automatically (exact signatures):",
        "     `get_observation()`, `get_robot_state()`, `get_task_context()`,",
        "     `segment_text(camera_name, text)` (e.g. `segment_text('front', 'apple')`),",
        "     `segment_points(camera_name, points_px)` (e.g. `segment_points('front', [[u, v]])`; note: only `math` may be imported, do NOT import `numpy`),",
        "     `seg = segment_text('front', 'apple')` returns a `SegmentationSet` (`seg.segmentations` list); pass `seg.segmentations[0].mask` to `roborsigen.project_mask_to_plane(seg.segmentations[0].mask, camera_name='front', z_world=0.03)` -> returns `{'ok', 'centroid_world', 'min_xy', 'max_xy', 'point_cloud'}` (pure RGB, NO depth!),",
        "     `move_to_pose(Pose(position=[x, y, z], quaternion_wxyz=[w, x, y, z], frame='world'), arm='primary'|'secondary')` (note: in `cap_harness` `Pose`, gripper `+Z` is the approach axis pointing DOWN toward the table, matching `get_robot_state().end_effector_poses`, `propose_grasps()`, and `select_top_down_grasp()`!),",
        "     `open_gripper(arm=...)`, `close_gripper(arm=...)`, `set_gripper(val, arm=...)`, `go_home(arm=...)`,",
        f"     {eval_tool_note}",
        "   NOTE: Because RoboRSI-Gen enforces strictly NO simulator depth (`depth_m == 0`), ALWAYS use `cap_exec.py sam3` / `cap_exec.py grasp` or `roborsigen.project_mask_to_plane(...)` instead of depth-based `mask_to_point_cloud`.",
        "   NOTE: In dual-arm tasks, `primary`='right', `secondary`='left'.",
        f"5. You may also issue direct fine-grained moves via `python3 ./rg_cli.py {cli_cmds}` when doing closed-loop wrist-camera servoing.",
        "",
        "Strategy:",
        "- Start with `inspect --tag init` and use REAL SAM 3.1 (`cap_exec.py sam3 --query ...`) to localize objects accurately across unseen rooms, lighting, and object appearances!",
        finish_note,
    ]
    if goal_photo_path:
        prompt_lines.append("- Goal target photo saved at: ./obs/goal_photo.png")
    if skill_catalog:
        prompt_lines += [
            "",
            "=== VERIFIED ASPIRE PROMOTED SKILL LIBRARY (`./skill_library/skills.py`) ===",
            "Import and compose these verifier-promoted scene-agnostic skills (NEVER rely on hardcoded Dev coordinates):",
            "Inside `./policy.py` (run via `python3 ./cap_exec.py exec --program ./policy.py`), you may directly write `from skill_library.skills import ...` or `import skill_library.skills as skills` (native CaP tools are injected automatically).",
            skill_catalog.strip(),
            "=== END SKILL LIBRARY ===",
        ]
    prompt = "\n".join(prompt_lines)
    (ep_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    from agy_seal import is_antigravity_model as _is_agy_asp
    _asp_ep_timeout = 1080.0 if _is_agy_asp(model) else 840.0
    _ro_skills = (subset == "Dev_Verifier") or (not allow_evaluate)
    rc, out = _run_aspire_codex(
        prompt, ep_dir, port=sim.port, sam3_port=sim.sam3_port,
        task=task, seed=(seed if allow_evaluate else 0), model=model, allow_evaluate=allow_evaluate,
        instruction=actual_instr, timeout=_asp_ep_timeout, log_file=ep_dir / "agent.log",
        ro_skill_dir=_ro_skills,
    )
    chk = _http(sim.port, "check", {"host_secret": sim.host_secret})
    if not isinstance(chk, dict) or chk.get("error") or not isinstance(chk.get("final"), dict):
        raise RuntimeError(f"ASPIRE host /check returned invalid verdict: {chk}")
    final = chk["final"]
    wall = round(time.monotonic() - t0, 1)
    _tampered = (ep_dir / ".skill_library_tampered").is_file()
    _ep_ok = False if _tampered else bool(final.get("success", False))
    _ep_sc = 0.0 if _tampered else float(final.get("score", 0.0))
    rec = EpisodeRecord(
        harness="aspire_official_native",
        model=model,
        task=task,
        subset=subset,
        robot=robot_override or sim.robot,
        scene=scene,
        variant=variant,
        layout_id=layout_id,
        success=_ep_ok,
        score=_ep_sc,
        steps=int(chk.get("steps", 0)),
        wall_seconds=wall,
        error=(
            "" if rc == 0 else (
                "timeout_expired" if "[TIMEOUT_EXPIRED]" in out
                else ("api_routing_error" if ("space routing discovery failed" in out.lower() or "reconnecting... 5/5" in out.lower()) and int(chk.get("steps", 0)) == 0
                else f"codex_rc={rc}")
            )
        ),
    )
    (ep_dir / "result.json").write_text(json.dumps({**dataclasses.asdict(rec), "check": chk, "layout_hash": chk.get("layout_hash")}, indent=2), encoding="utf-8")
    if int(rec.steps or 0) == 0 and __import__("metrics").is_infra_error_row(rec.error, rec.steps):
        raise RuntimeError(f"ASPIRE provider/auth outage (steps=0, err={rec.error})")
    return rec, out


def _propose_aspire_skills(
    *,
    ep_dir: Path,
    proposed_dir: Path,
    instruction: str,
    success: bool,
    steps: int,
    agent_log: str,
    port: int,
    sam3_port: int,
    task: str,
    seed: int,
    canonical_docs: dict[str, str],
    model: str = "gpt-6.2-sol",
) -> bool:
    prev_src = proposed_dir / "skills.py"
    prev_note = "(none yet; create `./proposed_skills.py` from scratch)"
    if prev_src.is_file() and prev_src.read_text().strip():
        shutil.copy2(prev_src, ep_dir / "proposed_skills.py")
        prev_note = f"Already pre-staged at `./proposed_skills.py` ({prev_src.stat().st_size} bytes). Inspect and refine it incrementally with `edit_file` instead of rewriting from scratch."
    skill_md = canonical_docs.get("SKILL.md", "")[:1400]
    prompt = f"""You are an ASPIRE Worker executing the official NVlabs/ASPIRE iterative-debugging protocol.
=== UPSTREAM SKILL.MD EXCERPT ===
{skill_md}
=== END EXCERPT ===

Dev rollout finished on RoboRSI-Gen (`cap_harness` + REAL SAM 3.1, NO depth, NO GT):
- Instruction: {instruction}
- Outcome: task_complete={success}, steps={steps}
- Existing proposed skills: {prev_note}
- Execution trace excerpt:
{agent_log[-4000:]}

Task (ASPIRE Skill Proposal):
1. Diagnose failure modes (by failure mode, not by seed) and produce concise, clean, parameterized, scene-agnostic Python skills in `./proposed_skills.py` designed to be imported as `from skill_library.skills import ...` inside `./policy.py` (run via `python3 ./cap_exec.py exec --program ./policy.py`). Inside `cap_exec.py exec`, native CaP tools (`get_observation`, `get_robot_state`, `segment_text`, `move_to_pose`, `open_gripper`, `close_gripper`, `set_gripper`, `go_home`, `roborsigen.project_mask_to_plane`, `roborsigen.set_compliance`) are ALREADY injected automatically—do NOT use `subprocess` or `Path(__file__).with_name("rg_cli.py")` (since skills live in `./skill_library/skills.py` while `rg_cli.py` is in `Path.cwd()`). AST rule: NEVER define or import leading-underscore names (`_foo`); all helper names must start with a letter. NEVER hardcode Dev table height, fixed pixels, or fixed colors.
2. Write `./proposed_catalog.json` (`name`, `signature`, `preconditions`, `verification_check`, `failure_modes_handled`).
3. Write `./skill_report.json` grading which skills worked or failed in this Dev rollout.
4. Verify `python3 -m py_compile ./proposed_skills.py` succeeds."""
    # Offline artifact-only skill proposal: strictly ZERO live simulator/robot port access (port=0)
    prop_rc, _ = _run_aspire_codex(
        prompt, ep_dir, port=0, sam3_port=0,
        task=task, seed=0, model=model, timeout=480.0, log_file=ep_dir / "aspire_proposer.log",
    )
    cand = ep_dir / "proposed_skills.py"
    if prop_rc in (0, 124) and cand.is_file() and cand.read_text().strip():
        chk = subprocess.run([VENV_PY, "-m", "py_compile", str(cand)], capture_output=True)
        if chk.returncode == 0:
            proposed_dir.mkdir(parents=True, exist_ok=True)
            (proposed_dir / "__init__.py").write_text("")
            shutil.copy2(cand, proposed_dir / "skills.py")
            for extra, dst in (("proposed_catalog.json", "catalog.json"), ("skill_report.json", "skill_report.json")):
                if (ep_dir / extra).is_file():
                    shutil.copy2(ep_dir / extra, proposed_dir / dst)
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 100% Native NVlabs/ASPIRE (cap_harness + real SAM 3.1) on RoboRSI-Gen")
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--subsets", default="Dev,G-Scene,G-Obj,G-Task,G-Instr,G-Emb,G-All")
    ap.add_argument("--dev-episodes", type=int, default=6)
    ap.add_argument("--max-per-subset", type=int, default=1)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--ssh-host", default="robodojo-pro5k-8gpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text())
    from metrics import atomic_write_text as _asp_atomic, build_manifest_map as _asp_mmap, valid_completed_keys as _asp_valid_keys
    _asp_manifest = _asp_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _asp_valid_keys(results_jsonl, task=args.task, harness="aspire_official_native", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_asp_manifest)
        if args.skip_existing else set()
    )
    wanted_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_jsonl.is_file():
        _want_keys = {(s, k) for s in wanted_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[NVlabs/ASPIRE Native] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    assert hasattr(aspire_contracts, "Observation")
    docs = load_aspire_canonical_docs()

    sim = RemoteSimServer(args.ssh_host, args.gpu, args.robot, out_dir / "sim_server.log")
    sim.start()
    sam3_url = f"http://127.0.0.1:{sim.sam3_port}"
    sam3_ok = Sam3Provider(base_url=sam3_url).health()
    print(f"[NVlabs/ASPIRE Native] cap_harness.roborsigen + REAL SAM 3.1 health={sam3_ok} at {sam3_url}", flush=True)

    (out_dir / "aspire_provenance.json").write_text(json.dumps({
        "upstream_repo": "https://github.com/NVlabs/ASPIRE",
        "paper": "arXiv:2607.00272",
        "native_plugin": "cap_harness.roborsigen.RoboRSIGenAdapter",
        "sam3_provider_healthy": bool(sam3_ok),
        "sam3_checkpoint": "sam3.1_multiplex.pt (N3 GPU 7)",
        "grasp_provider": "GraspGenX (/plan_point_clouds)",
        "loaded_canonical_docs": list(docs.keys()),
        "observation_contract": "rgb_calibrated_no_depth_no_gt",
    }, indent=2))

    try:
        dev_scenes = ["dev_wood"]
        proposed_dir = out_dir / "proposed_skills"
        frozen_dir = out_dir / "frozen_skill_library"
        promoted = False

        from v31_budget import effective_dev_rollouts
        eff_total = effective_dev_rollouts(args.task, args.dev_episodes)
        eff_prop = max(1, eff_total - 1)
        dev_summary_f = out_dir / "dev_rsi_summary.json"
        from metrics import dev_summary_matches_model as _asp_dev_ok
        _prev_dev = (
            _asp_dev_ok(dev_summary_f, args.model, required_framework="aspire_official_native")
            if args.skip_existing else None
        )
        if _prev_dev is not None and bool(_prev_dev.get("promoted", False)) and not (frozen_dir / "skills.py").is_file():
            print("[NVlabs/ASPIRE Native] Stage 1: Recorded promoted=True but frozen skills.py missing; invalidating checkpoint.", flush=True)
            _prev_dev = None
        if _prev_dev is not None:
            promoted = bool(_prev_dev.get("promoted", False))
            print(f"[NVlabs/ASPIRE Native] Stage 1: Reusing completed Dev summary (promoted={promoted}).", flush=True)
        else:
            dev_summary_f.unlink(missing_ok=True)
            shutil.rmtree(frozen_dir, ignore_errors=True)
            results_jsonl.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            shutil.rmtree(proposed_dir, ignore_errors=True)
            print(f"[NVlabs/ASPIRE Native] Stage 1A: up to {eff_prop} Dev Worker episode(s) (max {eff_total} total incl. Verifier, reasoning=medium) on {args.task}...", flush=True)
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            dev_rollouts = 0
            for i in range(eff_prop):
                sc = dev_scenes[i % len(dev_scenes)]
                sd = 101 + i
                ep_dir = out_dir / f"dev_proposer_{i:02d}"
                for _ri in range(4):
                    try:
                        rec, log_txt = _run_native_aspire_episode(
                            sim=sim, model=args.model, task=args.task, subset="Dev_Proposer",
                            variant="dev", scene=sc, seed=sd, layout_id=i, instruction=None,
                            ep_dir=ep_dir, skill_dir=proposed_dir if proposed_dir.is_dir() else None,
                            robot_override=args.robot, role_banner="Stage 1A Worker (Proposer)",
                            step_budget=args.step_budget,
                        )
                        break
                    except RuntimeError as _rerr:
                        if "RENDER_INCOMPLETE" in str(_rerr) and _ri < 3:
                            sd += 100
                            print(f"  [ASPIRE Proposer ep{i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                            continue
                        raise
                dev_rollouts += 1
                if rec.success:
                    passed_scenes.add(sc)
                    passed_seeds.add(sd)
                print(f"  [ASPIRE Native Proposer ep{i+1} ({sc})] ok={rec.success} score={rec.score} steps={rec.steps}", flush=True)
                _propose_aspire_skills(
                    ep_dir=ep_dir, proposed_dir=proposed_dir, instruction=f"{args.task} (Dev Episode {i+1})",
                    success=rec.success, steps=rec.steps, agent_log=log_txt,
                    port=sim.port, sam3_port=sim.sam3_port, task=args.task, seed=0, canonical_docs=docs,
                    model=args.model,
                )
                if len(passed_seeds) >= 2 and (proposed_dir / "skills.py").is_file():
                    print(f"  [ASPIRE Native] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; advancing early to Verifier Gate.", flush=True)
                    break

            verifier_passed = False
            if (proposed_dir / "skills.py").is_file() and dev_rollouts < eff_total:
                print(f"[NVlabs/ASPIRE Native] Stage 1B: Independent Verifier Gate on unseen Dev seed...", flush=True)
                v_dir = out_dir / "dev_verifier_gate"
                v_seed = 205
                for _ri in range(4):
                    try:
                        v_rec, v_log = _run_native_aspire_episode(
                            sim=sim, model=args.model, task=args.task, subset="Dev_Verifier",
                            variant="dev", scene="dev_wood", seed=v_seed, layout_id=0, instruction=None,
                            ep_dir=v_dir, skill_dir=proposed_dir, robot_override=args.robot,
                            role_banner="Stage 1B Independent Verifier (NO proposer logs)",
                            step_budget=args.step_budget,
                        )
                        break
                    except RuntimeError as _rerr:
                        if "RENDER_INCOMPLETE" in str(_rerr) and _ri < 3:
                            v_seed += 100
                            print(f"  [ASPIRE Verifier] Dev seed hit RENDER_INCOMPLETE; retrying with seed={v_seed}...", flush=True)
                            continue
                        raise
                dev_rollouts += 1
                import ast as _ast

                def _py_imports_skill_library(py_path: Path) -> bool:
                    try:
                        tree = _ast.parse(py_path.read_text(encoding="utf-8", errors="ignore"))
                    except SyntaxError:
                        return False
                    bound_names = set()
                    for node in _ast.walk(tree):
                        if isinstance(node, _ast.Import):
                            for a in node.names:
                                if a.name == "skill_library" or a.name.startswith("skill_library."):
                                    bound_names.add(a.asname or a.name.split(".")[0])
                        elif isinstance(node, _ast.ImportFrom):
                            mod = node.module or ""
                            if mod == "skill_library" or mod.startswith("skill_library."):
                                for a in node.names:
                                    bound_names.add(a.asname or a.name)
                    if not bound_names:
                        return False
                    # Require actual reference/call to an imported skill_library symbol (reject dead imports!)
                    for node in _ast.walk(tree):
                        if isinstance(node, _ast.Call):
                            fn = node.func
                            if isinstance(fn, _ast.Name) and fn.id in bound_names:
                                return True
                            base_v = fn
                            while isinstance(base_v, _ast.Attribute):
                                base_v = base_v.value
                            if isinstance(base_v, _ast.Name) and base_v.id in bound_names:
                                return True
                    return False

                _exec_progs = [
                    p for p in (v_dir / "cap_runs").rglob("source/program.py")
                    if not p.is_symlink() and p.is_file()
                ] if (v_dir / "cap_runs").is_dir() else []
                _cand_py = _exec_progs if _exec_progs else [
                    p for p in v_dir.rglob("*.py")
                    if not p.is_symlink()
                    and p.name not in ("rg_cli.py", "cap_exec.py")
                    and "skill_library" not in p.relative_to(v_dir).parts
                ]
                used_skill = any(_py_imports_skill_library(p) for p in _cand_py)
                import hashlib as _hl_asp
                _skill_intact = True
                for _sp in proposed_dir.rglob("*.py"):
                    if _sp.is_symlink():
                        continue
                    _rel = _sp.relative_to(proposed_dir)
                    _vp = v_dir / "skill_library" / _rel
                    if not _vp.is_file() or _vp.is_symlink() or _hl_asp.sha256(_vp.read_bytes()).hexdigest() != _hl_asp.sha256(_sp.read_bytes()).hexdigest():
                        _skill_intact = False
                        break
                if not _skill_intact or (v_dir / ".skill_library_tampered").is_file():
                    print("  [ASPIRE Native Verifier Gate] REJECTED: skill_library modified or replaced during verification.", flush=True)
                    used_skill = False
                verifier_passed = bool(v_rec.success and used_skill)
                print(f"  [ASPIRE Native Verifier Gate] ok={v_rec.success} used_skill={used_skill} score={v_rec.score} steps={v_rec.steps}", flush=True)
                if verifier_passed:
                    passed_seeds.add(205)
                    if frozen_dir.exists():
                        shutil.rmtree(frozen_dir)
                    shutil.copytree(proposed_dir, frozen_dir)
                    promoted = True
                    print(f"  [ASPIRE Native] PROMOTED verified skills (strict success=True & used_skill=True) -> {frozen_dir}", flush=True)
                else:
                    print(f"  [ASPIRE Native] Verifier gate REJECTED proposed skills (ok={v_rec.success}, used_skill={used_skill}).", flush=True)

            _asp_atomic(dev_summary_f, json.dumps({
                "framework": "aspire_official_native",
                "model": args.model,
                "reasoning_effort": "medium",
                "max_dev_rollouts": eff_total,
                "dev_rollouts_used": dev_rollouts,
                "passed_dev_scenes": sorted(passed_scenes),
                "passed_dev_seeds": sorted(passed_seeds),
                "verifier_passed": verifier_passed,
                "dev_mastery": bool(verifier_passed and len(passed_seeds) >= 2),
                "promoted": promoted,
            }, indent=2))

        eval_skill_dir = frozen_dir if promoted else None

        for subset in wanted_subsets:
            items = [x for x in suite["layouts"] if x["task"] == args.task and x["subset"] == subset][: args.max_per_subset]
            if subset == "Dev" and not items:
                items = [
                    {"scene": "dev_wood", "variant": "dev", "seed": 10000 + k, "instruction": None, "robot": args.robot}
                    for k in range(args.max_per_subset)
                ]

            for k, item in enumerate(items):
                if (subset, k) in existing_keys:
                    print(f"  [Skip existing {subset} {k}]", flush=True)
                    continue
                ep_dir = out_dir / f"eval_{subset}_{k:02d}"
                ep_robot = item.get("robot") or args.robot
                rec, _ = _run_native_aspire_episode(
                    sim=sim, model=args.model, task=args.task, subset=subset,
                    variant=item["variant"], scene=item["scene"], seed=int(item["seed"]),
                    layout_id=k, instruction=item.get("instruction"), ep_dir=ep_dir,
                    skill_dir=eval_skill_dir, robot_override=ep_robot,
                    role_banner="Stage 2 Frozen Evaluation",
                    step_budget=args.step_budget,
                    layout_hash=item.get("layout_hash"),
                )
                append_jsonl(results_jsonl, rec)
                print(f"  [ASPIRE Native Eval {subset} {k} ({item['scene']}/{item['variant']}/{ep_robot})] ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s)", flush=True)

        recs = load_jsonl(results_jsonl)
        summ = summarize_records(recs)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("\n" + format_markdown_table({"NVlabs/ASPIRE (Native cap_harness + SAM3.1)": summ}), flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
