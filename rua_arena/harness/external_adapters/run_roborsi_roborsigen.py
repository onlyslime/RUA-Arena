"""Official nssmd/RoboRSI (arXiv:2610.12424) Campaign Runner for RoboRSI-Gen.

Executes the 100% NATIVE upstream `nssmd/RoboRSI` multi-agent harness
(Planner -> Engineer -> Reviewer + Manager TSR skill/wiki evolution) via our
native `roborsigen` Backend (`roborsi/embodied/sim/roborsigen/adapter.py`):
  - Stage 1 (Dev RSI): `run_atomic_attempt(..., mode='evolve')` across Dev scenes
    (`dev_wood`, `dev_living`) in an isolated `ROBORSI_HOME` -> builds task wiki,
    archives successful plans, and generates Reviewer/Manager evolution updates.
  - Stage 2 (Freeze & Zero-Shot OOD Transfer): snapshots `ROBORSI_HOME` into a
    frozen copy and runs `run_atomic_attempt(..., mode='eval')` (self-evolution
    and persistent write-back strictly disabled) across Dev, G-Scene, G-Obj,
    G-Task, G-Instr, G-Emb, and G-All.
  - Fixed base model (`openai/gpt-6.2-sol`, Codex OAuth, fast OFF), strictly NO DEPTH / NO GT.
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
ROBORSI_PY = Path(os.environ.get("RUA_ROBORSI_PYTHON", os.environ.get("RUA_HARNESS_PYTHON", sys.executable)))
ROBORSI_ROOT = EXT_DIR / "RoboRSI"
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]

if str(RSI_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_HARNESS_DIR))

from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import RemoteSimServer  # noqa: E402


_WORKER_CODE = r"""
import json, os, sys
from pathlib import Path
from roborsi.evaluation.atomic import run_atomic_attempt

cfg = json.loads(sys.stdin.read()) if len(sys.argv) < 2 else json.loads(sys.argv[1])
res = run_atomic_attempt(
    task=cfg["atomic_name"],
    seed=int(cfg["seed"]),
    mode=cfg["mode"],
    tool_budget=int(cfg["tool_budget"]),
    backend="roborsigen",
    sim_task=cfg["sim_task"],
    planner_model=cfg["model"],
    engineer_model=cfg["model"],
    reviewer_model=cfg["model"],
    reasoning_effort="medium",
    agent_mode="roborsi",
)
Path(cfg["out_json"]).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
"""


def _ensure_task_atomic(task: str, *, reset_wiki: bool = True, run_tag: str = "") -> tuple[str, Path]:
    """Ensure an isolated per-task per-run atomic skill + zeroshot subskill exists under RoboRSI."""
    _sfx = f"_{run_tag}" if run_tag else ""
    atomic_name = f"roborsigen_{task.lower()}{_sfx}"
    atomic_dir = ROBORSI_ROOT / "roborsi" / "embodied" / "skills" / "atomic" / atomic_name
    zs_dir = atomic_dir / "zeroshot"
    zs_dir.mkdir(parents=True, exist_ok=True)
    (atomic_dir / "SKILL.md").write_text(
        f"""---
name: {atomic_name}
kind: atomic
domain: manipulation
version: 0.1.0
description: Pure-RGB no-depth Isaac Sim manipulation for RoboRSI-Gen task {task}.
metadata:
  tags: [pure-rgb, no-depth, roborsigen, isaac-sim]
  embodiments: [franka, ur5e, x5, yam]
  backends: [roborsigen]
  roborsigen_task: {task}
  vlm_prompts:
    instruction: |
      Solve the live RoboRSI-Gen tabletop manipulation task using ONLY RGB cameras
      (front + wrist camera(s), plus goal_photo if present), live pinhole
      camera_intrinsics & camera_poses, and robot proprioception.
      Strictly NO depth maps and NO simulator ground truth are available.
      1. Call look(camera='front') first to inspect the scene, then use segment(query=..., camera='front'), unproject_pixel(u=..., v=..., camera='front'), and plan_grasp(query=..., camera='front') (powered by real SAM 3.1 + multi-view DA3-GIANT pure-RGB depth + GraspGenX) for accurate 3D world coordinates and 6-DoF grasp poses.
      2. Use look(camera='right_wrist') / look(camera='left_wrist') for close-up alignment
         before closing the gripper or releasing.
      3. Adapt to the live scene, object categories, task variant, and robot embodiment:
         never reuse hardcoded coordinates from Dev scenes.
      4. Call done(success=True) only after visually verifying the goal is achieved.
    expected_on_success: |
      All physical goal conditions described in the live task instruction are visibly
      satisfied and the robot arms are safely clear without disturbing placed objects.
  active_executor:
    default: zeroshot
    threshold: 0.70
---

# {atomic_name}

Pure-RGB no-depth Isaac Sim manipulation atomic for {task}.
""",
        encoding="utf-8",
    )
    (zs_dir / "SKILL.md").write_text(
        f"""---
name: {atomic_name}.zeroshot
kind: atomic_subskill
parent: {atomic_name}
phase: zeroshot
version: 0.1.0
description: VLM uses pure-RGB base/roborsigen tools to attempt {task}; harness adjudicates final simulator verdict.
metadata:
  tags: [zeroshot, vlm, sim, roborsigen]
  base_tools: [look, segment, unproject_pixel, plan_grasp, move, gripper, set_compliance, park]
params:
  episodes:    {{ type: int, default: 1 }}
  seed_start:  {{ type: int, default: 101 }}
  tool_budget: {{ type: int, default: 35 }}
  backend:     {{ type: string, default: "roborsigen" }}
  task:        {{ type: string, default: "{task}" }}
---

# {atomic_name}.zeroshot

Pure-RGB no-depth rollout for {task} on RoboRSI-Gen.
""",
        encoding="utf-8",
    )
    for _wf in (zs_dir / "wiki.md", zs_dir / "wiki_archive.md", zs_dir / "plan.md"):
        if _wf.exists():
            try:
                _wf.chmod(_wf.stat().st_mode | 0o200)
            except OSError:
                pass
    if reset_wiki:
        (zs_dir / "wiki.md").write_text(f"# {atomic_name} Wiki\n\n(No prior Dev runs yet.)\n", encoding="utf-8")
        (zs_dir / "wiki_archive.md").write_text("", encoding="utf-8")
        (zs_dir / "plan.md").write_text("", encoding="utf-8")
    return atomic_name, atomic_dir


def _run_native_roborsi_episode(
    *,
    endpoint: str,
    atomic_name: str,
    task: str,
    variant: str,
    scene: str,
    seed: int,
    mode: str,
    model: str,
    step_budget: int,
    tool_budget: int,
    roborsi_home: Path,
    ep_dir: Path,
    instruction: str | None = None,
    timeout_s: int = 1200,
    robot: str | None = None,
    host_secret: str | None = None,
    layout_hash: str | None = None,
) -> dict[str, Any]:
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "final_front.png").unlink(missing_ok=True)
    out_json = ep_dir / "roborsi_attempt.json"
    check_json = ep_dir / "sim_check.json"
    reset_ok_json = ep_dir / "sim_reset_ok.json"
    out_json.unlink(missing_ok=True)
    check_json.unlink(missing_ok=True)
    reset_ok_json.unlink(missing_ok=True)
    # Strict anti-leak: NEVER embed variant|scene|seed into sim_task / episode_identity.json!
    sim_task = task

    import tempfile
    eval_home_iso: Path | None = None
    dev_home_iso: Path | None = None
    effective_home = roborsi_home
    if mode == "evolve":
        # Stage Dev-Evolve ROBORSI_HOME in /tmp so setpriv codex can read -i observation images outside 0700 runs/!
        dev_home_iso = Path(tempfile.mkdtemp(prefix="rg_roborsi_dev_", dir="/tmp")).resolve()
        if roborsi_home.is_dir():
            for item in roborsi_home.iterdir():
                if item.is_symlink():
                    continue
                dst = dev_home_iso / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, symlinks=False, ignore_dangling_symlinks=True)
                else:
                    shutil.copy2(item, dst)
        effective_home = dev_home_iso
    elif mode == "eval":
        # Strict Stage-2 isolation: copy frozen ROBORSI_HOME per eval episode so eval episodes
        # can NEVER contaminate each other's workspaces/, trace.db, or agent_sessions.json!
        eval_home_iso = Path(tempfile.mkdtemp(prefix="rg_roborsi_eval_", dir="/tmp")).resolve()
        if roborsi_home.is_dir():
            for item in roborsi_home.iterdir():
                if item.is_symlink():
                    continue
                dst = eval_home_iso / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, symlinks=False, ignore_dangling_symlinks=True)
                else:
                    shutil.copy2(item, dst)
        effective_home = eval_home_iso

    from agy_seal import (
        create_sealed_agy_codex_shim,
        create_sealed_agy_home,
        is_antigravity_model,
    )
    from codex_seal import create_sandboxed_codex_shim, create_sealed_codex_home, LINUX_PROXY_URL
    # Clear stale Codex thread IDs in effective_home because every episode uses a fresh ephemeral CODEX_HOME
    if effective_home.is_dir():
        for _sf in effective_home.rglob("agent_session*.json"):
            if _sf.is_file() and not _sf.is_symlink():
                try:
                    _sf.unlink()
                except OSError:
                    pass
    use_agy = is_antigravity_model(model)
    agy_bridge = None
    fake_codex_home: Path | None = None
    shim_bin_dir = Path(tempfile.mkdtemp(prefix="rg_roborsi_bin_", dir="/tmp")).resolve()
    os.chmod(shim_bin_dir, 0o755)
    if use_agy:
        from agy_responses_bridge import AgyResponsesBridge
        agy_bridge = AgyResponsesBridge(model=model, effort="medium")
        sealed_home, agy_settings_path, agy_agent_name = create_sealed_agy_home(prefix="rg_roborsi_agy_", mode="cli")
        shim_path = create_sealed_agy_codex_shim(
            sealed_home=sealed_home,
            settings_path=agy_settings_path,
            agent_name=agy_agent_name,
            model=agy_bridge.cli_slug,
            effort="medium",
            allowed_rw_dirs=[effective_home],
            allowed_ro_dirs=(),
        )
        fake_codex_home = Path(tempfile.mkdtemp(prefix="rg_rr_fauth_", dir="/tmp")).resolve()
        os.chmod(fake_codex_home, 0o700)
        fauth = fake_codex_home / "auth.json"
        fauth.write_text(
            json.dumps({"tokens": {"access_token": agy_bridge.token, "account_id": "agy_local_bridge"}}),
            encoding="utf-8",
        )
        os.chmod(fauth, 0o600)
    else:
        sealed_home = create_sealed_codex_home(prefix="rg_roborsi_codex_")
        shim_path = create_sandboxed_codex_shim(
            sealed_home=sealed_home,
            allowed_rw_dirs=[effective_home],
            allowed_ro_dirs=(),
        )
    (shim_bin_dir / "codex").symlink_to(shim_path)

    env = dict(os.environ)
    env["PATH"] = f"{shim_bin_dir}:{env.get('PATH', '')}"
    env["ROBORSI_HOME"] = str(effective_home)
    if robot:
        env["ROBORSI_ROBORSIGEN_ROBOT"] = robot
    else:
        env.pop("ROBORSI_ROBORSIGEN_ROBOT", None)
    env["ROBORSI_ROBORSIGEN_ALLOW_EVALUATE"] = "1" if mode == "evolve" else "0"
    if host_secret:
        env["ROBORSI_ROBORSIGEN_HOST_SECRET"] = str(host_secret)
    else:
        env.pop("ROBORSI_ROBORSIGEN_HOST_SECRET", None)
    env["ROBORSI_OPENAI_TRANSPORT"] = "codex_oauth"
    for _k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE",
               "ROBORSI_OPENAI_BASE_URL", "ROBORSI_OPENAI_API_KEY", "ROBORSI_CODEX_URL"):
        env.pop(_k, None)
    if use_agy:
        assert agy_bridge is not None and fake_codex_home is not None
        vlm_model = f"openai/{agy_bridge.cli_slug}"
        env["CODEX_HOME"] = str(fake_codex_home)
        env["ROBORSI_CODEX_URL"] = agy_bridge.responses_url
        env["ROBORSI_OPENAI_BASE_URL"] = agy_bridge.base_url
        env["ROBORSI_OPENAI_API_KEY"] = agy_bridge.token
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        env["ROBORSI_REASONING_EFFORT"] = "medium"
        env["ROBORSI_VLM_MODEL"] = vlm_model
        env["ROBORSI_PERCEPTION_MODEL"] = vlm_model
        env["ROBORSI_ENGINEER_MODEL"] = agy_bridge.cli_slug
        env["ROBORSI_PLANNER_MODEL"] = vlm_model
        env["ROBORSI_REVIEWER_MODEL"] = vlm_model
        env["ROBORSI_MANAGER_MODEL"] = vlm_model
        model = vlm_model
    else:
        env["CODEX_HOME"] = str(sealed_home)
        if LINUX_PROXY_URL and not env.get("HTTPS_PROXY"):
            env["HTTP_PROXY"] = LINUX_PROXY_URL
            env["HTTPS_PROXY"] = LINUX_PROXY_URL
            env["NO_PROXY"] = "127.0.0.1,localhost"
        env["ROBORSI_REASONING_EFFORT"] = "medium"
        env["ROBORSI_VLM_MODEL"] = model
        env["ROBORSI_ENGINEER_MODEL"] = model
        env["ROBORSI_PLANNER_MODEL"] = model
        env["ROBORSI_REVIEWER_MODEL"] = model
        env["ROBORSI_MANAGER_MODEL"] = model
    env["ROBORSI_ROBORSIGEN_ENDPOINT"] = endpoint
    env["ROBORSI_ROBORSIGEN_TASK"] = sim_task
    env["ROBORSI_ROBORSIGEN_TASK_ID"] = task
    env["ROBORSI_ROBORSIGEN_VARIANT"] = variant
    env["ROBORSI_ROBORSIGEN_SCENE"] = scene
    env["ROBORSI_ROBORSIGEN_SEED"] = str(int(seed))
    env["ROBORSI_ROBORSIGEN_STEP_BUDGET"] = str(step_budget)
    env["ROBORSI_ROBORSIGEN_CHECK_OUT"] = str(check_json)
    env["ROBORSI_ROBORSIGEN_RESET_OUT"] = str(reset_ok_json)
    if layout_hash:
        env["ROBORSI_ROBORSIGEN_LAYOUT_HASH"] = str(layout_hash)
    else:
        env.pop("ROBORSI_ROBORSIGEN_LAYOUT_HASH", None)
    if instruction:
        env["ROBORSI_ROBORSIGEN_INSTRUCTION"] = instruction
    else:
        env.pop("ROBORSI_ROBORSIGEN_INSTRUCTION", None)

    cfg = {
        "atomic_name": atomic_name,
        "seed": int(seed) if mode == "evolve" else 0,
        "mode": mode,
        "tool_budget": int(tool_budget),
        "sim_task": sim_task,
        "model": model,
        "out_json": str(out_json),
    }
    t0 = time.time()
    rc = -1
    stdout_s = ""
    stderr_s = ""
    timeout_err = ""
    _rr_wf_fd, _rr_wf_path = tempfile.mkstemp(prefix="rg_rr_worker_", suffix=".py", dir="/tmp")
    os.fchmod(_rr_wf_fd, 0o700)
    with os.fdopen(_rr_wf_fd, "w", encoding="utf-8") as _rr_wfh:
        _rr_wfh.write(_WORKER_CODE)
    _rr_proc = subprocess.Popen(
        [str(ROBORSI_PY), _rr_wf_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(ROBORSI_ROOT),
        env=env,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_s, stderr_s = _rr_proc.communicate(input=json.dumps(cfg), timeout=timeout_s)
        rc = _rr_proc.returncode
    except subprocess.TimeoutExpired as exc:
        import signal as _sig_rr
        try:
            os.killpg(_rr_proc.pid, _sig_rr.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            _rr_proc.kill()
        try:
            _out_k, _err_k = _rr_proc.communicate(timeout=15)
        except Exception:
            _out_k, _err_k = "", ""
        rc = 124
        _e_out = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        _e_err = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace")
        stdout_s = _e_out + (_out_k or "")
        stderr_s = _e_err + (_err_k or "")
        timeout_err = f"roborsi_timeout after {timeout_s}s"
    except BaseException:
        import signal as _sig_rr_c
        try:
            os.killpg(_rr_proc.pid, _sig_rr_c.SIGKILL)
        except OSError:
            try:
                _rr_proc.kill()
            except OSError:
                pass
        try:
            _rr_proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        if dev_home_iso is not None and dev_home_iso.is_dir():
            from codex_seal import safe_copy_back as _rr_copy_back
            try:
                _rr_copy_back(dev_home_iso, roborsi_home)
            except Exception as _cbe:
                print(f"  [RoboRSI] dev_home_iso copy_back warning: {_cbe}", flush=True)
            shutil.rmtree(dev_home_iso, ignore_errors=True)
        if agy_bridge is not None:
            agy_bridge.close()
        if fake_codex_home is not None:
            shutil.rmtree(fake_codex_home, ignore_errors=True)
        shutil.rmtree(shim_bin_dir, ignore_errors=True)
        shutil.rmtree(shim_path.parent, ignore_errors=True)
        shutil.rmtree(sealed_home, ignore_errors=True)
        if eval_home_iso is not None:
            shutil.rmtree(eval_home_iso, ignore_errors=True)
        try:
            os.unlink(_rr_wf_path)
        except OSError:
            pass
    wall_s = round(time.time() - t0, 1)
    (ep_dir / "stdout.log").write_text(stdout_s[-30000:], encoding="utf-8")
    (ep_dir / "stderr.log").write_text(stderr_s[-30000:], encoding="utf-8")

    attempt = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    chk = json.loads(check_json.read_text(encoding="utf-8")) if check_json.is_file() else {}
    reset_confirmed = reset_ok_json.is_file()
    # Only query host /check as fallback if /reset was explicitly confirmed for THIS episode
    # (NEVER score stale prior simulator state when /reset failed or crashed before reset!)
    if not chk and reset_confirmed:
        try:
            import urllib.request
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/check",
                data=json.dumps({"host_secret": host_secret} if host_secret else {}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                chk = json.loads(resp.read().decode("utf-8"))
            check_json.write_text(json.dumps(chk, indent=2), encoding="utf-8")
        except Exception:
            chk = {}

    if reset_confirmed and mode == "eval":
        try:
            import base64 as _b64_rr, urllib.request as _ur_rr
            _lreq = _ur_rr.Request(
                endpoint.rstrip("/") + "/look",
                data=json.dumps({"include_depth": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with _ur_rr.urlopen(_lreq, timeout=30.0) as _lresp:
                _lres = json.loads(_lresp.read().decode("utf-8"))
            _fimg = (_lres.get("images") or {}).get("front")
            if _fimg:
                (ep_dir / "final_front.png").write_bytes(_b64_rr.b64decode(_fimg))
        except Exception as _le:
            print(f"  [RoboRSI warn] failed to capture final_front.png: {_le}", flush=True)
    verdict_ok = bool(reset_confirmed and isinstance(chk, dict) and not chk.get("error") and isinstance(chk.get("final"), dict))
    final = chk.get("final") if isinstance(chk.get("final"), dict) else {}
    if not verdict_ok:
        success = False
        score = 0.0
    else:
        success = bool(final.get("success", False))
        score = float(final.get("score", 100.0 if success else 0.0))
    steps = int(chk.get("steps", chk.get("steps_used", attempt.get("tool_calls", 0) or 0)))
    err = str(attempt.get("error") or timeout_err or "")
    if not verdict_ok and not err:
        err = "reset_not_confirmed" if not reset_confirmed else f"host_check_failed: {chk.get('error') if isinstance(chk, dict) else chk}"
    if rc != 0 and not err:
        err = f"rc={rc}: {(stderr_s or stdout_s)[-250:]}"
    return {
        "success": success,
        "score": score,
        "steps": steps,
        "verdict_ok": verdict_ok,
        "wall_seconds": wall_s,
        "error": err,
        "reviewer_verdict": attempt.get("reviewer_verdict"),
        "proposal_decision": attempt.get("proposal_decision"),
        "verdict": attempt.get("verdict"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 100% native official nssmd/RoboRSI on RoboRSI-Gen")
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--subsets", default="Dev,G-Scene,G-Obj,G-Task,G-All")
    ap.add_argument("--dev-episodes", type=int, default=2)
    ap.add_argument("--max-per-subset", type=int, default=1)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--ssh-host", default="robodojo-pro5k-8gpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/gpt-6.2-sol")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--tool-budget", type=int, default=50, help="Outer VLM tool-turn cap (includes look(); robot actions strictly capped by server step-budget)")
    ap.add_argument("--frozen-home", default="", help="Optional pre-frozen ROBORSI_HOME (skip Dev evolve)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    from metrics import atomic_write_text as _rr_atomic, build_manifest_map as _rr_mmap, valid_completed_keys as _rr_valid_keys
    _rr_manifest = _rr_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _rr_valid_keys(results_jsonl, task=args.task, harness="roborsi_official", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_rr_manifest)
        if args.skip_existing else set()
    )
    layouts = [x for x in suite["layouts"] if x["task"] == args.task]
    want_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_jsonl.is_file():
        _want_keys = {(s, k) for s in want_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[nssmd/RoboRSI] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    reuse_frozen = bool(
        args.skip_existing
        and (out_dir / "roborsi_home_frozen").is_dir()
        and (out_dir / "evolved_atomic_frozen").is_dir()
        and __import__("metrics").dev_summary_matches_model(out_dir / "dev_rsi_summary.json", args.model, required_framework="roborsi_official") is not None
    )
    import hashlib as _hl
    _run_tag = _hl.sha1(str(out_dir.resolve()).encode()).hexdigest()[:6]
    atomic_name, atomic_dir = _ensure_task_atomic(args.task, reset_wiki=not (bool(args.frozen_home) or reuse_frozen), run_tag=_run_tag)
    if reuse_frozen:
        for fn in ("wiki.md", "wiki_archive.md", "plan.md"):
            src_f = out_dir / "evolved_atomic_frozen" / "zeroshot" / fn
            dst_f = atomic_dir / "zeroshot" / fn
            if src_f.is_file():
                if dst_f.is_file():
                    try:
                        dst_f.chmod(dst_f.stat().st_mode | 0o200)
                    except OSError:
                        pass
                shutil.copy2(src_f, dst_f)
    sim = RemoteSimServer(ssh_host=args.ssh_host, gpu=args.gpu, robot=args.robot, log_path=out_dir / "sim_server.log")
    sim.start()
    os.environ["ROBORSI_PERCEPTION_URL"] = f"http://127.0.0.1:{getattr(sim, 'sam3_port', 18114)}"

    def _run_with_sim_recovery(**kw: Any) -> dict[str, Any]:
        _epd = kw.get("ep_dir")
        if _epd is not None and Path(_epd).exists():
            shutil.rmtree(Path(_epd), ignore_errors=True)
        sim.ensure_healthy()
        kw["endpoint"] = f"http://127.0.0.1:{sim.port}"
        kw["host_secret"] = sim.host_secret
        res = _run_native_roborsi_episode(**kw)
        err_l = str(res.get("error") or "").lower()
        is_sim_crash = any(
            tok in err_l
            for tok in ("connection refused", "connection reset", "remotedisconnected", "reset_not_confirmed")
        )
        if is_sim_crash and int(res.get("steps") or 0) == 0:
            print(f"  [RoboRSI] Sim transport crash ({res.get('error', '')[:80]}); restarting GPU {sim.gpu} sim and retrying once...", flush=True)
            if _epd is not None and Path(_epd).exists():
                shutil.rmtree(Path(_epd), ignore_errors=True)
            sim.restart()
            os.environ["ROBORSI_PERCEPTION_URL"] = f"http://127.0.0.1:{getattr(sim, 'sam3_port', 18114)}"
            kw["endpoint"] = f"http://127.0.0.1:{sim.port}"
            kw["host_secret"] = sim.host_secret
            res = _run_native_roborsi_episode(**kw)
        return res

    try:
        if args.frozen_home:
            frozen_home = Path(args.frozen_home).resolve()
        elif reuse_frozen:
            frozen_home = out_dir / "roborsi_home_frozen"
            print(f"[nssmd/RoboRSI] Stage 1: Reusing existing frozen home + evolved atomic -> {frozen_home}", flush=True)
        else:
            (out_dir / "dev_rsi_summary.json").unlink(missing_ok=True)
            shutil.rmtree(out_dir / "roborsi_home_frozen", ignore_errors=True)
            shutil.rmtree(out_dir / "evolved_atomic_frozen", ignore_errors=True)
            results_jsonl.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            live_home = out_dir / "roborsi_home_live"
            if live_home.exists():
                shutil.rmtree(live_home, ignore_errors=True)
            live_home.mkdir(parents=True, exist_ok=True)
            from v31_budget import effective_dev_rollouts
            eff_dev = effective_dev_rollouts(args.task, args.dev_episodes)
            print(f"[nssmd/RoboRSI] Stage 1: up to {eff_dev} native mode='evolve' Dev episodes (reasoning=medium) on {args.task} ({atomic_name})...", flush=True)
            dev_scenes = ["dev_wood"]
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            dev_used = 0
            for i in range(eff_dev):
                sc = dev_scenes[i % len(dev_scenes)]
                sd = 101 + i
                for _ri in range(4):
                    try:
                        res = _run_with_sim_recovery(
                            atomic_name=atomic_name,
                            task=args.task,
                            variant="dev",
                            scene=sc,
                            seed=sd,
                            mode="evolve",
                            model=args.model,
                            step_budget=args.step_budget,
                            tool_budget=args.tool_budget,
                            roborsi_home=live_home,
                            ep_dir=out_dir / f"dev_evolve_{i:02d}",
                            robot=args.robot,
                        )
                        if "RENDER_INCOMPLETE" in str(res.get("error") or "") and int(res.get("steps") or 0) == 0 and _ri < 3:
                            sd += 100
                            print(f"  [RoboRSI Dev ep{i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                            continue
                        break
                    except RuntimeError as _rerr:
                        if "RENDER_INCOMPLETE" in str(_rerr) and _ri < 3:
                            sd += 100
                            print(f"  [RoboRSI Dev ep{i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                            continue
                        raise
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"RoboRSI Dev provider/auth outage (steps=0, err={res.get('error')})")
                dev_used += 1
                if res["success"]:
                    passed_scenes.add(sc)
                    passed_seeds.add(sd)
                print(
                    f"  [RoboRSI Dev-Evolve ep{i+1} ({sc})] ok={res['success']} score={res['score']} "
                    f"steps={res['steps']} ({res['wall_seconds']}s) rev={res.get('reviewer_verdict')} "
                    f"prop={res.get('proposal_decision')} err={res['error'][:80]}",
                    flush=True,
                )
                if len(passed_seeds) >= 2:
                    print(f"  [nssmd/RoboRSI] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; freezing early.", flush=True)
                    break
            frozen_home = out_dir / "roborsi_home_frozen"
            if frozen_home.exists():
                shutil.rmtree(frozen_home)
            shutil.copytree(live_home, frozen_home)
            snap_atomic = out_dir / "evolved_atomic_frozen"
            if snap_atomic.exists():
                shutil.rmtree(snap_atomic)
            shutil.copytree(atomic_dir, snap_atomic)
            _rr_atomic(out_dir / "dev_rsi_summary.json", json.dumps({
                "framework": "roborsi_official",
                "model": args.model,
                "reasoning_effort": "medium",
                "max_dev_rollouts": eff_dev,
                "dev_rollouts_used": dev_used,
                "passed_dev_scenes": sorted(passed_scenes),
                "dev_mastery": bool(len(passed_seeds) >= 2),
            }, indent=2))
            print(f"[nssmd/RoboRSI] Frozen ROBORSI_HOME + evolved wiki/plan snapshot -> {frozen_home}", flush=True)

        # Hard read-only lock on atomic wiki/plan files during Stage 2 eval
        zs_files = [atomic_dir / "zeroshot" / fn for fn in ("wiki.md", "wiki_archive.md", "plan.md")]
        for f in zs_files:
            if f.is_file():
                try:
                    f.chmod(f.stat().st_mode & ~0o222)
                except OSError:
                    pass

        print(f"[nssmd/RoboRSI] Stage 2: Frozen mode='eval' zero-shot OOD evaluation on {want_subsets}...", flush=True)
        for subset in want_subsets:
            eval_items = [x for x in layouts if x["subset"] == subset][: args.max_per_subset]
            if subset == "Dev" and not eval_items:
                eval_items = [
                    {"id": f"{args.task}__Dev__{k}", "subset": "Dev", "variant": "dev",
                     "scene": "dev_wood", "seed": 10000 + k, "instruction": None}
                    for k in range(args.max_per_subset)
                ]

            for k, item in enumerate(eval_items):
                if (subset, k) in existing_keys:
                    print(f"  [Skip existing {subset} {k}]", flush=True)
                    continue
                ep_robot = item.get("robot") or args.robot
                _eval_ep_dir = out_dir / f"eval_{subset}_{k:02d}"
                if _eval_ep_dir.exists():
                    shutil.rmtree(_eval_ep_dir, ignore_errors=True)
                res = _run_with_sim_recovery(
                    atomic_name=atomic_name,
                    task=args.task,
                    variant=item["variant"],
                    scene=item["scene"],
                    seed=int(item["seed"]),
                    mode="eval",
                    model=args.model,
                    step_budget=args.step_budget,
                    tool_budget=args.tool_budget,
                    roborsi_home=frozen_home,
                    ep_dir=out_dir / f"eval_{subset}_{k:02d}",
                    instruction=item.get("instruction"),
                    robot=ep_robot,
                    layout_hash=item.get("layout_hash"),
                )
                if not bool(res.get("verdict_ok", False)):
                    raise RuntimeError(f"RoboRSI missing valid host verdict on GPU {sim.gpu}: {res.get('error')}")
                if int(res.get("steps") or 0) == 0 and __import__("metrics").is_infra_error_row(res.get("error"), 0):
                    raise RuntimeError(f"RoboRSI Eval provider/auth outage (steps=0, err={res.get('error')})")
                rec = EpisodeRecord(
                    harness="roborsi_official",
                    model=args.model.replace("openai/", ""),
                    task=args.task,
                    subset=subset,
                    robot=ep_robot,
                    scene=item["scene"],
                    variant=item["variant"],
                    layout_id=k,
                    success=bool(res["success"]),
                    score=float(res["score"]),
                    steps=int(res["steps"]),
                    wall_seconds=float(res["wall_seconds"]),
                    error=str(res["error"]),
                )
                append_jsonl(results_jsonl, rec)
                print(
                    f"  [RoboRSI Eval {subset} {k} ({item['scene']}/{item['variant']})] "
                    f"ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s) {rec.error[:80]}",
                    flush=True,
                )

        all_recs = load_jsonl(results_jsonl)
        summ = summarize_records(all_recs)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("\n" + format_markdown_table({"roborsi_official": summ}), flush=True)
    finally:
        for fn in ("wiki.md", "wiki_archive.md", "plan.md"):
            f = atomic_dir / "zeroshot" / fn
            if f.is_file():
                try:
                    f.chmod(f.stat().st_mode | 0o200)
                except OSError:
                    pass
        sim.stop()


if __name__ == "__main__":
    main()
