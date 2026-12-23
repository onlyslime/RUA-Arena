"""Official RLinf/RPent (arXiv:2607.08448) Campaign Runner for RoboRSI-Gen.

Executes the 100% NATIVE upstream `rpent` CLI (`external_harnesses/RPent`) via our
native `robots/roborsigen/` RobotSpec & Toolkit extension:
  - Stage 1 (Dev RSI): `rpent --robot roborsigen --planner codex --explore --auto-merge-memory`
    on Dev rooms (`dev_wood`, `dev_living`) -> distills and merges `MEMORY.md` + task-family notes.
  - Stage 2 (Freeze & Zero-Shot OOD Transfer): freezes the merged RPent memory directory and
    runs native `rpent --robot roborsigen --planner codex --memory-profile local` across
    Dev, G-Scene, G-Obj, G-Task, G-Instr, G-Emb, and G-All.
  - Strictly fixed base model (`gpt-6.2-sol`, fast OFF) and strictly NO DEPTH / NO GT.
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
RPENT_ROOT = EXT_DIR / "RPent"
RPENT_BIN = Path(os.environ.get("RUA_RPENT_BIN", shutil.which("rpent") or str(Path(sys.executable).parent / "rpent")))
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]
PROVIDER_HOME = Path(os.environ.get("RUA_PROVIDER_HOME", str(Path.home() / ".codex")))

if str(RSI_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_HARNESS_DIR))

from metrics import EpisodeRecord, append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import RemoteSimServer  # noqa: E402
from v31_budget import effective_dev_rollouts
from agy_seal import is_antigravity_model  # noqa: E402  # noqa: E402


def _build_rpent_env() -> dict[str, str]:
    from codex_seal import NODE_DIR
    env = dict(os.environ)
    extra_path = NODE_DIR
    if extra_path not in env.get("PATH", ""):
        env["PATH"] = f"{extra_path}:{env.get('PATH', '')}"
    env["CODEX_HOME"] = str(PROVIDER_HOME)
    env.pop("CODEX_SERVICE_TIER", None)
    return env


def _run_native_rpent(
    *,
    env_endpoint: str,
    perception_url: str = "http://127.0.0.1:18114",
    task: str,
    variant: str,
    scene: str,
    seed: int,
    subset: str,
    robot: str,
    model: str,
    step_budget: int,
    memory_dir: Path,
    output_dir: Path,
    explore: bool,
    instruction: str | None = None,
    timeout_s: int = 720,
    host_secret: str | None = None,
    episode_tag: str = "",
    explore_attempts: int = 2,
    layout_hash: str | None = None,
) -> dict[str, Any]:
    if not explore and output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale result file from a previous failed attempt so a crashed run can never read stale verdicts
    (output_dir / "roborsigen_result.json").unlink(missing_ok=True)
    import tempfile
    from codex_seal import create_sandboxed_codex_shim, create_sealed_codex_home, safe_copy_back, sanitize_env

    iso_cwd = Path(tempfile.mkdtemp(prefix="rg_rpent_iso_", dir="/tmp")).resolve()
    mem_iso = Path(tempfile.mkdtemp(prefix="rg_rpent_mem_", dir="/tmp")).resolve()
    out_iso = Path(tempfile.mkdtemp(prefix="rg_rpent_out_", dir="/tmp")).resolve()
    # Host-owned private result directory strictly OUTSIDE the agent Seatbelt allowed_rw_dirs!
    host_res_dir = Path(tempfile.mkdtemp(prefix="rg_rpent_hostres_", dir="/tmp")).resolve()
    host_res_file = host_res_dir / "roborsigen_result.json"
    if memory_dir.is_dir():
        for item in memory_dir.iterdir():
            if item.is_symlink():
                continue
            dst = mem_iso / item.name
            if item.is_dir():
                shutil.copytree(item, dst, symlinks=False)
            else:
                shutil.copy2(item, dst)
    if not explore:
        for p in mem_iso.rglob("*"):
            if not p.is_symlink() and p.is_file():
                try:
                    p.chmod(p.stat().st_mode & ~0o222)
                except OSError:
                    pass

    from agy_seal import is_antigravity_model
    use_agy = is_antigravity_model(model)
    agy_bridge = None
    sealed_home: Path | None = None
    shim: Path | None = None
    if use_agy:
        from agy_responses_bridge import AgyResponsesBridge
        agy_bridge = AgyResponsesBridge(model=model, effort="medium")
        cmd = [
            str(RPENT_BIN),
            "--robot", "roborsigen",
            "--planner", "api",
            "--model", f"openai-responses:{agy_bridge.cli_slug}",
            "--base-url", agy_bridge.base_url,
            "--reasoning-effort", "medium",
            "--planner-timeout-s", str(timeout_s),
            "--max-turns", "40",
            "--env-endpoint", env_endpoint,
            "--task", task,
            "--subset", "DevExplore" if explore else "Eval",
            "--episode-tag", episode_tag or ("dev_ep" if explore else "eval_ep"),
            "--robot-embodiment", robot,
            "--step-budget", str(step_budget),
            "--memory-dir", str(mem_iso),
            "--output-dir", str(out_iso),
        ]
    else:
        sealed_home = create_sealed_codex_home(prefix="rg_rpent_codex_")
        shim = create_sandboxed_codex_shim(
            sealed_home=sealed_home,
            allowed_rw_dirs=[iso_cwd, out_iso, mem_iso] if explore else [iso_cwd, out_iso],
            allowed_ro_dirs=() if explore else [mem_iso],
        )
        cmd = [
            str(RPENT_BIN),
            "--robot", "roborsigen",
            "--planner", "codex",
            "--model", model,
            "--reasoning-effort", "medium",
            # Outer macOS Seatbelt shim strictly enforces read/write isolation (no nested sandbox_apply).
            "--codex-sandbox", "full-access",
            "--planner-timeout-s", str(timeout_s),
            "--max-turns", "40",
            "--env-endpoint", env_endpoint,
            "--task", task,
            "--subset", "DevExplore" if explore else "Eval",
            "--episode-tag", episode_tag or ("dev_ep" if explore else "eval_ep"),
            "--robot-embodiment", robot,
            "--step-budget", str(step_budget),
            "--memory-dir", str(mem_iso),
            "--output-dir", str(out_iso),
        ]
    if explore:
        cmd += ["--explore", "--auto-merge-memory", "--explore-attempts-per-session", str(int(explore_attempts))]
    else:
        cmd += ["--memory-profile", "local"]
    if instruction:
        cmd += ["--instruction", instruction]

    if use_agy:
        assert agy_bridge is not None
        rpent_env = sanitize_env(_build_rpent_env(), iso_cwd, workdir=iso_cwd)
        rpent_env.pop("CODEX_BIN", None)
        rpent_env.pop("CODEX_HOME", None)
        rpent_env["OPENAI_API_KEY"] = agy_bridge.token
        rpent_env["NO_PROXY"] = "127.0.0.1,localhost"
        rpent_env["no_proxy"] = "127.0.0.1,localhost"
    else:
        assert sealed_home is not None and shim is not None
        rpent_env = sanitize_env(_build_rpent_env(), sealed_home, workdir=iso_cwd)
        rpent_env["CODEX_BIN"] = str(shim)
    rpent_env["RPENT_ISOLATED_CWD"] = str(iso_cwd)
    rpent_env["RG_HOST_RESULT_PATH"] = str(host_res_file)
    rpent_env["RG_RPENT_VARIANT"] = str(variant)
    rpent_env["RG_RPENT_SCENE"] = str(scene)
    rpent_env["RG_RPENT_SEED"] = str(int(seed))
    if layout_hash:
        rpent_env["RG_LAYOUT_HASH"] = str(layout_hash)
    if host_secret:
        rpent_env["RG_HOST_SECRET"] = str(host_secret)
    rpent_env["RG_ALLOW_EVALUATE"] = "1" if explore else "0"
    rpent_env["RPENT_PERCEPTION_URL"] = str(perception_url or "http://127.0.0.1:18114")
    t0 = time.time()
    host_data: dict[str, Any] | None = None
    proc_rc = -1
    proc_stdout = ""
    proc_stderr = ""
    timeout_err = ""
    try:
        from codex_seal import run_subprocess_pgrp as _rp_run_pgrp
        proc_rc, proc_stdout, proc_stderr, _rp_to = _rp_run_pgrp(
            cmd,
            cwd=str(RPENT_ROOT),
            env=rpent_env,
            timeout=timeout_s + 120,
        )
        if _rp_to:
            proc_rc = 124
            timeout_err = f"rpent_timeout after {timeout_s + 120}s"
        if host_res_file.is_file() and not host_res_file.is_symlink():
            host_data = json.loads(host_res_file.read_text(encoding="utf-8"))
    finally:
        try:
            # Never let an agent-writable out_iso/roborsigen_result.json override the host verdict!
            safe_copy_back(out_iso, output_dir, skip_names=("roborsigen_result.json",))
            if explore and host_data is not None and bool(host_data.get("verdict_ok", False)) and proc_rc in (0, 1):
                safe_copy_back(mem_iso, memory_dir)
        finally:
            for p in mem_iso.rglob("*"):
                if p.is_symlink():
                    continue
                try:
                    p.chmod(p.stat().st_mode | 0o700)
                except OSError:
                    pass
            shutil.rmtree(host_res_dir, ignore_errors=True)
            shutil.rmtree(out_iso, ignore_errors=True)
            shutil.rmtree(mem_iso, ignore_errors=True)
            shutil.rmtree(iso_cwd, ignore_errors=True)
            if agy_bridge is not None:
                agy_bridge.close()
            if sealed_home is not None:
                shutil.rmtree(sealed_home, ignore_errors=True)
            if shim is not None:
                shutil.rmtree(shim.parent, ignore_errors=True)
    wall_s = round(time.time() - t0, 1)
    (output_dir / "rpent_stdout.log").write_text(proc_stdout[-20000:])
    (output_dir / "rpent_stderr.log").write_text(proc_stderr[-20000:])
    if host_data is not None and (proc_rc == 0 or (bool(host_data.get("verdict_ok", False)) and (proc_rc == 1 or (proc_rc == 124 and int(host_data.get("steps") or 0) > 0)))):
        host_data["wall_seconds"] = wall_s
        host_data["returncode"] = proc_rc
        if timeout_err and not host_data.get("error"):
            host_data["error"] = timeout_err
        (output_dir / "roborsigen_result.json").write_text(json.dumps(host_data, indent=2), encoding="utf-8")
        return host_data
    return {
        "success": False,
        "score": 0.0,
        "steps": int((host_data or {}).get("steps", 0)),
        "wall_seconds": wall_s,
        "returncode": proc_rc,
        "error": timeout_err or f"rpent failed (rc={proc_rc}, host_result={'present' if host_data else 'missing'}): {(proc_stderr or proc_stdout)[-300:]}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 100% native official RLinf/RPent on RoboRSI-Gen")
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
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--frozen-memory-dir", default="", help="Optional pre-frozen RPent memory dir (skip Dev explore)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text())
    from metrics import atomic_write_text as _rp_atomic, build_manifest_map as _rp_mmap, valid_completed_keys as _rp_valid_keys
    _rp_manifest = _rp_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _rp_valid_keys(results_jsonl, task=args.task, harness="rpent_official", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_rp_manifest)
        if args.skip_existing else set()
    )
    layouts = [x for x in suite["layouts"] if x["task"] == args.task]
    want_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_jsonl.is_file():
        _want_keys = {(s, k) for s in want_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[RLinf/RPent] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return

    sim = RemoteSimServer(ssh_host=args.ssh_host, gpu=args.gpu, robot=args.robot, log_path=out_dir / "sim_server.log")
    sim.start()

    def _run_rpent_with_recovery(**kw: Any) -> dict[str, Any]:
        for attempt in range(2):
            sim.ensure_healthy()
            kw["env_endpoint"] = f"http://127.0.0.1:{sim.port}"
            kw["perception_url"] = f"http://127.0.0.1:{sim.sam3_port}"
            kw["host_secret"] = sim.host_secret
            res = _run_native_rpent(**kw)
            err_l = str(res.get("error") or "").lower()
            steps_now = int(res.get("steps") or 0)
            sim_alive = sim.is_alive()
            verdict_ok = bool(res.get("verdict_ok", False))
            is_sim_err = (not sim_alive) or (not verdict_ok) or any(t in err_l for t in ("connection refused", "connection reset", "remotedisconnected", "host_check_failed"))
            is_api_zero = (("in=0 out=0" in err_l and ("tool_calls=0" in err_l or "tool_calls=" not in err_l)) or "space routing discovery failed" in err_l or "reconnecting... 5/5" in err_l or "agy_bridge_timeout" in err_l or "agy_bridge_error" in err_l)
            if attempt == 0 and ((not verdict_ok) or (steps_now == 0 and (is_sim_err or is_api_zero))):
                if is_sim_err:
                    print(f"  [RPent] Sim/verdict failure (sim_alive={sim_alive}, verdict_ok={verdict_ok}, steps={steps_now}); restarting GPU {sim.gpu} sim and retrying once...", flush=True)
                    sim.restart()
                else:
                    print(f"  [RPent] Transient API outage at steps=0 (in=0); retrying in 30s...", flush=True)
                    time.sleep(30)
                continue
            if not verdict_ok or (steps_now == 0 and (not sim_alive or is_api_zero or __import__("metrics").is_infra_error_row(res.get("error"), steps_now))):
                raise RuntimeError(f"RPent infra/auth outage on GPU {sim.gpu} (sim_alive={sim_alive}, verdict_ok={verdict_ok}, steps={steps_now}, err={res.get('error')})")
            return res
        return res

    try:
        if args.frozen_memory_dir:
            frozen_mem = Path(args.frozen_memory_dir).resolve()
        elif args.skip_existing and (out_dir / "rpent_memory_frozen").is_dir() and __import__("metrics").dev_summary_matches_model(out_dir / "dev_rsi_summary.json", args.model, required_framework="rpent_official") is not None:
            frozen_mem = out_dir / "rpent_memory_frozen"
            print(f"[RLinf/RPent] Stage 1: Reusing existing frozen memory -> {frozen_mem}", flush=True)
        else:
            (out_dir / "dev_rsi_summary.json").unlink(missing_ok=True)
            _old_fmem = out_dir / "rpent_memory_frozen"
            if _old_fmem.is_symlink():
                _old_fmem.unlink()
            elif _old_fmem.exists():
                for _op in _old_fmem.rglob("*"):
                    if not _op.is_symlink():
                        try:
                            _op.chmod(_op.stat().st_mode | 0o700)
                        except OSError:
                            pass
                shutil.rmtree(_old_fmem, ignore_errors=True)
            results_jsonl.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            live_mem = out_dir / "rpent_memory_live"
            shutil.rmtree(live_mem, ignore_errors=True)
            live_mem.mkdir(parents=True, exist_ok=True)
            eff_rollouts = effective_dev_rollouts(args.task, args.dev_episodes * 2)
            print(f"[RLinf/RPent] Stage 1: dynamic native --explore sessions (up to 2 attempts/session, max {eff_rollouts} real rollouts, reasoning=medium) on {args.task}...", flush=True)
            dev_scenes = ["dev_wood"]
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            sessions_used = 0
            dev_rollouts_used = 0
            for i in range(eff_rollouts):
                rem_rollouts = eff_rollouts - dev_rollouts_used
                if rem_rollouts <= 0:
                    break
                sc = dev_scenes[dev_rollouts_used % len(dev_scenes)]
                sd = 101 + dev_rollouts_used
                for _ri in range(4):
                    try:
                        res = _run_rpent_with_recovery(
                            task=args.task,
                            variant="dev",
                            scene=sc,
                            seed=sd,
                            subset="DevExplore",
                            robot=args.robot,
                            model=args.model,
                            step_budget=args.step_budget,
                            memory_dir=live_mem,
                            output_dir=out_dir / f"dev_explore_{i:02d}",
                            explore=True,
                            timeout_s=1080,
                            episode_tag=f"dev_ep{i:02d}",
                            explore_attempts=min(2, rem_rollouts),
                        )
                        if "RENDER_INCOMPLETE" in str(res.get("error") or "") and int(res.get("steps") or 0) == 0 and _ri < 3:
                            sd += 100
                            print(f"  [RPent Dev sess={i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                            continue
                        break
                    except RuntimeError as _rerr:
                        if "RENDER_INCOMPLETE" in str(_rerr) and _ri < 3:
                            sd += 100
                            print(f"  [RPent Dev sess={i+1}] Dev seed hit RENDER_INCOMPLETE; retrying with seed={sd}...", flush=True)
                            continue
                        raise
                sessions_used += 1
                att_used = int(res.get("attempts_used") or max(1, int(res.get("final_seed") or sd) - sd + 1))
                att_used = max(1, min(att_used, min(2, rem_rollouts)))
                dev_rollouts_used += att_used
                if res.get("success"):
                    passed_scenes.add(str(res.get("final_scene") or sc))
                    passed_seeds.add(int(res.get("final_seed") or sd))
                print(
                    f"  [RPent Dev-Explore sess={i+1} ({sc})] ok={res.get('success')} score={res.get('score')} "
                    f"steps={res.get('steps')} attempts={att_used} (cum={dev_rollouts_used}/{eff_rollouts}) ({res.get('wall_seconds')}s) err={str(res.get('error', ''))[:80]}",
                    flush=True,
                )
                if len(passed_seeds) >= 2:
                    print(f"  [RLinf/RPent] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; freezing early.", flush=True)
                    break
            frozen_mem = out_dir / "rpent_memory_frozen"
            if frozen_mem.is_symlink():
                frozen_mem.unlink()
            elif frozen_mem.exists():
                for p in frozen_mem.rglob("*"):
                    if p.is_symlink():
                        continue
                    try:
                        p.chmod(p.stat().st_mode | 0o700)
                    except OSError:
                        pass
                shutil.rmtree(frozen_mem)
            shutil.copytree(live_mem, frozen_mem, symlinks=False)
            for p in frozen_mem.rglob("*"):
                if not p.is_symlink() and p.is_file():
                    try:
                        p.chmod(p.stat().st_mode & ~0o222)
                    except OSError:
                        pass
            _rp_atomic(out_dir / "dev_rsi_summary.json", json.dumps({
                "framework": "rpent_official",
                "model": args.model,
                "reasoning_effort": "medium",
                "max_dev_rollouts": eff_rollouts,
                "dev_rollouts_used": dev_rollouts_used,
                "sessions_used": sessions_used,
                "passed_dev_scenes": sorted(passed_scenes),
                "passed_dev_seeds": sorted(passed_seeds),
                "dev_mastery": bool(len(passed_seeds) >= 2),
            }, indent=2))
            print(f"[RLinf/RPent] Frozen read-only RPent memory snapshot -> {frozen_mem}", flush=True)

        print(f"[RLinf/RPent] Stage 2: Frozen zero-shot OOD evaluation on {want_subsets}...", flush=True)
        for subset in want_subsets:
            eval_items = [x for x in layouts if x["subset"] == subset][: args.max_per_subset]
            if len(eval_items) < args.max_per_subset:
                raise RuntimeError(f"Suite missing required {subset} layouts for {args.task}: found {len(eval_items)} < {args.max_per_subset}")

            for k, item in enumerate(eval_items):
                if (subset, k) in existing_keys:
                    print(f"  [Skip existing {subset} {k}]", flush=True)
                    continue
                ep_robot = item.get("robot") or args.robot
                res = _run_rpent_with_recovery(
                    task=args.task,
                    variant=item["variant"],
                    scene=item["scene"],
                    seed=int(item["seed"]),
                    subset=subset,
                    robot=ep_robot,
                    model=args.model,
                    step_budget=args.step_budget,
                    memory_dir=frozen_mem,
                    output_dir=out_dir / f"eval_{subset}_{k:02d}",
                    explore=False,
                    instruction=item.get("instruction"),
                    timeout_s=960 if is_antigravity_model(args.model) else 720,
                    episode_tag=f"eval_ep{k:02d}",
                    layout_hash=item.get("layout_hash"),
                )
                rec = EpisodeRecord(
                    harness="rpent_official",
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
                    f"  [RPent Eval {subset} {k} ({item['scene']}/{item['variant']})] "
                    f"ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s) {rec.error[:80]}",
                    flush=True,
                )

        all_recs = load_jsonl(results_jsonl)
        summ = summarize_records(all_recs)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("\n" + format_markdown_table({"rpent_official": summ}), flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
