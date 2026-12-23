"""End-to-end Official NVlabs/ENPIRE (arXiv:2606.19980) Auto-Research Runner on RoboRSI-Gen.

Executes ENPIRE's official Dev-station Auto-Research loop (verbatim contract from
`NVlabs_ENPIRE/enpire/policy/autoresearch_instruction.md`):
  1. Stage 1 (Dev Auto-Research): For each Dev iteration on `dev_wood`/`dev_living`,
     record a falsifiable hypothesis, apply the minimal policy-side change (strategy +
     Python helper), run a live Dev rollout, log `result.json` + `events.jsonl` in
     ENPIRE's `ArtifactStore` schema, and apply a strict regression gate (keep only if
     score >= best_score, else revert to best).
  2. Freeze at budget boundary: lock `frozen_enpire_policy/` (hypothesis log + gated
     winning policy).
  3. Stage 2 (Zero-Shot OOD Transfer): evaluate frozen policy across Dev, G-Scene,
     G-Obj, G-Task, G-Instr, G-Emb, and G-All under strict NO-DEPTH, NO-GT contract.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVOBENCH = HERE.parents[2]
RSI_HARNESS_DIR = Path(__file__).resolve().parents[1]
for p in (HERE, RSI_HARNESS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import enpire_roborsigen as E  # noqa: E402
from metrics import append_jsonl, format_markdown_table, load_jsonl, summarize_records  # noqa: E402
from run_harness import RemoteSimServer, _run_codex, run_episode  # noqa: E402


def _enpire_propose_next_hypothesis(
    *,
    ep_dir: Path,
    contract_text: str,
    best_policy_md: str,
    best_helper_py: str,
    history: list[dict[str, Any]],
    last_log: str,
    port: int,
    model: str = "gpt-6.2-sol",
) -> tuple[str, str, str]:
    """Generate one falsifiable hypothesis + smallest policy diff under ENPIRE's official contract."""
    # Strict anti-leak: expose ONLY binary task_complete & steps (NEVER privileged subgoal partial score or scene name!)
    hist_txt = "\n".join(
        f"  iter {h['iter']}: task_complete={h['success']} steps={h['steps']} kept={h['kept']} | H: {h['hypothesis']}"
        for h in history
    )
    prompt = f"""You are running the official NVlabs/ENPIRE Auto-Research loop on a RoboRSI-Gen Dev station (NO depth, NO GT).
=== OFFICIAL ENPIRE AUTO-RESEARCH CONTRACT ===
{contract_text[:2200]}
=== END CONTRACT ===

Previous Dev iterations & regression gate decisions:
{hist_txt or '(none yet)'}

Current best kept policy (`policy.md`):
{best_policy_md or '(seed policy)'}

Current best kept helper (`./enpire_helper.py`, excerpt):
{best_helper_py[:2500] or '(none yet)'}

Latest rollout log excerpt:
{last_log[-3800:]}

Task (ENPIRE Required Loop):
1. Write ONE concise falsifiable hypothesis to `./hypothesis.txt`.
2. Make the SMALLEST generalizable policy-side improvement in `./next_policy.md` (<400 words) and optional `./next_helper.py` (which will be mounted as `./enpire_helper.py`; use official CAP perception tools (`./rg_cli.py detect`, `./rg_cli.py unproject`, `./rg_cli.py grasp` powered by SAM 3.1 + DA3-GIANT + GraspGenX) and scene-agnostic visual servoing; NEVER hardcode Dev table height, pixels, or colors; NEVER touch environment/verifier).
3. Verify `python3 -m py_compile ./next_helper.py` if you write `./next_helper.py`."""
    # Offline hypothesis proposal: strictly ZERO live simulator port access (port=0)
    _run_codex(prompt, ep_dir, port=0, timeout=360.0, log_file=ep_dir / "enpire_evolve.log", model=model)
    hyp = (ep_dir / "hypothesis.txt").read_text().strip() if (ep_dir / "hypothesis.txt").is_file() else "refine visual servoing"
    pol = (ep_dir / "next_policy.md").read_text().strip() if (ep_dir / "next_policy.md").is_file() else best_policy_md
    hlp = best_helper_py
    hf = ep_dir / "next_helper.py"
    if hf.is_file() and hf.read_text().strip():
        chk = subprocess.run([sys.executable, "-m", "py_compile", str(hf)], capture_output=True)
        if chk.returncode == 0:
            hlp = hf.read_text().strip()
    return hyp, pol or best_policy_md, hlp


def main() -> None:
    ap = argparse.ArgumentParser(description="Run official NVlabs/ENPIRE Auto-Research + Regression Gate on RoboRSI-Gen")
    ap.add_argument("--task", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--subsets", default="Dev,G-Scene,G-Obj,G-Task,G-All")
    ap.add_argument("--dev-episodes", type=int, default=6)
    ap.add_argument("--max-per-subset", type=int, default=1)
    ap.add_argument("--robot", default="franka")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ssh-host", default="robodojo-pro5k-8gpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--step-budget", type=int, default=35)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    suite = json.loads(Path(args.suite).read_text())
    from metrics import atomic_write_text as _enp_atomic, build_manifest_map as _enp_mmap, valid_completed_keys as _enp_valid_keys
    _enp_manifest = _enp_mmap(suite, args.task, args.max_per_subset)
    existing_keys = (
        _enp_valid_keys(results_file, task=args.task, harness="enpire_official", model=args.model, max_per_subset=args.max_per_subset, manifest_map=_enp_manifest)
        if args.skip_existing else set()
    )
    wanted_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.skip_existing and (out_dir / "summary.json").is_file() and results_file.is_file():
        _want_keys = {(s, k) for s in wanted_subsets for k in range(args.max_per_subset)}
        if _want_keys.issubset(existing_keys):
            print(f"[NVlabs/ENPIRE] Skip already-complete task {args.task} in {out_dir}", flush=True)
            return
    contract_text = E.load_enpire_contract_text()
    assert contract_text, "Upstream NVlabs/ENPIRE autoresearch_instruction.md not found"

    (out_dir / "enpire_provenance.json").write_text(json.dumps({
        "upstream_repo": "https://github.com/NVlabs/ENPIRE",
        "paper": "arXiv:2606.19980",
        "contract_chars": len(contract_text),
        "observation_contract": "rgb_calibrated_no_depth_no_gt",
    }, indent=2))

    sim = RemoteSimServer(args.ssh_host, args.gpu, args.robot, out_dir / "sim_server.log")
    sim.start()
    try:
        fdir = out_dir / "frozen_enpire_policy"
        from metrics import dev_summary_matches_model as _enp_dev_ok
        if args.skip_existing and (fdir / "policy.md").is_file() and _enp_dev_ok(out_dir / "dev_rsi_summary.json", args.model, required_framework="enpire_official") is not None:
            frozen_policy = (fdir / "policy.md").read_text(encoding="utf-8")
            frozen_helper = (fdir / "helper.py").read_text(encoding="utf-8") if (fdir / "helper.py").is_file() else ""
            print(f"[NVlabs/ENPIRE] Stage 1: Reusing frozen policy ({len(frozen_policy)}c, helper={len(frozen_helper)}c).", flush=True)
        else:
            (out_dir / "dev_rsi_summary.json").unlink(missing_ok=True)
            shutil.rmtree(fdir, ignore_errors=True)
            results_file.unlink(missing_ok=True)
            (out_dir / "summary.json").unlink(missing_ok=True)
            existing_keys.clear()
            dev_scenes = ["dev_wood"]
            best_policy = ""
            best_helper = ""
            # Strictly binary task_complete gate (ZERO privileged partial score!):
            # Tuple = (task_complete, has_evolved_artifact, -steps_if_pass_else_healthy, iter_tiebreak_when_failing)
            # Ensures: (1) a passing evolved policy ALWAYS beats an empty baseline across different seeds;
            # (2) among passing evolved policies, fewer steps wins; (3) if 0 passes, latest healthy non-empty
            # evolved policy is retained rather than freezing a 0-byte empty baseline forever.
            best_key = (-1, -1, -999, -1)
            cur_policy = ""
            cur_helper = ""
            cur_hyp = "Baseline calibrated RGB + wrist servoing policy"
            history: list[dict[str, Any]] = []

            from v31_budget import effective_dev_rollouts
            eff_iters = effective_dev_rollouts(args.task, args.dev_episodes)
            print(f"[NVlabs/ENPIRE] Stage 1: up to {eff_iters} Dev Auto-Research iterations (reasoning=medium) on {args.task}...", flush=True)
            passed_scenes: set[str] = set()
            passed_seeds: set[int] = set()
            for k in range(eff_iters):
                sc = dev_scenes[k % len(dev_scenes)]
                ep_dir = out_dir / f"enpire_dev_iter{k:02d}"
                dev_seed = 101 + k
                for _ri_try in range(4):
                    try:
                        rec, alog = run_episode(
                            sim=sim, harness="enpire_official", model=args.model,
                            task=args.task, subset="Dev-ENPIRE", variant="dev", scene=sc,
                            seed=dev_seed, layout_id=k, instruction=None,
                            ep_dir=ep_dir, lessons_text=None, step_budget=args.step_budget,
                            gepa_strategy=cur_policy or None, gepa_helper=cur_helper or None,
                            robot_override=args.robot,
                        )
                        break
                    except RuntimeError as _rerr:
                        if "RENDER_INCOMPLETE" in str(_rerr) and _ri_try < 3:
                            dev_seed += 100
                            print(f"  [ENPIRE iter{k}] Dev seed hit RENDER_INCOMPLETE; retrying with Dev seed={dev_seed}...", flush=True)
                            continue
                        raise
                has_art = 1 if (cur_policy.strip() or cur_helper.strip()) else 0
                healthy = 1 if (not (rec.error or "").strip() and int(rec.steps) > 0) else 0
                key = (1, has_art, -int(rec.steps), 0) if rec.success else (0, healthy, has_art, k if (has_art and healthy) else -1)
                kept = bool((rec.success or healthy) and (key > best_key))
                if kept:
                    best_key = key
                    best_policy = cur_policy
                    best_helper = cur_helper
                if rec.success:
                    passed_scenes.add(sc)
                    passed_seeds.add(dev_seed)
                history.append({
                    "iter": k, "scene": sc, "hypothesis": cur_hyp,
                    "success": rec.success, "steps": rec.steps, "kept": kept,
                })
                (out_dir / "enpire_experiment_record.json").write_text(json.dumps(history, indent=2))
                print(f"  [ENPIRE iter{k} ({sc})] ok={rec.success} score={rec.score} steps={rec.steps} kept={kept}", flush=True)
                if len(passed_seeds) >= 2 and k >= 1 and (best_policy.strip() or best_helper.strip()):
                    print(f"  [ENPIRE] Dev Mastery reached across {sorted(passed_seeds)} on dev_wood; freezing early.", flush=True)
                    break
                if k + 1 < eff_iters:
                    cur_hyp, cur_policy, cur_helper = _enpire_propose_next_hypothesis(
                        ep_dir=ep_dir, contract_text=contract_text,
                        best_policy_md=best_policy, best_helper_py=best_helper,
                        history=history, last_log=alog, port=sim.port, model=args.model,
                    )

            # Freeze strictly regression-gated best policy (NEVER substitute a rejected cur_policy when best is empty!)
            frozen_policy = best_policy
            frozen_helper = best_helper
            fdir.mkdir(exist_ok=True)
            (fdir / "policy.md").write_text(frozen_policy)
            if frozen_helper:
                (fdir / "helper.py").write_text(frozen_helper)
            else:
                (fdir / "helper.py").unlink(missing_ok=True)
            _enp_atomic(out_dir / "dev_rsi_summary.json", json.dumps({
                "framework": "enpire_official",
                "model": args.model,
                "reasoning_effort": "medium",
                "max_dev_rollouts": eff_iters,
                "dev_rollouts_used": len(history),
                "passed_dev_scenes": sorted(passed_scenes),
                "dev_mastery": bool(len(passed_seeds) >= 2),
            }, indent=2))
            print(f"[NVlabs/ENPIRE] Frozen regression-gated policy ready (policy={len(frozen_policy)}c, helper={len(frozen_helper)}c).", flush=True)

        # Stage 2: Zero-Shot OOD Transfer
        layouts = [x for x in suite["layouts"] if x.get("task") == args.task]
        if "Dev" in wanted_subsets:
            dev_lays = [x for x in layouts if x.get("subset") == "Dev"][:args.max_per_subset]
            if not dev_lays:
                dev_lays = [
                    {"scene": "dev_wood", "variant": "dev", "seed": 10000 + k, "robot": args.robot, "instruction": None}
                    for k in range(args.max_per_subset)
                ]
            for k, lay in enumerate(dev_lays):
                if ("Dev", k) in existing_keys:
                    print(f"  [Skip existing Dev {k}]", flush=True)
                    continue
                rec, _ = run_episode(
                    sim=sim, harness="enpire_official", model=args.model,
                    task=args.task, subset="Dev", variant=lay.get("variant", "dev"), scene=lay["scene"],
                    seed=int(lay["seed"]), layout_id=k, instruction=lay.get("instruction"),
                    ep_dir=out_dir / f"eval_Dev_{k:02d}", lessons_text=None, step_budget=args.step_budget,
                    gepa_strategy=frozen_policy or None, gepa_helper=frozen_helper or None,
                    robot_override=lay.get("robot") or args.robot,
                    layout_hash=lay.get("layout_hash"),
                )
                append_jsonl(results_file, rec)
                print(f"  [ENPIRE Eval Dev {k}] ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s)", flush=True)

        for sub in wanted_subsets:
            if sub == "Dev":
                continue
            for idx, lay in enumerate([x for x in layouts if x.get("subset") == sub][:args.max_per_subset]):
                if (sub, idx) in existing_keys:
                    print(f"  [Skip existing {sub} {idx}]", flush=True)
                    continue
                rec, _ = run_episode(
                    sim=sim, harness="enpire_official", model=args.model,
                    task=args.task, subset=sub, variant=lay["variant"], scene=lay["scene"],
                    seed=int(lay["seed"]), layout_id=idx, instruction=lay.get("instruction"),
                    ep_dir=out_dir / f"eval_{sub}_{idx:02d}", lessons_text=None, step_budget=args.step_budget,
                    gepa_strategy=frozen_policy or None, gepa_helper=frozen_helper or None,
                    robot_override=lay.get("robot") or args.robot,
                    layout_hash=lay.get("layout_hash"),
                )
                append_jsonl(results_file, rec)
                print(f"  [ENPIRE Eval {sub} {idx} ({lay['scene']}/{lay['variant']})] ok={rec.success} score={rec.score} steps={rec.steps} ({rec.wall_seconds}s)", flush=True)

        recs = load_jsonl(results_file)
        summary = summarize_records(recs)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n" + format_markdown_table({"NVlabs/ENPIRE": summary}), flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    main()
