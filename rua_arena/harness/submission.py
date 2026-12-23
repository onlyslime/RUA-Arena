"""Offline pre-submission auditor and metrics packager for RUA-Arena leaderboard entries.

Validates that an evaluation output directory satisfies every official RUA-Arena
leaderboard invariant before a submitter opens a PR or GitHub submission issue:
  1. Complete 210-episode coverage (30 task families x 7 canonical splits).
  2. 100% ProcessMonitor coverage on passing episodes with zero violations.
  3. Stage 1 practice budget K <= 6 and valid SHA-256 freeze manifest per task.
  4. Positive end-to-end wall-clock accounting for every episode.
  5. Exact computation of official untimed and time-aware leaderboard metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rua_arena.config import get_config

CANONICAL_SPLITS = ("Dev", "G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All")
OOD_SPLITS = ("G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All")


def _is_bimanual(task: str) -> bool:
    return task.startswith("D")


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    dev_recs = [r for r in records if r.get("subset") == "Dev"]
    ood_recs = [r for r in records if r.get("subset") in OOD_SPLITS]

    def _sr(rows: list[dict[str, Any]]) -> float:
        return round(100.0 * sum(1 for r in rows if r.get("success")) / max(1, len(rows)), 2)

    dev_sr = _sr(dev_recs)
    ood_sr = _sr(ood_recs)
    ood_score = round(sum(float(r.get("score", 0.0)) for r in ood_recs) / max(1, len(ood_recs)), 2)
    at600 = round(
        sum(
            100.0 * (1.0 if r.get("success") else 0.0) * max(0.0, 1.0 - float(r.get("wall_seconds", 0.0)) / 600.0)
            for r in ood_recs
        )
        / max(1, len(ood_recs)),
        2,
    )
    spl_t = round(
        sum(
            100.0
            * (1.0 if r.get("success") else 0.0)
            * (180.0 if _is_bimanual(str(r.get("task", ""))) else 120.0)
            / max((180.0 if _is_bimanual(str(r.get("task", ""))) else 120.0), float(r.get("wall_seconds", 0.0)))
            for r in ood_recs
        )
        / max(1, len(ood_recs)),
        2,
    )
    sr300 = round(
        100.0 * sum(1 for r in ood_recs if r.get("success") and float(r.get("wall_seconds", 0.0)) <= 300.0) / max(1, len(ood_recs)),
        2,
    )
    mean_wall = round(sum(float(r.get("wall_seconds", 0.0)) for r in ood_recs) / max(1, len(ood_recs)), 1)
    gap = round(dev_sr - ood_sr, 2)
    dev_pass = sum(1 for r in dev_recs if r.get("success"))
    ood_pass = sum(1 for r in ood_recs if r.get("success"))
    retention = round((ood_pass / 6.0) / dev_pass * 100.0, 1) if dev_pass > 0 else 0.0

    by_split = {s: _sr([r for r in records if r.get("subset") == s]) for s in CANONICAL_SPLITS}
    return {
        "episodes": len(records),
        "dev_sr": dev_sr,
        "ood_macro_sr": ood_sr,
        "ood_score": ood_score,
        "gap_pp": gap,
        "retention_pct": retention,
        "at_sr_600": at600,
        "time_spl": spl_t,
        "sr_at_300s": sr300,
        "mean_wall_seconds": mean_wall,
        "by_split_sr": by_split,
    }


def validate_submission(
    run_dir: Path,
    *,
    manifest_path: Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Audit a run directory against official RUA-Arena leaderboard requirements."""
    cfg = get_config()
    mpath = manifest_path or cfg.manifest_path
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected_tasks = list(manifest["tasks"])
    expected_cells = {(t, s) for t in expected_tasks for s in CANONICAL_SPLITS}

    errors: list[str] = []
    warnings: list[str] = []
    records_by_cell: dict[tuple[str, str], dict[str, Any]] = {}
    record_dirs: dict[tuple[str, str], Path] = {}

    if not run_dir.is_dir():
        return {"valid": False, "errors": [f"Run directory does not exist: {run_dir}"], "warnings": [], "metrics": {}}

    # Discover all results.jsonl files (supports either flat or per-task subdirectories)
    jsonl_files = sorted(run_dir.rglob("results.jsonl"))
    if not jsonl_files:
        errors.append(f"No results.jsonl found under {run_dir}")

    for jf in jsonl_files:
        for lineno, raw in enumerate(jf.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{jf}:{lineno}: invalid JSON ({e})")
                continue
            task = str(rec.get("task", ""))
            sub = str(rec.get("subset", ""))
            lid = int(rec.get("layout_id", 0))
            if lid != 0 or sub not in CANONICAL_SPLITS:
                continue
            cell = (task, sub)
            records_by_cell[cell] = rec
            record_dirs[cell] = jf.parent

    # 1. Coverage check
    missing_cells = sorted(expected_cells - set(records_by_cell.keys()))
    if missing_cells and not allow_partial:
        errors.append(
            f"Incomplete canonical coverage: {len(records_by_cell)}/210 cells present "
            f"({len(missing_cells)} missing, e.g. {missing_cells[:5]})."
        )
    elif missing_cells:
        warnings.append(f"Partial mode: {len(records_by_cell)}/210 canonical cells present.")

    # 2. Per-episode wall-clock, ProcessMonitor, and freeze checks
    passing_checked = 0
    for cell, rec in sorted(records_by_cell.items()):
        task, sub = cell
        wall = rec.get("wall_seconds")
        if wall is None or float(wall) <= 0.0:
            errors.append(f"{task}/{sub}: missing or non-positive wall_seconds ({wall!r}).")
        if rec.get("freeze_verified") is False:
            errors.append(f"{task}/{sub}: Stage 2 freeze verification failed.")

        ep_result = record_dirs[cell] / f"eval_{sub}_00" / "result.json"
        if rec.get("success"):
            if not ep_result.is_file():
                errors.append(f"{task}/{sub}: passing episode missing audit file {ep_result.name}.")
                continue
            passing_checked += 1
            data = json.loads(ep_result.read_text(encoding="utf-8"))
            chk = data.get("check") or {}
            final = chk.get("final") or chk
            pdiag = final.get("process_diag") or chk.get("process_diag") or {}
            samples = int(pdiag.get("monitor_samples") or 0)
            viols = final.get("process_violations") or pdiag.get("violations") or []
            strict_failed = final.get("strict_failed") or []
            if samples <= 0:
                errors.append(f"{task}/{sub}: passing episode has zero ProcessMonitor samples.")
            if viols:
                errors.append(f"{task}/{sub}: passing episode has ProcessMonitor violations: {viols[:2]}")
            if strict_failed:
                errors.append(f"{task}/{sub}: passing episode has strict_failed flags: {strict_failed[:2]}")

    # 3. Stage 1 budget & freeze manifest check (for adaptive RSI harnesses)
    harnesses_seen = sorted({str(r.get("harness", "")) for r in records_by_cell.values() if r.get("harness")})
    models_seen = sorted({str(r.get("model", "")) for r in records_by_cell.values() if r.get("model")})
    if len(models_seen) > 1:
        warnings.append(f"Multiple model strings recorded in one submission: {models_seen}")

    is_zero_shot = harnesses_seen == ["zero_shot"]
    checked_task_dirs = sorted(set(record_dirs.values()))
    if not is_zero_shot:
        for tdir in checked_task_dirs:
            sfile = tdir / "dev_rsi_summary.json"
            if not sfile.is_file():
                warnings.append(f"{tdir.name}: missing dev_rsi_summary.json (required for adaptive RSI submissions).")
                continue
            sdata = json.loads(sfile.read_text(encoding="utf-8"))
            used = int(sdata.get("stage1_rollouts_used", sdata.get("rollouts_used", 0)))
            if used > 6:
                errors.append(f"{tdir.name}: Stage 1 budget exceeded ({used} > 6 rollouts).")
            if "freeze_sha256" not in sdata and "frozen_sha256" not in sdata:
                warnings.append(f"{tdir.name}: dev_rsi_summary.json missing SHA-256 freeze manifest.")

    metrics = _compute_metrics(list(records_by_cell.values())) if records_by_cell else {}
    return {
        "valid": len(errors) == 0,
        "harnesses": harnesses_seen,
        "models": models_seen,
        "canonical_cells": len(records_by_cell),
        "passing_audited": passing_checked,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a RUA-Arena evaluation run prior to leaderboard submission.")
    ap.add_argument("run_dir", help="Root directory containing evaluation results (results.jsonl + eval_*/result.json)")
    ap.add_argument("--manifest", default="", help="Optional path to public_v5.json")
    ap.add_argument("--allow-partial", action="store_true", help="Allow <210 episodes (for smoke-test validation)")
    ap.add_argument("--json-out", default="", help="Optional path to write submission_report.json")
    args = ap.parse_args(argv)

    report = validate_submission(
        Path(args.run_dir).resolve(),
        manifest_path=Path(args.manifest).resolve() if args.manifest else None,
        allow_partial=args.allow_partial,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["valid"] else "FAIL"
    print(f"RUA-Arena Submission Audit: [{status}]")
    print(f"  Harnesses        : {report.get('harnesses')}")
    print(f"  Models           : {report.get('models')}")
    print(f"  Canonical cells  : {report.get('canonical_cells')} / 210")
    print(f"  Passing audited  : {report.get('passing_audited')}")
    m = report.get("metrics") or {}
    if m:
        print(
            f"  Metrics          : Dev SR={m['dev_sr']}% | OOD Macro SR={m['ood_macro_sr']}% | "
            f"AT-SR(600)={m['at_sr_600']} | Time-SPL={m['time_spl']} | Wall={m['mean_wall_seconds']}s"
        )
    if report["warnings"]:
        print("  Warnings:")
        for w in report["warnings"]:
            print(f"    - {w}")
    if report["errors"]:
        print("  Errors:")
        for e in report["errors"]:
            print(f"    - {e}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
