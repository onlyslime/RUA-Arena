"""Aggregate and compare Embodied RSI harnesses (Zero-Shot, Embodied-Reflexion, RAX) into one leaderboard."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from metrics import EpisodeRecord, format_markdown_table, load_jsonl, summarize_records


def load_rax_session(session_dir: Path, suite_path: Path, harness_name: str = "RAX (Agent Formal)", model: str = "gpt-6.2-sol") -> list[EpisodeRecord]:
    """Read a completed RAX Agent Formal session directory into unified EpisodeRecord rows."""
    suite = json.loads(suite_path.read_text())
    cfg = json.loads((session_dir / "operator-input.json").read_text()) if (session_dir / "operator-input.json").exists() else {}
    task = cfg.get("task", "H01_lamp_on_book")
    task_layouts = [x for x in suite.get("layouts", []) if x.get("task") == task]

    records: list[EpisodeRecord] = []
    state_file = session_dir / "state.json"
    if not state_file.is_file():
        return records
    state = json.loads(state_file.read_text())
    dev_idx = 0
    for d in state.get("results", []):
        mode = d.get("mode")
        ev = d.get("evaluation") or {}
        ok = bool(ev.get("task_complete", d.get("task_complete", False)))
        steps = int(ev.get("step_id") or d.get("end_step_id") or 0)
        wall = float((d.get("timing") or {}).get("total_seconds") or 0.0)
        if mode == "formal":
            lid = int(d.get("layout_id") or 0)
            lay = task_layouts[lid] if lid < len(task_layouts) else {}
            records.append(EpisodeRecord(
                harness=harness_name,
                model=model,
                task=task,
                subset=lay.get("subset", "G-Scene"),
                robot=cfg.get("robot", "franka"),
                scene=lay.get("scene", "unknown"),
                variant=lay.get("variant", "dev"),
                layout_id=lid,
                success=ok,
                score=100.0 if ok else 0.0,
                steps=steps,
                wall_seconds=round(wall, 1),
            ))
        elif mode == "interactive":
            dev_idx += 1
            records.append(EpisodeRecord(
                harness=harness_name,
                model=model,
                task=task,
                subset="Dev",
                robot=cfg.get("robot", "franka"),
                scene="dev_wood" if dev_idx % 2 == 1 else "dev_living",
                variant="dev",
                layout_id=dev_idx,
                success=ok,
                score=100.0 if ok else 0.0,
                steps=steps,
                wall_seconds=round(wall, 1),
            ))
    return records


def load_jsonl_with_steps(path: Path) -> list[EpisodeRecord]:
    recs = load_jsonl(path)
    out_dir = path.parent
    for rec in recs:
        if rec.steps == 0:
            rf = out_dir / f"eval_{rec.subset}_{rec.layout_id:02d}" / "result.json"
            if rf.is_file():
                try:
                    d = json.loads(rf.read_text())
                    rec.steps = int((d.get("check") or {}).get("steps", 0))
                except Exception:
                    pass
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", action="append", default=[], help="name=path/to/results.jsonl")
    ap.add_argument("--rax", action="append", default=[], help="name=session_dir:suite_json")
    ap.add_argument("--out", default=None, help="Optional markdown output file")
    args = ap.parse_args()

    by_harness: dict[str, list[EpisodeRecord]] = {}
    for item in args.jsonl:
        name, path = item.split("=", 1)
        p = Path(path)
        if p.is_file():
            by_harness[name] = load_jsonl_with_steps(p)
    for item in args.rax:
        name, rest = item.split("=", 1)
        sdir, spath = rest.split(":", 1)
        by_harness[name] = load_rax_session(Path(sdir), Path(spath), harness_name=name)

    zs_ood = None
    for k, recs in by_harness.items():
        if "zero" in k.lower():
            zs_ood = summarize_records(recs).get("ood_macro_success_rate")
            break

    summaries = {name: summarize_records(recs, zero_shot_ood=zs_ood) for name, recs in by_harness.items()}
    md = format_markdown_table(summaries)
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n")


if __name__ == "__main__":
    main()
