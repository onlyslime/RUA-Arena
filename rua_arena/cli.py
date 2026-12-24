"""Unified command-line interface for RUA-Arena."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from rua_arena import __version__
from rua_arena.config import get_config


HARNESS_REGISTRY = [
    ("zero_shot", "Pure VLM Zero-Shot", "Stateless baseline (skips Stage 1)", "None", "Raw RGB + Pinhole Calib."),
    ("rpent", "RPent", "Memory-guided primitive recovery", "Episodic memory", "RGB + Shared Perception (SAM 3.1 / DA3)"),
    ("enpire", "ENPIRE", "Regression-gated policy refinement", "Policy + helpers", "RGB + Shared Perception (SAM 3.1 / DA3 / Grasp)"),
    ("aspire", "ASPIRE", "Verified modular skill discovery", "Skill library", "RGB + Shared Perception (SAM 3.1 / DA3 / Grasp)"),
    ("embodiedevo", "EmbodiedEvo", "Dual-system code evolution", "Skills + lessons", "Raw RGB + Pinhole Calib."),
    ("roborsi", "RoboRSI", "Top-down hierarchical skill trees", "Skill trees", "RGB + Shared Perception (SAM 3.1 / DA3 / Grasp)"),
    ("seek", "SEEK", "Structured procedure refinement", "Procedures + rules", "RGB + Shared Perception (SAM 3.1)"),
]

TASK_METADATA = {
    "H01_lamp_on_book": ("S01", "Lamp on Book", "single", "Articulated"),
    "H03_unfold_basket": ("S02", "Unfold Basket", "single", "Articulated"),
    "H04_child_safety": ("S03", "Child Safety Sorting", "single", "Sorting"),
    "H05_laptop_space": ("S04", "Laptop Workspace", "single", "Spatial Align"),
    "H06_restore_photo": ("S05", "Restore Goal Photo", "single", "Spatial Align"),
    "H07_pencils_by_card": ("S06", "Pencils by Card", "single", "Sorting"),
    "H11_shelf_book_insert": ("S07", "Shelf Book Insert", "single", "Spatial Align"),
    "H15_detour_board_push": ("S08", "Detour Board Push", "single", "Detour/Occlusion"),
    "H17_unstack_uncover": ("S09", "Unstack & Uncover", "single", "Detour/Occlusion"),
    "H21_breadbox_store": ("S10", "Breadbox Storage", "single", "Articulated"),
    "H22_cutlery_align": ("S11", "Cutlery Alignment", "single", "Spatial Align"),
    "H23_graduated_dish_stack": ("S12", "Graduated Dish Stack", "single", "Spatial Align"),
    "H26_trash_bin_dispose": ("S13", "Trash Bin Disposal", "single", "Sorting"),
    "H27_multi_drawer_sort": ("S14", "Multi-Drawer Sorting", "single", "Sorting"),
    "H28_toolbox_unlatch_open": ("S15", "Toolbox Unlatch", "single", "Articulated"),
    "D2_notebook_from_stack": ("D01", "Notebook from Stack", "dual", "Compliant"),
    "D3_spring_drawer": ("D02", "Spring Drawer Hold", "dual", "Compliant"),
    "D23_double_door_cabinet": ("D03", "Double-Door Cabinet", "dual", "Articulated"),
    "D24_sliding_door_cabinet": ("D04", "Sliding-Door Cabinet", "dual", "Articulated"),
    "D25_bimanual_tray_carry": ("D05", "Bimanual Tray Carry", "dual", "Transport"),
    "D26_bimanual_sleeve_slide": ("D06", "Sleeve Slide Extract", "dual", "Compliant"),
    "D27_bimanual_carton_unpack": ("D07", "Carton Unpack", "dual", "Transport"),
    "D28_bimanual_handover": ("D08", "Bimanual Handover", "dual", "Transport"),
    "D29_bimanual_swap_coasters": ("D09", "Coaster Swap", "dual", "Detour/Occlusion"),
    "D30_laptop_stabilize_open": ("D10", "Laptop Stabilize Open", "dual", "Compliant"),
    "D31_drawer_kit_bimanual": ("D11", "Drawer Kit Packing", "dual", "Compliant"),
    "D32_bimanual_pitcher_pour": ("D12", "Pitcher Pour", "dual", "Transport"),
    "D33_bimanual_sweep_dustpan": ("D13", "Sweep into Dustpan", "dual", "Detour/Occlusion"),
    "D34_bimanual_dual_sort": ("D14", "Dual-Bin Sorting", "dual", "Sorting"),
    "D35_bimanual_bar_reorient": ("D15", "Long-Bar Reorient", "dual", "Transport"),
}


def cmd_info(_args: argparse.Namespace) -> int:
    cfg = get_config()
    diag = cfg.diagnostics()
    print(f"RUA-Arena v{__version__}")
    print("-" * 60)
    for k, v in diag.items():
        print(f"  {k:24s}: {v}")
    if cfg.manifest_path.is_file():
        pub = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
        by_sub = Counter(x["subset"] for x in pub["layouts"])
        print("-" * 60)
        print(f"  Manifest tasks          : {len(pub['tasks'])}")
        print(f"  Verified instances      : {len(pub['layouts'])}")
        print(f"  Split breakdown         : {dict(sorted(by_sub.items()))}")
        print(f"  Manifest SHA-256        : {pub.get('sha256', 'n/a')[:16]}...")
    return 0


def cmd_list_tasks(args: argparse.Namespace) -> int:
    cfg = get_config()
    pub = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
    counts = Counter(x["task"] for x in pub["layouts"])
    print(f"{'ID':4s} | {'Task Key':28s} | {'Arm':6s} | {'Domain':16s} | {'Inst.':>5s}")
    print("-" * 72)
    total_tasks = 0
    total_inst = 0
    for task_key in sorted(pub["tasks"], key=lambda k: TASK_METADATA.get(k, ("ZZ", k, "", ""))[0]):
        code, _title, arm, domain = TASK_METADATA.get(task_key, ("--", task_key, "?", "?"))
        if args.arm != "all" and arm != args.arm:
            continue
        if args.domain and args.domain.lower() not in domain.lower():
            continue
        n = counts[task_key]
        total_tasks += 1
        total_inst += n
        print(f"{code:4s} | {task_key:28s} | {arm:6s} | {domain:16s} | {n:5d}")
    print("-" * 72)
    print(f"Total: {total_tasks} task families, {total_inst} verified instances")
    return 0


def cmd_list_harnesses(_args: argparse.Namespace) -> int:
    print(f"{'ID':12s} | {'Name':18s} | {'RSI Mechanism':34s} | {'Visual Input'}")
    print("-" * 112)
    for hid, name, mech, _art, vis in HARNESS_REGISTRY:
        print(f"{hid:12s} | {name:18s} | {mech:34s} | {vis}")
    return 0


def cmd_reproduce_tables(args: argparse.Namespace) -> int:
    cfg = get_config()
    script = cfg.repo_root / "examples" / "reproduce_paper_tables.py"
    if not script.is_file():
        print(f"Error: {script} not found.", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script), "--table", args.table]
    return subprocess.call(cmd)


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = get_config()
    runner = cfg.harness_dir / "run_harness.py"
    cmd = [sys.executable, str(runner), *args.extra]
    return subprocess.call(cmd)


def cmd_score(args: argparse.Namespace) -> int:
    cfg = get_config()
    scorer = cfg.harness_dir / "compare_harnesses.py"
    cmd = [sys.executable, str(scorer), *args.extra]
    return subprocess.call(cmd)


def cmd_eval_custom(args: argparse.Namespace) -> int:
    from rua_arena.harness.harness_api import main as custom_main

    return custom_main(list(args.extra))


def cmd_validate_submission(args: argparse.Namespace) -> int:
    from rua_arena.harness.submission import main as sub_main

    return sub_main(list(args.extra))


_FORWARDED_COMMANDS = {
    "eval": (cmd_eval, "Pass arguments through to rua_arena/harness/run_harness.py"),
    "score": (cmd_score, "Aggregate and compare evaluation runs via compare_harnesses.py"),
    "eval-custom": (cmd_eval_custom, "Run any custom BaseHarness adapter with Practice->Freeze->Transfer"),
    "validate-submission": (
        cmd_validate_submission,
        "Audit an evaluation directory against official leaderboard rules",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rua-arena",
        description="RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents",
    )
    parser.add_argument("--version", action="version", version=f"rua-arena {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show resolved paths, manifest summary, and environment readiness")
    p_info.set_defaults(func=cmd_info)

    p_tasks = sub.add_parser("list-tasks", help="List all 30 manipulation task families and verified instance counts")
    p_tasks.add_argument("--arm", choices=["all", "single", "dual"], default="all")
    p_tasks.add_argument("--domain", default="", help="Filter by domain substring (e.g. Articulated, Compliant)")
    p_tasks.set_defaults(func=cmd_list_tasks)

    p_har = sub.add_parser("list-harnesses", help="List the seven benchmarked harnesses and their configurations")
    p_har.set_defaults(func=cmd_list_harnesses)

    p_rep = sub.add_parser("reproduce-tables", help="Reproduce paper Tables 2, 3, 4, and 5 from verified results JSONs")
    p_rep.add_argument("--table", choices=["all", "2", "3", "4", "5"], default="all")
    p_rep.set_defaults(func=cmd_reproduce_tables)

    for name, (handler, description) in _FORWARDED_COMMANDS.items():
        command = sub.add_parser(name, help=description)
        command.add_argument("extra", nargs=argparse.REMAINDER)
        command.set_defaults(func=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in _FORWARDED_COMMANDS:
        # REMAINDER still lets argparse consume leading options, including --help.
        args = parser.parse_args(argv[:1])
        args.extra = argv[1:]
    else:
        args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
