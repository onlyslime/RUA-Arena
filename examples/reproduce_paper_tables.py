#!/usr/bin/env python3
"""Reproduce RUA-Arena paper Tables 2, 3, 4, and 5 directly from verified results JSONs.

Usage:
    python examples/reproduce_paper_tables.py --table all
    python examples/reproduce_paper_tables.py --table 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEADERBOARD_JSON = REPO_ROOT / "results" / "leaderboard_v593.json"
ABLATIONS_JSON = REPO_ROOT / "results" / "ablations_table5.json"

FW_ORDER = [
    ("zero_shot", "Zero-Shot"),
    ("rpent", "RPent"),
    ("enpire", "ENPIRE"),
    ("aspire", "ASPIRE"),
    ("embodiedevo", "EmbodiedEvo"),
    ("roborsi", "RoboRSI"),
    ("seek", "SEEK"),
]


def print_table2(data: dict) -> None:
    print("\n=== Table 2: Main Leaderboard (30 tasks, 210 eps/harness, 4,410 total) ===")
    hdr = f"{'Harness':12s} | {'Dev':>5s} {'Scene':>5s} {'Obj':>5s} {'Rule':>5s} {'Instr':>5s} {'Emb':>5s} {'Comp':>5s} | {'OOD':>5s} {'Score':>5s} {'AT600':>5s} {'SPLt':>5s} {'Gap':>5s} {'dRSI':>6s}"
    for key, title in [("neon", "Gemini 4 Neon"), ("astra", "GPT-6.3 Astra"), ("luna", "GPT-6-Luna")]:
        print(f"\n[{title}]")
        print(hdr)
        print("-" * len(hdr))
        zs_ood = data[key]["summary"]["zero_shot"]["ood_macro"]
        for fw, label in FW_ORDER:
            s = data[key]["summary"][fw]
            sub = s["subsets_sr"]
            o180 = s["ood_180"]
            drsi = s["ood_macro"] - zs_ood
            print(
                f"{label:12s} | {sub['Dev']:5.1f} {sub['G-Scene']:5.1f} {sub['G-Obj']:5.1f} "
                f"{sub['G-Task']:5.1f} {sub['G-Instr']:5.1f} {sub['G-Emb']:5.1f} {sub['G-All']:5.1f} | "
                f"{s['ood_macro']:5.1f} {s['ood_score']:5.1f} {o180['at600']:5.1f} {o180['spl_t']:5.1f} "
                f"{s['gap']:+5.1f} {drsi:+6.1f}"
            )


def print_table3(data: dict) -> None:
    print("\n=== Table 3: Single-Arm vs. Bimanual OOD Macro SR (%) ===")
    hdr = f"{'Harness':12s} | {'Neon S':>6s} {'Neon D':>6s} | {'Astra S':>7s} {'Astra D':>7s} | {'Luna S':>6s} {'Luna D':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for fw, label in FW_ORDER:
        n = data["neon"]["summary"][fw]
        a = data["astra"]["summary"][fw]
        l = data["luna"]["summary"][fw]
        print(
            f"{label:12s} | {n['single_ood_sr']:6.1f} {n['dual_ood_sr']:6.1f} | "
            f"{a['single_ood_sr']:7.1f} {a['dual_ood_sr']:7.1f} | "
            f"{l['single_ood_sr']:6.1f} {l['dual_ood_sr']:6.1f}"
        )


def print_table4(data: dict) -> None:
    print("\n=== Table 4: Time-Aware Evaluation (All 210 Episodes, Sorted by AT-SR(600)) ===")
    hdr = f"{'Harness':12s} | {'SR%':>5s} {'Wall(s)':>7s} {'s/st':>5s} {'@240s':>5s} {'@300s':>5s} {'AT300':>5s} {'AT600':>5s} {'SPLt':>5s} {'TTS(s)':>6s}"
    for key, title in [("astra", "GPT-6.3 Astra"), ("neon", "Gemini 4 Neon")]:
        print(f"\n[{title}]")
        print(hdr)
        print("-" * len(hdr))
        rows = sorted(
            ((fw, label, data[key]["summary"][fw]["all_210"]) for fw, label in FW_ORDER),
            key=lambda x: -x[2]["at600"],
        )
        for _fw, label, m in rows:
            print(
                f"{label:12s} | {m['sr']:5.1f} {m['avg_wall']:7.1f} {m['s_per_step']:5.1f} "
                f"{m['sr240']:5.1f} {m['sr300']:5.1f} {m['at300']:5.1f} {m['at600']:5.1f} "
                f"{m['spl_t']:5.1f} {m['tts']:6.0f}"
            )


def print_table5(ab: dict) -> None:
    print("\n=== Table 5: Controlled 6-Domain Protocol Ablations (GPT-6.3 Astra, 546 Ablation Eps) ===")
    hdr = f"{'Setting':38s} | {'Dev':>5s} {'OOD':>5s} {'[95% CI]':>13s} {'Gap':>6s} {'dOOD':>6s} {'AT600':>5s} {'Wall':>6s}"
    print(hdr)
    print("-" * len(hdr))

    ee_anchor = ab["baselines"]["standard_ee"]["ood_pass"]
    zs_anchor = ab["baselines"]["zero_shot"]["ood_pass"]
    rp_anchor = ab["baselines"]["standard_rpent"]["ood_pass"]

    rows = [
        ("Standard EmbodiedEvo (K=6, med.)", ab["baselines"]["standard_ee"], ee_anchor),
        ("Zero-Shot Baseline (med.)", ab["baselines"]["zero_shot"], zs_anchor),
        ("EE K=0 (cold-start scaffold)", ab["ablations"]["k0_cold"], ee_anchor),
        ("EE K=2 Dev rollouts", ab["ablations"]["k2_budget"], ee_anchor),
        ("EE K=4 Dev rollouts", ab["ablations"]["k4_budget"], ee_anchor),
        ("EE K=10 Dev rollouts", ab["ablations"]["k10_budget"], ee_anchor),
        ("EE + privileged depth & 3D poses", ab["ablations"]["privileged_depth_3d"], ee_anchor),
        ("Zero-Shot + privileged 3D poses", ab["ablations"]["zs_privileged_depth_3d"], zs_anchor),
        ("EE Unfrozen test-time writes", ab["ablations"]["unfrozen"], ee_anchor),
        ("EE 3x test-time retries", ab["ablations"]["retries_3x"], ee_anchor),
        ("EE Test-time binary reward", ab["ablations"]["test_reward"], ee_anchor),
        ("EE Low reasoning effort", ab["ablations"]["low_effort"], ee_anchor),
        ("EE High reasoning effort", ab["ablations"]["high_effort"], ee_anchor),
        ("RPent Standard (K=6, med.)", ab["baselines"]["standard_rpent"], rp_anchor),
        ("RPent K=0 (empty memory)", ab["ablations"]["rpent_k0"], rp_anchor),
        ("RPent 3x test-time retries", ab["ablations"]["rpent_retries_3x"], rp_anchor),
    ]
    for label, row, anchor_pass in rows:
        ci = row.get("ood_wilson95", [0.0, 0.0])
        dood = 100.0 * (row["ood_pass"] - anchor_pass) / 36.0
        print(
            f"{label:38s} | {row['dev_sr']:5.1f} {row['ood_sr']:5.1f} "
            f"[{ci[0]:4.1f}, {ci[1]:4.1f}] {row['gap']:+6.1f} {dood:+6.1f} "
            f"{row['at_ood_600']:5.1f} {row['mean_wall_s']:5.1f}s"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce RUA-Arena paper tables from verified JSON results.")
    ap.add_argument("--table", choices=["all", "2", "3", "4", "5"], default="all")
    args = ap.parse_args()

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    ab = json.loads(ABLATIONS_JSON.read_text(encoding="utf-8"))

    if args.table in ("all", "2"):
        print_table2(lb)
    if args.table in ("all", "3"):
        print_table3(lb)
    if args.table in ("all", "4"):
        print_table4(lb)
    if args.table in ("all", "5"):
        print_table5(ab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
