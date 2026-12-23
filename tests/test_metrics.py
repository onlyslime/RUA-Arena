"""Verify exact arithmetic consistency of published benchmark and ablation metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEADERBOARD_PATH = REPO_ROOT / "results" / "leaderboard_v593.json"
ABLATIONS_PATH = REPO_ROOT / "results" / "ablations_table5.json"

OOD_SPLITS = ("G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All")
HARNESSES = ("zero_shot", "rpent", "enpire", "aspire", "embodiedevo", "roborsi", "seek")


def _round_half_up(val: float, ndigits: int = 1) -> float:
    scale = 10**ndigits
    return math.floor(val * scale + 0.5) / scale


def test_leaderboard_episode_counts_and_audit() -> None:
    data = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))
    for backbone in ("astra", "neon", "luna"):
        fp = data[backbone]["fp_audit"]
        assert fp["total_rows"] == 1470
        assert fp["missing_pass_json"] == 0
        assert fp["suspicious_pass"] == 0

    assert data["astra"]["fp_audit"]["total_overrides"] == 41
    assert data["neon"]["fp_audit"]["total_overrides"] == 55
    assert data["astra"]["fp_audit"]["total_overrides"] + data["neon"]["fp_audit"]["total_overrides"] == 96
    assert data["luna"]["fp_audit"]["pass_rows"] == 13
    assert data["luna"]["fp_audit"]["total_overrides"] == 0


def test_leaderboard_cross_table_arithmetic() -> None:
    data = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))
    for backbone in ("astra", "neon", "luna"):
        for fw in HARNESSES:
            s = data[backbone]["summary"][fw]
            sub = s["subsets_sr"]
            mean_ood = sum(sub[k] for k in OOD_SPLITS) / len(OOD_SPLITS)
            assert abs(mean_ood - s["ood_macro"]) <= 0.11
            assert abs((s["dev_sr"] - s["ood_macro"]) - s["gap"]) <= 0.11
            assert abs(0.5 * (s["single_ood_sr"] + s["dual_ood_sr"]) - s["ood_macro"]) <= 0.11

            dev_ok = round(s["dev_sr"] * 30 / 100.0)
            ood_ok = s["ood_180"]["n_ok"]
            if dev_ok > 0 and s["retention"] is not None:
                expected_ret = _round_half_up((ood_ok / 180.0) / (dev_ok / 30.0) * 100.0, 1)
                assert s["retention"] == expected_ret


def test_table5_ablations_arithmetic() -> None:
    ab = json.loads(ABLATIONS_PATH.read_text(encoding="utf-8"))
    assert len(ab["tasks"]) == 6
    assert len(ab["ablations"]) == 13

    total_ablation_passes = 0
    for grp in ("baselines", "ablations"):
        for name, row in ab[grp].items():
            assert row["n_eps"] == 42, f"{name} expected 42 eps"
            assert abs(row["dev_sr"] - round(100.0 * row["dev_pass"] / 6, 1)) <= 0.05
            assert abs(row["ood_sr"] - round(100.0 * row["ood_pass"] / 36, 1)) <= 0.05
            assert abs(row["gap"] - round(row["dev_sr"] - row["ood_sr"], 1)) <= 0.11
            ci = row["ood_wilson95"]
            assert 0.0 <= ci[0] <= row["ood_sr"] <= ci[1] <= 100.0
            if grp == "ablations":
                total_ablation_passes += row["dev_pass"] + row["ood_pass"]

    assert total_ablation_passes == 321
    assert ab["panel_validation"]["kendall_tau_b_vs_30task"] == 0.81
