"""Offline integrity checks for the official RUA-Arena v5.9.3 benchmark manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rua_arena.config import get_config


def _load_manifest() -> dict:
    cfg = get_config()
    assert cfg.manifest_path.is_file(), f"Missing manifest at {cfg.manifest_path}"
    return json.loads(cfg.manifest_path.read_text(encoding="utf-8"))


def test_task_and_instance_counts() -> None:
    pub = _load_manifest()
    tasks = pub["tasks"]
    layouts = pub["layouts"]

    assert len(tasks) == 30
    assert len(layouts) == 539

    single = [x for x in layouts if x["robot"] in ("franka", "ur5e")]
    dual = [x for x in layouts if x["robot"] in ("x5", "yam")]
    assert len(single) == 268
    assert len(dual) == 271


def test_split_and_embodiment_distribution() -> None:
    pub = _load_manifest()
    layouts = pub["layouts"]

    by_subset = Counter(x["subset"] for x in layouts)
    assert by_subset == {
        "Dev": 81,
        "G-Scene": 74,
        "G-Obj": 74,
        "G-Task": 74,
        "G-Instr": 81,
        "G-Emb": 81,
        "G-All": 74,
    }

    by_robot = Counter(x["robot"] for x in layouts)
    assert by_robot == {"franka": 191, "ur5e": 77, "x5": 193, "yam": 78}


def test_canonical_slot0_and_instruction_tiers() -> None:
    pub = _load_manifest()
    layouts = pub["layouts"]

    unique_pairs = {(x["task"], x["subset"]) for x in layouts}
    assert len(unique_pairs) == 210  # 30 tasks x 7 splits

    slot0_paired = Counter(x["subset"] for x in layouts if x.get("paired_id_slot") == 0)
    assert slot0_paired == {"Dev": 30, "G-Instr": 30, "G-Emb": 30}

    slot0_instr = Counter(
        x["instruction_level"] for x in layouts if x["subset"] == "G-Instr" and x.get("paired_id_slot") == 0
    )
    hidden_instr = Counter(
        x["instruction_level"] for x in layouts if x["subset"] == "G-Instr" and x.get("paired_id_slot") != 0
    )
    assert slot0_instr == {"I1": 30}
    assert hidden_instr == {"I2": 28, "I3": 23}


def test_all_layouts_oracle_verified_and_unique_hashes() -> None:
    pub = _load_manifest()
    layouts = pub["layouts"]
    assert all(x.get("oracle_verified") is True for x in layouts)
    ids = [x["id"] for x in layouts]
    assert len(ids) == len(set(ids))
    assert isinstance(pub.get("sha256"), str) and len(pub["sha256"]) == 64
