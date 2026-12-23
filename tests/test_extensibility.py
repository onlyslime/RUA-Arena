"""Offline unit tests for pluggable VLM backends, BaseHarness API, and submission auditing."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from rua_arena.config import get_config
from rua_arena.harness.harness_api import (
    BaseHarness,
    CANONICAL_SPLITS,
    SimClient,
    load_harness_class,
    run_task_with_harness,
    unfreeze_for_cleanup,
)
from rua_arena.harness.model_backends import (
    build_anthropic_payload,
    build_openai_chat_payload,
    resolve_backend,
)
from rua_arena.harness.submission import validate_submission


def test_model_backend_resolution_and_payloads() -> None:
    # 1. Explicit OpenAI-compatible endpoint (vLLM / OpenRouter / Gemini OpenAI-compat / OpenAI)
    cfg = resolve_backend(
        "Qwen/Qwen2.5-VL-72B-Instruct",
        api_base="http://127.0.0.1:8000/v1",
        reasoning_effort="medium",
    )
    assert cfg.provider == "openai_compat"
    assert cfg.api_base == "http://127.0.0.1:8000/v1"
    blocks = [
        {"type": "input_text", "text": "Move to apple"},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"},
    ]
    oai = build_openai_chat_payload("System prompt", blocks, cfg)
    assert oai["model"] == "Qwen/Qwen2.5-VL-72B-Instruct"
    assert oai["messages"][1]["content"][0] == {"type": "text", "text": "Move to apple"}
    assert oai["messages"][1]["content"][1]["type"] == "image_url"

    # 2. Native Anthropic Messages payload formatting
    prev = os.environ.get("ANTHROPIC_API_KEY")
    os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test-dummy"
    try:
        acfg = resolve_backend("claude-sonnet-4-5")
        assert acfg.provider == "anthropic"
        apayload = build_anthropic_payload("System prompt", blocks, acfg)
        assert apayload["messages"][0]["content"][1]["source"]["type"] == "base64"
        assert apayload["messages"][0]["content"][1]["source"]["media_type"] == "image/jpeg"
        assert apayload["messages"][0]["content"][1]["source"]["data"] == "AAAA"
    finally:
        if prev is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = prev


def test_custom_harness_lifecycle_and_freeze_enforcement() -> None:
    cls = load_harness_class("examples/custom_harness_template.py:ExampleCustomHarness")
    assert issubclass(cls, BaseHarness)

    class _MockSim(SimClient):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:9999", host_secret="secret")
            self.resets: list[dict[str, Any]] = []
            self.eval_flags: list[bool] = []

        def agent_view(self) -> SimClient:
            return self

        def post(self, endpoint: str, payload: dict[str, Any] | None = None, *, privileged: bool = False) -> dict[str, Any]:
            if endpoint == "/reset":
                assert privileged
                self.resets.append(payload or {})
                self.eval_flags.append(bool((payload or {}).get("allow_evaluate")))
                return {"ok": True}
            if endpoint == "/look":
                return {"images": {}, "state": {"right": {"x": 0.0}}}
            if endpoint == "/camera_info":
                return {"front": {"fx": 500.0}}
            if endpoint == "/check":
                assert privileged
                return {
                    "steps": 10,
                    "final": {
                        "success": True,
                        "score": 100.0,
                        "process_diag": {"monitor_samples": 120},
                        "process_violations": [],
                        "strict_failed": [],
                    },
                }
            return {"ok": True}

    manifest = json.loads(get_config().manifest_path.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="rua_custom_test_"))
    try:
        sim = _MockSim()
        harness = cls(model="demo-vlm", api_base="http://127.0.0.1:8000/v1")
        recs = run_task_with_harness(
            harness,
            sim,
            manifest,
            task="H03_unfold_basket",
            out_dir=tmp / "H03_unfold_basket",
            stage1_budget=6,
        )
        # Early stop after 2 distinct Dev seeds pass in Stage 1 + 7 canonical splits in Stage 2
        assert sim.eval_flags[:2] == [True, True]
        assert sim.eval_flags[2:] == [False] * 7
        assert len(recs) == 7
        assert all(r["freeze_verified"] for r in recs)

        # Partial submission audit should PASS on this cleanly generated task directory
        rep = validate_submission(tmp, allow_partial=True)
        assert rep["valid"], rep["errors"]
        assert rep["canonical_cells"] == 7
        assert rep["passing_audited"] == 7
    finally:
        unfreeze_for_cleanup(tmp / "H03_unfold_basket" / "frozen_harness")
        shutil.rmtree(tmp, ignore_errors=True)


def test_submission_validator_catches_missing_and_process_violations() -> None:
    manifest = json.loads(get_config().manifest_path.read_text(encoding="utf-8"))
    tasks = list(manifest["tasks"])
    tmp = Path(tempfile.mkdtemp(prefix="rua_sub_test_"))
    try:
        # Build a complete 210-episode synthetic valid run
        for task in tasks:
            tdir = tmp / task
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "dev_rsi_summary.json").write_text(
                json.dumps({"stage1_rollouts_used": 4, "freeze_sha256": {"skills.py": "abc"}}),
                encoding="utf-8",
            )
            lines = []
            for split in CANONICAL_SPLITS:
                ok = split in ("Dev", "G-Scene", "G-Obj")
                rec = {
                    "harness": "my_rsi",
                    "model": "qwen2.5-vl-72b",
                    "task": task,
                    "subset": split,
                    "layout_id": 0,
                    "success": ok,
                    "score": 100.0 if ok else 0.0,
                    "steps": 15,
                    "wall_seconds": 120.0,
                    "freeze_verified": True,
                }
                lines.append(json.dumps(rec))
                ep = tdir / f"eval_{split}_00"
                ep.mkdir(parents=True, exist_ok=True)
                (ep / "result.json").write_text(
                    json.dumps(
                        {
                            "record": rec,
                            "check": {
                                "final": {
                                    "success": ok,
                                    "score": rec["score"],
                                    "process_diag": {"monitor_samples": 100},
                                    "process_violations": [],
                                    "strict_failed": [],
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            (tdir / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        good = validate_submission(tmp)
        assert good["valid"], good["errors"]
        assert good["canonical_cells"] == 210
        assert good["metrics"]["dev_sr"] == 100.0
        assert round(good["metrics"]["ood_macro_sr"], 2) == 33.33

        # Inject a ProcessMonitor violation on one passing episode -> validator must FAIL
        bad_ep = tmp / tasks[0] / "eval_G-Scene_00" / "result.json"
        payload = json.loads(bad_ep.read_text(encoding="utf-8"))
        payload["check"]["final"]["process_violations"] = ["ever_off_table"]
        bad_ep.write_text(json.dumps(payload), encoding="utf-8")
        bad = validate_submission(tmp)
        assert not bad["valid"]
        assert any("ProcessMonitor violations" in e for e in bad["errors"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
