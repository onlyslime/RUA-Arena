"""Standard plugin API and Practice -> Freeze -> Transfer runner for custom RSI harnesses.

External researchers can integrate any custom Robot-Use Agent (RUA) or recursive
self-improvement (RSI) harness by subclassing ``BaseHarness`` in a standalone
Python file and passing ``--adapter path/to/my_harness.py:MyHarness`` to
``rua-arena eval-custom``.

The runner enforces all benchmark invariants automatically:
  1. Stage 1 Dev Practice capped at K <= 6 rollouts (early stop on 2 distinct passes).
  2. SHA-256 read-only artifact freezing (``chmod a-w``) before Stage 2.
  3. Stage 2 single autonomous rollout per canonical split (``allow_evaluate=False``),
     post-episode SHA-256 tamper verification, host-secret ``/check``, and full
     wall-clock timing written into canonical ``results.jsonl`` and ``result.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import stat
import sys
import time
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


CANONICAL_SPLITS = ("Dev", "G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All")


class SimClient:
    """Thin HTTP JSON-RPC client for ``rua_arena/sim/agent_env.py``."""

    def __init__(self, base_url: str, host_secret: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self._host_secret = host_secret
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def agent_view(self) -> "SimClient":
        """Return an unprivileged client view with the host secret stripped."""
        return SimClient(self.base_url, host_secret="")

    def post(self, endpoint: str, payload: dict[str, Any] | None = None, *, privileged: bool = False) -> dict[str, Any]:
        body = json.dumps(payload or {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if privileged and self._host_secret:
            headers["X-RG-Host-Secret"] = self._host_secret
        req = urllib.request.Request(f"{self.base_url}{endpoint}", data=body, headers=headers, method="POST")
        with self._opener.open(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))


def sha256_tree(root: Path) -> dict[str, str]:
    """Return a deterministic ``{rel_path: sha256_hex}`` digest map for ``root``."""
    digests: dict[str, str] = {}
    if not root.exists():
        return digests
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            digests[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def freeze_artifacts(artifact_dir: Path) -> dict[str, str]:
    """Hash every file in ``artifact_dir`` and remove all write permissions recursively."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = sha256_tree(artifact_dir)
    for p in sorted(artifact_dir.rglob("*"), reverse=True):
        mode = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        if p.is_dir():
            mode |= stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        os.chmod(p, mode)
    return manifest


def unfreeze_for_cleanup(artifact_dir: Path) -> None:
    """Restore owner read/write permissions (helper for temporary dry-run directories)."""
    if not artifact_dir.exists():
        return
    for p in sorted(artifact_dir.rglob("*"), reverse=True):
        os.chmod(p, 0o700 if p.is_dir() else 0o600)
    os.chmod(artifact_dir, 0o700)


def verify_frozen(artifact_dir: Path, expected_manifest: dict[str, str]) -> None:
    """Fail closed if any Stage 2 episode created, edited, or deleted an artifact."""
    actual = sha256_tree(artifact_dir)
    if actual != expected_manifest:
        raise RuntimeError(
            f"Freeze violation detected in {artifact_dir}: "
            f"expected {len(expected_manifest)} files, got {len(actual)} files."
        )


class BaseHarness(ABC):
    """Minimal abstract base class for integrating any external RUA / RSI harness."""

    name: str = "custom_harness"
    visual_input: str = "Raw RGB + Pinhole Calib."

    def __init__(self, *, model: str = "gpt-6.3-astra", effort: str = "medium", **kwargs: Any) -> None:
        self.model = model
        self.effort = effort
        self.extra_config = kwargs

    def practice_episode(
        self,
        sim: SimClient,
        layout: dict[str, Any],
        artifact_dir: Path,
        *,
        step_budget: int = 35,
    ) -> None:
        """Run one Stage 1 practice rollout on a Dev layout (may write to ``artifact_dir``)."""
        self.act_episode(sim, layout, artifact_dir, allow_write=True, step_budget=step_budget)

    def after_practice_feedback(
        self,
        layout: dict[str, Any],
        artifact_dir: Path,
        *,
        success: bool,
        steps: int,
    ) -> None:
        """Optional hook called after each Stage 1 Dev trial with binary completion feedback."""
        _ = (layout, artifact_dir, success, steps)

    @abstractmethod
    def act_episode(
        self,
        sim: SimClient,
        layout: dict[str, Any],
        artifact_dir: Path,
        *,
        allow_write: bool,
        step_budget: int = 35,
    ) -> None:
        """Execute one closed-loop episode using only RGB observations and 6-DoF actions."""


def load_harness_class(spec: str) -> type[BaseHarness]:
    """Load a ``BaseHarness`` subclass from ``path/to/file.py:ClassName`` or ``pkg.mod:ClassName``."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be '<module_or_file>:<ClassName>', got {spec!r}")
    mod_ref, cls_name = spec.rsplit(":", 1)
    if mod_ref.endswith(".py") or "/" in mod_ref:
        file_path = Path(mod_ref).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Adapter file not found: {file_path}")
        spec_obj = importlib.util.spec_from_file_location(file_path.stem, str(file_path))
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Cannot load module from {file_path}")
        mod = importlib.util.module_from_spec(spec_obj)
        sys.modules[file_path.stem] = mod
        spec_obj.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_ref)
    cls = getattr(mod, cls_name, None)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseHarness):
        raise TypeError(f"{spec!r} must resolve to a subclass of rua_arena.harness.harness_api.BaseHarness")
    return cls


def run_task_with_harness(
    harness: BaseHarness,
    sim: SimClient,
    manifest: dict[str, Any],
    *,
    task: str,
    out_dir: Path,
    stage1_budget: int = 6,
    step_budget: int = 35,
    splits: tuple[str, ...] = CANONICAL_SPLITS,
) -> list[dict[str, Any]]:
    """Run the official Practice -> Freeze -> Transfer lifecycle for one task family."""
    if stage1_budget > 6:
        raise ValueError(f"Stage 1 Dev practice budget cannot exceed K=6 (got {stage1_budget}).")

    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = out_dir / "frozen_harness"
    art_dir.mkdir(parents=True, exist_ok=True)
    agent_sim = sim.agent_view()

    task_layouts = [x for x in manifest["layouts"] if x.get("task") == task]
    dev_layouts = [x for x in task_layouts if x.get("subset") == "Dev"]
    if not dev_layouts:
        raise ValueError(f"No Dev layouts found for task={task!r} in manifest.")

    # Stage 1: Dev Practice (K <= 6, early stop after 2 distinct Dev seed passes)
    stage1_trials: list[dict[str, Any]] = []
    passed_seeds: set[int] = set()
    for trial_idx in range(stage1_budget):
        lay = dev_layouts[trial_idx % len(dev_layouts)]
        sim.post(
            "/reset",
            {
                "task": task,
                "subset": "Dev",
                "variant": lay.get("variant", "dev"),
                "scene": lay["scene"],
                "robot": lay.get("robot"),
                "seed": int(lay["seed"]),
                "allow_evaluate": True,
            },
            privileged=True,
        )
        t0 = time.monotonic()
        harness.practice_episode(agent_sim, lay, art_dir, step_budget=step_budget)
        chk = sim.post("/check", {}, privileged=True)
        final = chk.get("final") or chk
        ok = bool(final.get("success", False))
        steps = int(chk.get("steps", chk.get("steps_used", 0)))
        wall = max(0.01, round(time.monotonic() - t0, 3))
        harness.after_practice_feedback(lay, art_dir, success=ok, steps=steps)
        stage1_trials.append({"trial": trial_idx + 1, "seed": int(lay["seed"]), "success": ok, "steps": steps, "wall_seconds": wall})
        if ok:
            passed_seeds.add(int(lay["seed"]))
            if len(passed_seeds) >= min(2, len({int(d["seed"]) for d in dev_layouts})):
                break

    # Freeze Gate: SHA-256 seal + read-only mount
    freeze_manifest = freeze_artifacts(art_dir)
    (out_dir / "dev_rsi_summary.json").write_text(
        json.dumps(
            {
                "harness": harness.name,
                "model": harness.model,
                "effort": harness.effort,
                "task": task,
                "stage1_budget": stage1_budget,
                "stage1_rollouts_used": len(stage1_trials),
                "passed_dev_seeds": sorted(passed_seeds),
                "trials": stage1_trials,
                "freeze_sha256": freeze_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Stage 2: Frozen Single-Rollout Evaluation across canonical splits
    records: list[dict[str, Any]] = []
    results_path = out_dir / "results.jsonl"
    for split in splits:
        candidates = [x for x in task_layouts if x.get("subset") == split]
        if not candidates:
            raise ValueError(f"Missing split={split!r} for task={task!r} in manifest.")
        lay = candidates[0]
        ep_dir = out_dir / f"eval_{split}_00"
        ep_dir.mkdir(parents=True, exist_ok=True)

        sim.post(
            "/reset",
            {
                "task": task,
                "subset": split,
                "variant": lay.get("variant", "dev"),
                "scene": lay["scene"],
                "robot": lay.get("robot"),
                "seed": int(lay["seed"]),
                "instruction": lay.get("instruction"),
                "allow_evaluate": False,
            },
            privileged=True,
        )
        t0 = time.monotonic()
        harness.act_episode(agent_sim, lay, art_dir, allow_write=False, step_budget=step_budget)
        verify_frozen(art_dir, freeze_manifest)
        chk = sim.post("/check", {}, privileged=True)
        final = chk.get("final") or chk
        wall = max(0.01, round(time.monotonic() - t0, 3))
        rec = {
            "harness": harness.name,
            "model": harness.model,
            "effort": harness.effort,
            "task": task,
            "subset": split,
            "robot": lay.get("robot", ""),
            "scene": lay.get("scene", ""),
            "variant": lay.get("variant", ""),
            "layout_id": 0,
            "layout_hash": lay.get("layout_hash", ""),
            "success": bool(final.get("success", False)),
            "score": float(final.get("score", 0.0)),
            "steps": int(chk.get("steps", chk.get("steps_used", 0))),
            "wall_seconds": wall,
            "freeze_verified": True,
        }
        (ep_dir / "result.json").write_text(json.dumps({"record": rec, "check": chk}, indent=2, default=float), encoding="utf-8")
        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        records.append(rec)
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate any custom BaseHarness adapter on RUA-Arena.")
    ap.add_argument("--adapter", required=True, help="Adapter spec '<path/to/file.py:ClassName>' or '<module:ClassName>'")
    ap.add_argument("--sim-url", default="http://127.0.0.1:18200", help="Running agent_env.py HTTP URL")
    ap.add_argument("--suite", default="manifests/public_v5.json", help="Benchmark manifest JSON")
    ap.add_argument("--tasks", default="H03_unfold_basket", help="Comma-separated task keys or 'all'")
    ap.add_argument("--model", default="gpt-6.3-astra", help="Pinned model identifier")
    ap.add_argument("--effort", default="medium", help="Reasoning effort (default: medium)")
    ap.add_argument("--api-base", default="", help="Optional OpenAI-compatible /v1 API base URL")
    ap.add_argument("--api-key-env", default="", help="Optional env var name holding the API key")
    ap.add_argument("--stage1-budget", type=int, default=6, help="Stage 1 Dev practice rollout cap (max 6)")
    ap.add_argument("--step-budget", type=int, default=35, help="Max EEF action steps per episode")
    ap.add_argument("--out", required=True, help="Output directory for results and artifacts")
    args = ap.parse_args(argv)

    manifest = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    harness_cls = load_harness_class(args.adapter)
    harness = harness_cls(
        model=args.model,
        effort=args.effort,
        api_base=args.api_base or None,
        api_key_env=args.api_key_env or None,
    )
    sim = SimClient(args.sim_url, host_secret=os.environ.get("RG_HOST_SECRET", ""))
    tasks = list(manifest["tasks"]) if args.tasks.strip().lower() == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]

    out_root = Path(args.out).resolve()
    for task in tasks:
        print(f"[eval-custom] Running {harness.name} ({args.model}) on {task}...", flush=True)
        recs = run_task_with_harness(
            harness,
            sim,
            manifest,
            task=task,
            out_dir=out_root / task,
            stage1_budget=args.stage1_budget,
            step_budget=args.step_budget,
        )
        ood = [r for r in recs if r["subset"] != "Dev"]
        ood_sr = 100.0 * sum(1 for r in ood if r["success"]) / max(1, len(ood))
        print(f"  -> {task}: Dev={int(recs[0]['success'])*100:.0f}% | OOD={ood_sr:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
