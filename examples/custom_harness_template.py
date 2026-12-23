#!/usr/bin/env python3
"""Minimal template for integrating a custom RSI / RUA harness with RUA-Arena.

Implements the official three-step Practice -> Freeze -> Transfer contract:
  1. Stage 1 (Dev Practice): up to K=6 rollouts on Dev layouts with binary feedback.
  2. Freeze Gate: SHA-256 hash and chmod read-only every learned artifact file.
  3. Stage 2 (Frozen Transfer): single autonomous rollout per canonical split
     with zero test-time reward feedback and post-episode SHA-256 verification.

Run against a live `agent_env.py` server:
    python examples/custom_harness_template.py --sim-url http://127.0.0.1:18200 --task H03_unfold_basket
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


class SimClient:
    """Thin client over RUA-Arena's narrow JSON-RPC HTTP interface."""

    def __init__(self, base_url: str, host_secret: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.host_secret = host_secret
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = json.dumps(payload or {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.host_secret:
            headers["X-RG-Host-Secret"] = self.host_secret
        req = urllib.request.Request(f"{self.base_url}{endpoint}", data=body, headers=headers, method="POST")
        with self._opener.open(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))


def sha256_tree(root: Path) -> dict[str, str]:
    """Compute a deterministic SHA-256 manifest for all files inside an artifact directory."""
    digests: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            digests[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def freeze_artifacts(artifact_dir: Path) -> dict[str, str]:
    """Seal all learned artifacts read-only and return their SHA-256 manifest."""
    manifest = sha256_tree(artifact_dir)
    for p in sorted(artifact_dir.rglob("*"), reverse=True):
        mode = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        if p.is_dir():
            mode |= stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        os.chmod(p, mode)
    return manifest


def verify_frozen(artifact_dir: Path, expected_manifest: dict[str, str]) -> None:
    """Fail closed if any Stage 2 episode mutated, created, or deleted an artifact."""
    actual = sha256_tree(artifact_dir)
    if actual != expected_manifest:
        raise RuntimeError(f"Freeze violation detected! Expected {expected_manifest}, got {actual}")


def run_policy_episode(
    sim: SimClient,
    artifact_dir: Path,
    *,
    allow_write: bool,
    step_budget: int = 35,
) -> int:
    """Replace this stub with your RUA/VLM closed-loop policy."""
    obs = sim.post("/look", {"include_depth": False})
    _ = sim.post("/camera_info")
    # Example single safe no-op observation inspect; integrate your VLM + skill executor here.
    arms = list((obs.get("state") or obs.get("arms") or {"right": {}}).keys())
    if allow_write:
        note = artifact_dir / "lessons.md"
        prev = note.read_text(encoding="utf-8") if note.is_file() else ""
        note.write_text(prev + f"- Observed arms={arms}, budget={step_budget}\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal RUA-Arena custom RSI harness template.")
    ap.add_argument("--sim-url", default="http://127.0.0.1:18200")
    ap.add_argument("--task", default="H03_unfold_basket")
    ap.add_argument("--artifact-dir", default="/tmp/rua_custom_artifacts")
    ap.add_argument("--dry-run", action="store_true", help="Verify freeze/tamper logic without a live sim server")
    args = ap.parse_args()

    if args.dry_run:
        tmp_dir = Path(tempfile.mkdtemp(prefix="rua_dry_run_"))
        try:
            (tmp_dir / "skills.py").write_text("# Stage 1 learned skill stub\n", encoding="utf-8")
            manifest = freeze_artifacts(tmp_dir)
            verify_frozen(tmp_dir, manifest)
            print(f"[DRY-RUN PASS] Sealed {len(manifest)} artifact file(s): {manifest}")
        finally:
            for p in sorted(tmp_dir.rglob("*"), reverse=True):
                os.chmod(p, 0o700 if p.is_dir() else 0o600)
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return 0

    art_dir = Path(args.artifact_dir).resolve()
    art_dir.mkdir(parents=True, exist_ok=True)

    host_secret = os.environ.get("RG_HOST_SECRET", "")
    sim = SimClient(args.sim_url, host_secret=host_secret)

    # Stage 1: Practice on Dev (binary feedback permitted)
    sim.post("/reset", {"task": args.task, "subset": "Dev", "allow_evaluate": True})
    run_policy_episode(sim, art_dir, allow_write=True)
    dev_check = sim.post("/check")
    print("Stage 1 Dev check:", dev_check.get("success"), dev_check.get("score"))

    # Freeze Gate: SHA-256 seal + read-only chmod
    manifest = freeze_artifacts(art_dir)

    # Stage 2: Frozen OOD Transfer (zero reward feedback, post-episode hash check)
    for split in ("G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All"):
        sim.post("/reset", {"task": args.task, "subset": split, "allow_evaluate": False})
        run_policy_episode(sim, art_dir, allow_write=False)
        verify_frozen(art_dir, manifest)
        res = sim.post("/check")
        print(f"Stage 2 {split:8s}: success={res.get('success')} score={res.get('score')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
