"""Centralized environment-driven configuration for RUA-Arena.

All filesystem and service paths resolve relative to the repository root or
standard `RUA_*` environment variables, keeping the codebase portable across
workstations, containers, and multi-GPU clusters.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BenchmarkConfig:
    """Resolved paths and service endpoints for a RUA-Arena installation."""

    repo_root: Path
    sim_dir: Path
    perception_dir: Path
    harness_dir: Path
    manifest_path: Path
    results_dir: Path
    assets_root: Path
    models_root: Path
    external_harness_dir: Path
    isaac_python: str
    perception_url: str

    def diagnostics(self) -> dict[str, object]:
        """Return a non-destructive readiness summary for the current host."""
        return {
            "repo_root": str(self.repo_root),
            "manifest_exists": self.manifest_path.is_file(),
            "assets_root": str(self.assets_root),
            "assets_exists": self.assets_root.is_dir(),
            "models_root": str(self.models_root),
            "models_exists": self.models_root.is_dir(),
            "external_harness_dir": str(self.external_harness_dir),
            "external_harness_exists": self.external_harness_dir.is_dir(),
            "isaac_python": self.isaac_python,
            "perception_url": self.perception_url,
            "codex_cli": shutil.which("codex") or "(not in PATH)",
            "agy_cli": shutil.which("agy") or "(not in PATH)",
        }


def get_config() -> BenchmarkConfig:
    """Build a BenchmarkConfig from environment variables with portable defaults."""
    repo_root = Path(os.environ.get("RUA_REPO_ROOT", str(REPO_ROOT))).resolve()
    assets_root = Path(os.environ.get("RUA_ASSETS_ROOT", str(repo_root / "assets"))).resolve()
    models_root = Path(os.environ.get("RUA_MODELS_ROOT", str(repo_root / "models"))).resolve()
    manifest_path = Path(
        os.environ.get("RUA_MANIFEST_PATH", str(repo_root / "manifests" / "public_v5.json"))
    ).resolve()
    external_harness_dir = Path(
        os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(repo_root / "external_harnesses"))
    ).resolve()
    return BenchmarkConfig(
        repo_root=repo_root,
        sim_dir=repo_root / "rua_arena" / "sim",
        perception_dir=repo_root / "rua_arena" / "perception",
        harness_dir=repo_root / "rua_arena" / "harness",
        manifest_path=manifest_path,
        results_dir=repo_root / "results",
        assets_root=assets_root,
        models_root=models_root,
        external_harness_dir=external_harness_dir,
        isaac_python=os.environ.get("RUA_ISAAC_PYTHON", "python"),
        perception_url=os.environ.get("RUA_PERCEPTION_URL", "http://127.0.0.1:18114"),
    )
