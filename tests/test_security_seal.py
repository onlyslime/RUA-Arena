"""Offline security-seal, artifact-freeze, and environment-scrubbing unit tests."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent.parent / "rua_arena" / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import agy_seal  # noqa: E402
import codex_seal  # noqa: E402


def test_codex_seal_env_scrubbing() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        fake_home = tmp_path / "sealed_codex"
        fake_home.mkdir()
        dirty_env = {
            "PATH": f"/usr/bin:/bin:{codex_seal.EVOBENCH}/bin",
            "RG_HOST_SECRET": "super-secret-value",
            "OPENAI_API_KEY": "sk-dummy-test-value",
            "CODEX_SERVICE_TIER": "fast",
            "OPENAI_SERVICE_TIER": "priority",
            "PYTHONPATH": str(codex_seal.EVOBENCH),
            "HOME": "/home/original",
        }
        clean = codex_seal.sanitize_env(dirty_env, fake_home, workdir=tmp_path)
        assert "RG_HOST_SECRET" not in clean
        assert "CODEX_SERVICE_TIER" not in clean
        assert "OPENAI_SERVICE_TIER" not in clean
        assert clean["CODEX_HOME"] == str(fake_home.resolve())
        assert str(codex_seal.EVOBENCH) not in clean.get("PYTHONPATH", "")


def test_codex_seal_feature_flags_block_web_mcp_and_fast_mode() -> None:
    overrides = set(codex_seal.SEALED_FEATURE_OVERRIDES)
    for required in (
        'web_search="disabled"',
        "features.plugins=false",
        "features.browser_use=false",
        "features.fast_mode=false",
        "features.ultrafast_mode=false",
        "features.memories=false",
        "features.tool_call_mcp_elicitation=false",
    ):
        assert required in overrides, f"Missing required Codex lock: {required}"


def test_agy_seal_vlm_profile_denies_all_mcp_and_shell() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        fake_auth = tmp_path / "auth_root"
        tok = fake_auth / "antigravity-cli" / "antigravity-oauth-token"
        tok.parent.mkdir(parents=True)
        tok.write_text('{"dummy": true}\n', encoding="utf-8")

        prev = os.environ.get("RG_AGY_AUTH_ROOT")
        os.environ["RG_AGY_AUTH_ROOT"] = str(fake_auth)
        home = None
        try:
            home, settings_path, agent_name = agy_seal.create_sealed_agy_home(prefix="rua_test_vlm_", mode="vlm")
            assert agent_name == "rg-sealed-vlm"
            assert (stat.S_IMODE(home.stat().st_mode) & 0o077) == 0

            mcp_cfg = json.loads((home / ".gemini" / "config" / "mcp_config.json").read_text(encoding="utf-8"))
            assert mcp_cfg == {"mcpServers": {}}

            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            assert settings["allowNonWorkspaceAccess"] is False
            assert settings["disableSlashCommands"] is True
            deny = set(settings["permissions"]["deny"])
            for rule in ("mcp(*)", "command(*)", "write_file(*)", "read_file(*)", "read_url(*)", "execute_url(*)"):
                assert rule in deny, f"Missing deny rule {rule}"
        finally:
            if prev is None:
                os.environ.pop("RG_AGY_AUTH_ROOT", None)
            else:
                os.environ["RG_AGY_AUTH_ROOT"] = prev
            if home is not None:
                shutil.rmtree(home, ignore_errors=True)


def test_artifact_freeze_detects_tampering() -> None:
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    import custom_harness_template as tmpl  # noqa: E402

    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "artifacts"
        art.mkdir()
        (art / "skill_a.py").write_text("def pick(): return True\n", encoding="utf-8")
        manifest = tmpl.freeze_artifacts(art)

        # Clean verification passes
        tmpl.verify_frozen(art, manifest)

        # Restore write bit to simulate a rogue test-time mutation -> must raise!
        os.chmod(art, 0o700)
        os.chmod(art / "skill_a.py", 0o600)
        (art / "skill_a.py").write_text("def pick(): return False  # mutated\n", encoding="utf-8")
        raised = False
        try:
            tmpl.verify_frozen(art, manifest)
        except RuntimeError as exc:
            assert "Freeze violation" in str(exc)
            raised = True
        assert raised, "Expected RuntimeError on frozen artifact tampering"
