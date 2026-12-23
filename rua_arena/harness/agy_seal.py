"""Hermetic Anti-Cheat & Minimal-Harness Antigravity CLI (`agy`) Seal for RoboRSI-Gen v5.8+.

Mirrors `codex_seal.py` 1-to-1 for Google Antigravity (`agy` CLI) models (e.g. `gemini-4-neon-medium`):
  1. Ephemeral per-episode HOME directory copying ONLY the minimal 0600 OAuth/onboarding files
     (ZERO conversations, ZERO brain/artifacts, ZERO conversation_summaries.db, ZERO user skills/plugins/MCP).
  2. Custom minimal agent profile (`rg-sealed-cli` or `rg-sealed-vlm`) that strips ALL search,
     web/URL, browser, subagent, swarm, marketplace, schedule, image-gen, and external MCP tools
     from the model's context while preserving `agy`'s native harness and context compaction.
  3. Strict `settings.json` (`allowNonWorkspaceAccess=false`, `disableSlashCommands=true`,
     `permissions.deny` blocking `read_url(*)`, `execute_url(*)`, `download_url(*)`, `mcp(*)`,
     plus `command(*)` and `write_file(*)` in pure-VLM mode).
  4. OS-kernel Linux `setpriv --reuid=61000..65534` / macOS Seatbelt confinement via `codex_seal`.
  5. Prompt passed exclusively via `stream-json` stdin (ZERO prompt leakage in `/proc/<pid>/cmdline`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from codex_seal import (
    IS_LINUX,
    LINUX_PROXY_URL,
    LINUX_UNPRIV_GID,
    LINUX_UNPRIV_UID,
    _prep_linux_unpriv_paths,
    can_use_linux_setpriv,
    run_subprocess_pgrp,
    sanitize_env,
    wrap_codex_command,
)

AGY_BIN = os.environ.get(
    "RG_AGY_BIN",
    os.environ.get("RUA_AGY_BIN") or shutil.which("agy") or "agy",
)
AGY_AUTH_SRC_ROOT = Path(os.environ.get("RG_AGY_AUTH_ROOT", str(Path.home() / ".gemini")))

_AGY_PREFIXES = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.",
    "gemini-pro-orchestrator",
    "agy-",
    "antigravity-",
)

_AUTH_COPY_REL = (
    "antigravity-cli/antigravity-oauth-token",
    "antigravity-cli/antigravity-oauth-token-unified",
    "antigravity-cli/antigravity-oauth-token-unified-session",
    "antigravity-cli/jetski_state.pbtxt",
    "antigravity-cli/installation_id",
    "antigravity-cli/cache/acp-auth-state.json",
    "antigravity-cli/cache/onboarding.json",
    "antigravity-cli/cache/default_project_id.txt",
    "config/config.json",
    "config/projects/default-cli-project.json",
)

_EFFORT_SUFFIXES = ("-xhigh", "-high", "-medium", "-low", "-max")


def is_antigravity_model(model: str | None) -> bool:
    """Return True if `model` should be routed through the official Antigravity CLI (`agy`)."""
    raw = str(model or "").strip().lower()
    for pfx in ("openai/", "openai-responses:", "openai-chat:", "google/", "antigravity/", "agy:"):
        if raw.startswith(pfx):
            raw = raw[len(pfx):]
    return raw.startswith(_AGY_PREFIXES)


def normalize_agy_model(model: str, effort: str = "medium") -> tuple[str, str, str]:
    """Return `(cli_slug, acp_model, locked_effort)` for an Antigravity model string.

    Always pins `locked_effort` (default `'medium'`), e.g.:
      ('gemini-4-neon-medium', 'gemini-4-neon', 'medium')
    """
    raw = str(model or "gemini-4-neon-medium").strip()
    for pfx in ("openai/", "openai-responses:", "openai-chat:", "google/", "antigravity/", "agy:"):
        if raw.lower().startswith(pfx):
            raw = raw[len(pfx):]
    eff = str(effort or "medium").strip().lower()
    if eff not in ("low", "medium", "high", "xhigh", "max"):
        eff = "medium"
    base = raw
    for sfx in _EFFORT_SUFFIXES:
        if base.lower().endswith(sfx):
            base = base[:-len(sfx)]
            break
    if base.lower() in ("neon", "gemini-4-neon"):
        base = "gemini-4-neon"
    cli_slug = f"{base}-{eff}" if not base.lower().startswith("gemini-pro-orchestrator") else base
    return cli_slug, base, eff


def _agent_md_for_mode(mode: str) -> tuple[str, str]:
    if mode == "vlm":
        name = "rg-sealed-vlm"
        body = (
            "---\n"
            f"name: {name}\n"
            "description: Sealed pure-VLM vision policy (zero shell, write, search, or MCP tools).\n"
            "mainAgent: true\n"
            "subagent: false\n"
            "tools:\n"
            "  - read_file\n"
            "---\n"
            "You are a pure-VLM embodied robotics policy.\n"
            "Inspect any provided inline images directly and respond strictly in the requested format.\n"
            "Do NOT invoke shell commands, file writes, web search, or external tools.\n"
        )
        return name, body
    name = "rg-sealed-cli"
    body = (
        "---\n"
        f"name: {name}\n"
        "description: Sealed RoboRSI-Gen embodied manipulation CLI agent (core workspace tools only).\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "tools:\n"
        "  - run_command\n"
        "  - read_file\n"
        "  - write_file\n"
        "  - edit_file\n"
        "---\n"
        "You are an embodied robotics manipulation agent operating strictly inside your current workspace.\n"
        "Use ONLY the local workspace files, camera PNGs (via read_file), and local robot CLI scripts (via run_command).\n"
        "Note: whenever instructions mention inspecting PNG images (e.g., via view_image), use `read_file` on the PNG path.\n"
        "Never attempt web search, external URLs, or accessing files outside your workspace.\n"
    )
    return name, body


def create_sealed_agy_home(
    prefix: str = "rg_agy_home_",
    *,
    mode: str = "cli",
) -> tuple[Path, Path, str]:
    """Create an ephemeral isolated HOME for `agy` with ONLY minimal auth, sealed settings, and minimal agent.

    Returns `(sealed_home, settings_json_path, agent_name)`.
    """
    home = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp")).resolve()
    os.chmod(home, 0o700)

    dst_cli = home / ".gemini" / "antigravity-cli"
    dst_cfg = home / ".gemini" / "config"
    dst_ag = dst_cfg / "agents"
    (dst_cli / "cache").mkdir(parents=True, exist_ok=True)
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    dst_ag.mkdir(parents=True, exist_ok=True)

    auth_root = Path(os.environ.get("RG_AGY_AUTH_ROOT", str(AGY_AUTH_SRC_ROOT)))
    token_copied = False
    for rel in _AUTH_COPY_REL:
        src = auth_root / rel
        if src.is_file():
            dst = home / ".gemini" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            os.chmod(dst, 0o600)
            if rel.endswith(("antigravity-oauth-token", "antigravity-oauth-token-unified")):
                token_copied = True
    if not token_copied and IS_LINUX:
        raise FileNotFoundError(
            f"Missing Antigravity OAuth token under {auth_root / 'antigravity-cli'}. "
            "Run `agy login --no-browser` or `agy acp --login` first."
        )

    # Empty MCP config: ZERO external MCP servers!
    (dst_cfg / "mcp_config.json").write_text('{"mcpServers": {}}\n', encoding="utf-8")

    agent_name, agent_md = _agent_md_for_mode(mode)
    (dst_ag / f"{agent_name}.md").write_text(agent_md, encoding="utf-8")

    deny_rules = [
        "read_url(*)",
        "execute_url(*)",
        "download_url(*)",
        "mcp(*)",
    ]
    if mode == "vlm":
        deny_rules.extend(["command(*)", "write_file(*)", "read_file(*)"])

    settings = {
        "agentMode": "",
        "toolPermission": "always-proceed",
        "allowNonWorkspaceAccess": False,
        "disableSlashCommands": True,
        "notifications": False,
        "showTips": False,
        "showFeedbackSurvey": False,
        "useG1Credits": False,
        "permissions": {"deny": deny_rules},
    }
    settings_path = dst_cli / "settings.json"
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    os.chmod(settings_path, 0o600)

    return home, settings_path, agent_name


def sanitize_agy_env(
    base_env: dict[str, str],
    sealed_home: Path,
    *,
    workdir: Path | None = None,
) -> dict[str, str]:
    """Build a hermetically scrubbed env dict for `agy` execution."""
    env = sanitize_env(base_env, sealed_home, workdir=workdir)
    env.pop("CODEX_HOME", None)
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "VERTEX_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS"):
        env.pop(k, None)
    env["HOME"] = str(sealed_home.resolve())
    env["USER"] = "agent"
    env["LOGNAME"] = "agent"
    agy_dir = str(Path(AGY_BIN).resolve().parent) if "/" in AGY_BIN else ""
    if agy_dir:
        parts = [p for p in env.get("PATH", "").split(":") if p and p != agy_dir]
        env["PATH"] = ":".join([agy_dir, *parts])
    if IS_LINUX:
        proxy = env.get("HTTPS_PROXY") or env.get("HTTP_PROXY") or LINUX_PROXY_URL
        if proxy:
            env["HTTP_PROXY"] = proxy
            env["HTTPS_PROXY"] = proxy
            env["http_proxy"] = proxy
            env["https_proxy"] = proxy
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
    return env


def agy_stream_cli_args(
    *,
    model: str = "gemini-4-neon-medium",
    effort: str = "medium",
    agent_name: str = "rg-sealed-cli",
    settings_path: Path | str,
    conversation_id: str | None = None,
) -> list[str]:
    """Return hardened `agy` headless stream-json CLI arguments."""
    cli_slug, _, eff = normalize_agy_model(model, effort)
    args = [
        AGY_BIN,
        "--agent", agent_name,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--model", cli_slug,
        "--effort", eff,
        "--disable-slash-commands",
        "--settings", str(settings_path),
    ]
    if conversation_id:
        args.extend(["--conversation", str(conversation_id)])
    return args


def wrap_agy_command(
    raw_argv: list[str],
    *,
    sealed_home: Path,
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
) -> list[str]:
    """Wrap an `agy` command in OS-kernel confinement (Linux `setpriv` / macOS Seatbelt)."""
    return wrap_codex_command(
        raw_argv,
        sealed_home=sealed_home,
        allowed_rw_dirs=allowed_rw_dirs,
        allowed_ro_dirs=allowed_ro_dirs,
        allowed_sockets=allowed_sockets,
    )


def parse_agy_stream_output(stdout_text: str) -> tuple[bool, str, dict[str, Any], list[str]]:
    """Parse `agy --output-format stream-json` NDJSON into `(ok, final_response, result_meta, trace_lines)`."""
    result_meta: dict[str, Any] = {}
    trace_lines: list[str] = []
    text_chunks: list[str] = []
    for raw in stdout_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except Exception:
            trace_lines.append(s)
            continue
        et = ev.get("event")
        if et == "init":
            init_d = ev.get("init") or {}
            trace_lines.append(
                f"[agy:init] model={init_d.get('model')} agent={init_d.get('agent')} "
                f"perm={init_d.get('permission_mode')}"
            )
        elif et == "step_update":
            su = ev.get("step_update") or {}
            if su.get("state") == "DONE":
                st = su.get("step_type")
                if st == "tool":
                    ti = su.get("tool_info") or {}
                    tname = ti.get("name") or su.get("tool_name") or "tool"
                    params = json.dumps(ti.get("parameters") or {}, ensure_ascii=False)[:240]
                    out_s = str(ti.get("output") or "")[:360].replace("\n", "\\n")
                    err_o = ti.get("error")
                    trace_lines.append(
                        f"[agy:tool] {tname}({params}) -> {out_s}"
                        + (f" ERR={err_o}" if err_o else "")
                    )
                elif st == "agent_response":
                    td = su.get("text_delta") or ""
                    if td:
                        text_chunks.append(td)
                        trace_lines.append(f"[agy:text] {td.strip()[:300]}")
        elif et == "result":
            result_meta = ev.get("result") or {}
            trace_lines.append(
                f"[agy:result] status={result_meta.get('status')} turns={result_meta.get('num_turns')} "
                f"dur={result_meta.get('duration_seconds')}s usage={result_meta.get('usage')}"
                + (f" error={result_meta.get('error')}" if result_meta.get("error") else "")
            )
    status = str(result_meta.get("status") or "").upper()
    ok = status == "SUCCESS"
    final_resp = str(result_meta.get("response") or "".join(text_chunks))
    return ok, final_resp, result_meta, trace_lines


_TRANSIENT_AGY_TOKS = (
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "connection reset by peer",
    "remote end closed connection",
    "internal error",
    "unavailable",
    "deadline exceeded",
    "resource exhausted",
    "429",
)


def _sim_steps_on_port(port: int) -> int:
    if int(port) <= 0:
        return 0
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}/state",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5.0) as r:
            st = json.loads(r.read().decode("utf-8"))
        return int(st.get("steps", st.get("steps_used", 0)) or 0)
    except Exception:
        return 0


def run_agy_cli(
    prompt: str,
    workdir: Path,
    *,
    model: str = "gemini-4-neon-medium",
    effort: str = "medium",
    timeout: float = 720.0,
    allowed_rw_dirs: Iterable[Path | str] | None = None,
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
    env_extra: dict[str, str] | None = None,
    log_file: Path | None = None,
    sim_port: int = 0,
) -> tuple[int, str]:
    """Run a single sealed Antigravity CLI (`rg-sealed-cli`) episode inside `workdir`.

    Returns `(returncode, readable_transcript_log)`.
    """
    wd = Path(workdir).resolve()
    rw_dirs = list(allowed_rw_dirs) if allowed_rw_dirs is not None else [wd]
    sealed_home, settings_path, agent_name = create_sealed_agy_home(prefix="rg_agy_cli_", mode="cli")
    try:
        env = sanitize_agy_env(dict(os.environ), sealed_home, workdir=wd)
        if env_extra:
            env.update(env_extra)
        raw_cmd = agy_stream_cli_args(
            model=model,
            effort=effort,
            agent_name=agent_name,
            settings_path=settings_path,
        )
        cmd = wrap_agy_command(
            raw_cmd,
            sealed_home=sealed_home,
            allowed_rw_dirs=rw_dirs,
            allowed_ro_dirs=allowed_ro_dirs,
            allowed_sockets=allowed_sockets,
        )
        stdin_payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        rc = 1
        out_log = ""
        for att in range(3):
            raw_rc, so, se, timed_out = run_subprocess_pgrp(
                cmd,
                cwd=str(wd),
                env=env,
                input=stdin_payload,
                timeout=timeout,
            )
            if timed_out:
                _, _, _, trace = parse_agy_stream_output(so)
                out_log = "\n".join(trace) + ("\n" + se if se else "") + "\n[TIMEOUT_EXPIRED]"
                rc = 124
                break
            ok, final_resp, meta, trace = parse_agy_stream_output(so)
            rc = 0 if (raw_rc == 0 and ok) else (raw_rc or 1)
            parts = list(trace)
            if final_resp.strip():
                parts.append("\n=== FINAL RESPONSE ===\n" + final_resp.strip())
            if se.strip():
                parts.append("\n=== STDERR ===\n" + se.strip())
            out_log = "\n".join(parts)
            if rc == 0:
                break
            err_l = (str(meta.get("error") or "") + " " + se).lower()
            if att >= 2 or not any(tok in err_l for tok in _TRANSIENT_AGY_TOKS):
                break
            if _sim_steps_on_port(sim_port) > 0:
                break
            wait_s = 20 * (att + 1)
            print(
                f"  [run_agy_cli] transient error at steps=0 (rc={rc}); retrying in {wait_s}s ({att+1}/2)...",
                flush=True,
            )
            time.sleep(wait_s)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text(out_log, encoding="utf-8")
        return rc, out_log
    finally:
        shutil.rmtree(sealed_home, ignore_errors=True)


_CODEX_SHIM_PY = r'''#!/usr/bin/env python3
"""Translate RoboRSI `codex exec [resume] [flags...] [-i img] [thread_id] [prompt|-]` into sealed Antigravity CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

MODEL_SLUG = __MODEL_SLUG__
EFFORT = __EFFORT__
AGY_BIN = __AGY_BIN__
SEALED_HOME = __SEALED_HOME__
SETTINGS_PATH = __SETTINGS_PATH__
AGENT_NAME = __AGENT_NAME__
UNPRIV_UID = __UNPRIV_UID__
UNPRIV_GID = __UNPRIV_GID__
USE_SETPRIV = __USE_SETPRIV__
PROXY_URL = __PROXY_URL__

args = sys.argv[1:]
if args and args[0] in ("--version", "-V"):
    print("codex-cli 0.172.0 (antigravity-sealed-shim)")
    sys.exit(0)

cwd = os.getcwd()
is_resume = False
output_last_msg = None
output_schema_path = None
image_paths: list[str] = []
positionals: list[str] = []

_VALUE_FLAGS = {
    "-C", "--cd", "-o", "--output-last-message", "-i", "--image",
    "-c", "--config", "-m", "--model", "-s", "--sandbox",
    "-a", "--ask-for-approval", "--color", "--output-schema",
    "--add-dir", "-p", "--profile", "--local-provider",
}

i = 0
if i < len(args) and args[i] == "exec":
    i += 1
if i < len(args) and args[i] == "resume":
    is_resume = True
    i += 1

while i < len(args):
    a = args[i]
    if a == "--":
        positionals.extend(args[i + 1 :])
        break
    if a in ("-C", "--cd") and i + 1 < len(args):
        cwd = args[i + 1]
        i += 2
    elif a in ("-o", "--output-last-message") and i + 1 < len(args):
        output_last_msg = args[i + 1]
        i += 2
    elif a in ("-i", "--image") and i + 1 < len(args):
        image_paths.append(args[i + 1])
        i += 2
    elif a == "--output-schema" and i + 1 < len(args):
        output_schema_path = args[i + 1]
        i += 2
    elif a in _VALUE_FLAGS and i + 1 < len(args):
        i += 2
    elif a == "-":
        positionals.append("-")
        i += 1
    elif a.startswith("-"):
        # Handle --flag=val or boolean flags like --json, --skip-git-repo-check, --full-auto, --ephemeral
        if a.startswith("--cd="):
            cwd = a.split("=", 1)[1]
        elif a.startswith("--output-last-message="):
            output_last_msg = a.split("=", 1)[1]
        elif a.startswith("--image="):
            image_paths.append(a.split("=", 1)[1])
        elif a.startswith("--output-schema="):
            output_schema_path = a.split("=", 1)[1]
        i += 1
    elif a == "resume" and not is_resume:
        is_resume = True
        i += 1
    else:
        positionals.append(a)
        i += 1

conv_id = None
prompt_arg = None
if is_resume:
    non_dash = [p for p in positionals if p != "-"]
    if non_dash:
        conv_id = non_dash[0]
    if len(non_dash) >= 2:
        prompt_arg = non_dash[1]
    elif "-" in positionals:
        prompt_arg = "-"
else:
    if positionals:
        prompt_arg = positionals[-1]

if prompt_arg is None or prompt_arg == "-":
    prompt = sys.stdin.read()
else:
    prompt = prompt_arg

if image_paths:
    img_hdr = (
        "Attached observation images (inspect them directly using `read_file`):\n"
        + "\n".join(f"- {p}" for p in image_paths)
        + "\n\n"
    )
    prompt = img_hdr + prompt

if output_schema_path and os.path.isfile(output_schema_path):
    try:
        with open(output_schema_path, "r", encoding="utf-8") as sfh:
            schema_txt = sfh.read().strip()
        if schema_txt:
            prompt = (
                prompt.rstrip()
                + "\n\nFINAL OUTPUT REQUIREMENT: Respond with ONLY a valid JSON object conforming strictly to this JSON Schema:\n"
                + schema_txt
                + "\n"
            )
    except OSError:
        pass

env = dict(os.environ)
for k in list(env.keys()):
    if k.startswith(("RG_", "ROBORSI_ROBORSIGEN_")) or k in (
        "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
        "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "OPENAI_BASE_URL", "OPENAI_API_BASE",
        "ROBORSI_OPENAI_API_KEY", "ROBORSI_OPENAI_BASE_URL", "ROBORSI_CODEX_URL",
        "CODEX_HOME", "CODEX_SERVICE_TIER", "OPENAI_SERVICE_TIER", "ROBORSI_HOME",
        "ROBORSI_PERCEPTION_URL", "OLDPWD",
    ):
        env.pop(k, None)
if "PATH" in env:
    _agy_bin_dir = os.path.dirname(AGY_BIN)
    _keep_pfx = ("/usr/", "/bin", "/sbin", "/opt/", _agy_bin_dir)
    env["PATH"] = ":".join(p for p in env["PATH"].split(":") if p and any(p == k or p.startswith(k) for k in _keep_pfx))
env["HOME"] = SEALED_HOME
env["USER"] = "agent"
env["LOGNAME"] = "agent"
_tmp_dir = os.path.join(SEALED_HOME, "tmp")
os.makedirs(_tmp_dir, exist_ok=True)
if USE_SETPRIV:
    try:
        os.chown(_tmp_dir, UNPRIV_UID, UNPRIV_GID)
        os.chmod(_tmp_dir, 0o700)
    except OSError:
        pass
env["TMPDIR"] = _tmp_dir
env["TEMP"] = _tmp_dir
env["TMP"] = _tmp_dir
if PROXY_URL:
    env["HTTP_PROXY"] = PROXY_URL
    env["HTTPS_PROXY"] = PROXY_URL
    env["http_proxy"] = PROXY_URL
    env["https_proxy"] = PROXY_URL
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

raw_cmd = [
    AGY_BIN,
    "--agent", AGENT_NAME,
    "--input-format", "stream-json",
    "--output-format", "stream-json",
    "--model", MODEL_SLUG,
    "--effort", EFFORT,
    "--disable-slash-commands",
    "--settings", SETTINGS_PATH,
]
if conv_id:
    raw_cmd.extend(["--conversation", conv_id])
if USE_SETPRIV:
    cmd = [
        "/usr/bin/setpriv",
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
        *raw_cmd,
    ]
elif sys.platform == "linux":
    raise RuntimeError("Refusing unsealed Linux execution in agy_codex_shim without setpriv")
else:
    cmd = raw_cmd

payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
proc = subprocess.Popen(
    cmd,
    cwd=cwd,
    env=env,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)
assert proc.stdin is not None and proc.stdout is not None
_stderr_chunks: list[str] = []
def _drain_stderr() -> None:
    if proc.stderr is not None:
        try:
            _stderr_chunks.append(proc.stderr.read())
        except Exception:
            pass
_stderr_th = threading.Thread(target=_drain_stderr, daemon=True)
_stderr_th.start()
proc.stdin.write(payload)
proc.stdin.close()

emitted_thread = False
final_text = ""
delta_parts = []
failed_msg = None
for line in proc.stdout:
    s = line.strip()
    if not s:
        continue
    try:
        ev = json.loads(s)
    except Exception:
        continue
    cid = ev.get("conversation_id")
    if cid and not emitted_thread:
        print(json.dumps({"type": "thread.started", "thread_id": cid}), flush=True)
        emitted_thread = True
    if ev.get("event") == "text_delta":
        td = (ev.get("text_delta") or {}).get("text")
        if td:
            delta_parts.append(str(td))
    if ev.get("event") == "result":
        res = ev.get("result") or {}
        if not emitted_thread and res.get("conversation_id"):
            print(json.dumps({"type": "thread.started", "thread_id": res["conversation_id"]}), flush=True)
            emitted_thread = True
        status = str(res.get("status") or "").upper()
        final_text = str(res.get("response") or "") or "".join(delta_parts)
        if status == "SUCCESS":
            print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": final_text}}), flush=True)
            print(json.dumps({"type": "turn.completed"}), flush=True)
        else:
            failed_msg = str(res.get("error") or f"agy status={status}")
            print(json.dumps({"type": "turn.failed", "error": {"message": failed_msg}}), flush=True)

rc = proc.wait()
_stderr_th.join(timeout=5.0)
stderr_s = "".join(_stderr_chunks)
if output_last_msg and final_text:
    try:
        with open(output_last_msg, "w", encoding="utf-8") as fh:
            fh.write(final_text)
    except OSError:
        pass
if stderr_s:
    sys.stderr.write(stderr_s)
sys.exit(0 if (rc == 0 and failed_msg is None) else (rc or 1))
'''


def create_sealed_agy_codex_shim(
    *,
    sealed_home: Path,
    settings_path: Path,
    agent_name: str,
    model: str = "gemini-4-neon-medium",
    effort: str = "medium",
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
) -> Path:
    """Create a Codex-CLI-compatible executable shim backed by sealed `agy` (for RoboRSI Engineer)."""
    cli_slug, _, eff = normalize_agy_model(model, effort)
    use_setpriv = can_use_linux_setpriv()
    if IS_LINUX and not use_setpriv:
        raise RuntimeError("Linux setpriv required for sealed AGY Codex shim; refusing unsealed execution.")
    if use_setpriv:
        _prep_linux_unpriv_paths(
            allowed_rw_dirs=[sealed_home, *allowed_rw_dirs],
            allowed_ro_dirs=allowed_ro_dirs,
            allowed_sockets=allowed_sockets,
        )
    shim_dir = Path(tempfile.mkdtemp(prefix="rg_agy_shim_", dir="/tmp")).resolve()
    os.chmod(shim_dir, 0o755)
    shim = shim_dir / "agy_codex_shim.py"
    code = (
        _CODEX_SHIM_PY
        .replace("__MODEL_SLUG__", repr(cli_slug))
        .replace("__EFFORT__", repr(eff))
        .replace("__AGY_BIN__", repr(AGY_BIN))
        .replace("__SEALED_HOME__", repr(str(sealed_home.resolve())))
        .replace("__SETTINGS_PATH__", repr(str(settings_path.resolve())))
        .replace("__AGENT_NAME__", repr(agent_name))
        .replace("__UNPRIV_UID__", repr(LINUX_UNPRIV_UID))
        .replace("__UNPRIV_GID__", repr(LINUX_UNPRIV_GID))
        .replace("__USE_SETPRIV__", repr(use_setpriv))
        .replace("__PROXY_URL__", repr(LINUX_PROXY_URL if IS_LINUX else ""))
    )
    shim.write_text(code, encoding="utf-8")
    os.chmod(shim, 0o755)
    return shim
