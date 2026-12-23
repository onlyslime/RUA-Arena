"""Hermetic Anti-Cheat & OS-Kernel Seatbelt Codex Seal for RoboRSI-Gen v4.0+.

Prevents ALL forms of simulation hacking, source reading, and unintended Codex privileges:
  1. Ephemeral per-run CODEX_HOME (zero cross-task/cross-episode memories or session leak).
  2. Minimal config.toml keeping ONLY core execution (`shell_tool`, `view_image`) +
     context/request compaction (`compaction_image_budget`, `enable_request_compression`).
     Strictly disables web_search, apps, browser_use, computer_use, plugins, skill_search,
     image_generation, multi_agent, fast_mode, ultrafast_mode, hooks, goals, memories, and MCP.
  3. Environment scrubbing: removes every reference to the benchmark repo (`evobench`)
     from PATH/PYTHONPATH/VIRTUAL_ENV/PWD and strips RG_HOST_SECRET / service_tier overrides.
  4. OS-kernel macOS Seatbelt (`sandbox-exec`) confinement:
     - PHYSICALLY BLOCKS reading the entire `evobench` repository, real `~/.codex`, and
       other `/tmp` / `/var/tmp` files outside the episode's own isolated workspace,
       sealed CODEX_HOME, and declared RPC socket/memory directories.
     - PHYSICALLY BLOCKS writing anywhere under `/Users`, `/tmp`, or `/var/tmp` outside
       the explicitly authorized episode workspace & sealed CODEX_HOME.
     - Passes `--sandbox danger-full-access` to Codex ONLY inside our stricter outer
       kernel Seatbelt profile (because macOS forbids nested `sandbox_apply`).
"""
from __future__ import annotations

import os
import platform
import shlex
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

EVOBENCH = Path(__file__).resolve().parents[2].resolve()
DEFAULT_AUTH = Path.home() / ".codex" / "auth.json"
FALLBACK_AUTH = Path(os.environ.get("RUA_CODEX_AUTH", str(DEFAULT_AUTH)))
IS_LINUX = platform.system() == "Linux"
_DEFAULT_CODEX = shutil.which("codex") or "/usr/local/bin/codex"
NODE_DIR = os.environ.get("RUA_NODE_DIR", os.environ.get("RG_NODE_DIR", str(Path(_DEFAULT_CODEX).parent)))
CODEX_BIN = os.environ.get("RUA_CODEX_BIN", shutil.which("codex") or f"{NODE_DIR}/codex")
_PER_PROC_UID = 61000 + (os.getpid() % 4000)
LINUX_UNPRIV_UID = int(os.environ.get("RG_UNPRIV_UID", str(_PER_PROC_UID)))
LINUX_UNPRIV_GID = int(os.environ.get("RG_UNPRIV_GID", str(LINUX_UNPRIV_UID)))
LINUX_PROXY_URL = os.environ.get("RUA_PROXY_URL", os.environ.get("RG_LINUX_PROXY", os.environ.get("HTTPS_PROXY", "")))

# Strict minimal Codex config: ONLY context/request compaction + core shell/image viewing.
# Zero deprecation warnings under Codex 0.166+.
SEALED_CONFIG_TOML = """\
model_provider = "openai"
model = "gpt-6.2-sol"
model_reasoning_effort = "medium"
forced_login_method = "chatgpt"
web_search = "disabled"
project_doc_max_bytes = 0
check_for_update_on_startup = false
suppress_unstable_features_warning = true

[features]
apps = false
browser_use = false
browser_use_external = false
browser_use_full_cdp_access = false
in_app_browser = false
computer_use = false
plugins = false
remote_plugin = false
plugin_discovery_prefetch = false
plugin_sharing = false
skill_search = false
skill_mcp_dependency_install = false
tool_suggest = false
tool_call_mcp_elicitation = false
image_generation = false
multi_agent = false
fast_mode = false
ultrafast_mode = false
hooks = false
goals = false
in_app_local_automation = false
memories = false
compaction_image_budget = true
enable_request_compression = true
shell_tool = true
view_image = true
"""

SEALED_FEATURE_OVERRIDES: tuple[str, ...] = (
    'web_search="disabled"',
    "project_doc_max_bytes=0",
    "check_for_update_on_startup=false",
    "features.apps=false",
    "features.browser_use=false",
    "features.browser_use_external=false",
    "features.browser_use_full_cdp_access=false",
    "features.in_app_browser=false",
    "features.computer_use=false",
    "features.plugins=false",
    "features.remote_plugin=false",
    "features.plugin_discovery_prefetch=false",
    "features.plugin_sharing=false",
    "features.skill_search=false",
    "features.skill_mcp_dependency_install=false",
    "features.tool_suggest=false",
    "features.tool_call_mcp_elicitation=false",
    "features.image_generation=false",
    "features.multi_agent=false",
    "features.fast_mode=false",
    "features.ultrafast_mode=false",
    "features.hooks=false",
    "features.goals=false",
    "features.in_app_local_automation=false",
    "features.memories=false",
    "features.compaction_image_budget=true",
    "features.enable_request_compression=true",
)


def find_auth_json() -> Path:
    override = os.environ.get("RG_CODEX_AUTH_PATH", "").strip()
    if override:
        op = Path(override).expanduser()
        if not op.is_file():
            raise FileNotFoundError(f"RG_CODEX_AUTH_PATH does not exist: {op}")
        return op.resolve()
    order = (FALLBACK_AUTH, DEFAULT_AUTH) if IS_LINUX else (DEFAULT_AUTH, FALLBACK_AUTH)
    for p in order:
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError("Could not locate Codex auth.json in ~/.codex/auth.json or $RUA_CODEX_AUTH")


def create_sealed_codex_home(prefix: str = "rg_codex_home_") -> Path:
    """Create a brand-new, clean, isolated CODEX_HOME directory with only auth.json + sealed config."""
    home = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp")).resolve()
    auth_src = find_auth_json()
    shutil.copy2(auth_src, home / "auth.json")
    os.chmod(home / "auth.json", 0o600)
    mc = Path(os.environ.get("RUA_CODEX_MODELS_CACHE", str(DEFAULT_AUTH.parent / "models_cache.json")))
    if mc.is_file():
        shutil.copy2(mc, home / "models_cache.json")
    (home / "config.toml").write_text(SEALED_CONFIG_TOML, encoding="utf-8")
    return home


def sealed_codex_args(
    *,
    model: str = "gpt-6.2-sol",
    effort: str = "medium",
    sandbox: str = "danger-full-access",
) -> list[str]:
    """Return hardened `codex exec` flags: minimal features + compaction only, zero search/plugins/fast."""
    args = [
        "--sandbox", sandbox,
        "--skip-git-repo-check",
        "-c", f'model="{model}"',
        "-c", f'model_reasoning_effort="{effort}"',
    ]
    for ov in SEALED_FEATURE_OVERRIDES:
        args.extend(["-c", ov])
    return args


def _scrub_path_var(val: str) -> str:
    ev_str = str(EVOBENCH)
    parts = [p for p in val.split(":") if p and ev_str not in p and "evobench" not in p.lower()]
    return ":".join(parts)


def sanitize_env(base_env: dict[str, str], sealed_home: Path, *, workdir: Path | None = None) -> dict[str, str]:
    """Return a clean env dict pointing CODEX_HOME to sealed_home and scrubbing ALL benchmark paths/secrets."""
    env = dict(base_env)
    env["CODEX_HOME"] = str(sealed_home.resolve())
    for k in (
        "CODEX_SERVICE_TIER",
        "OPENAI_SERVICE_TIER",
        "CODEX_ENABLE_WEB_SEARCH",
        "RG_HOST_SECRET",
        "RG_CODEX_AUTH_PATH",
        "RG_HOST_RESULT_PATH",
        "RG_LAYOUT_HASH",
        "RG_RPENT_VARIANT",
        "RG_RPENT_SCENE",
        "RG_RPENT_SEED",
        "ROBORSI_ROBORSIGEN_HOST_SECRET",
        "ROBORSI_ROBORSIGEN_TASK_ID",
        "ROBORSI_ROBORSIGEN_CHECK_OUT",
        "ROBORSI_ROBORSIGEN_RESET_OUT",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "OLDPWD",
    ):
        env.pop(k, None)
    clean_path = _scrub_path_var(env.get("PATH", ""))
    base_bins = [NODE_DIR, "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    merged = []
    for seg in [*base_bins, *clean_path.split(":")]:
        if seg and seg not in merged:
            merged.append(seg)
    env["PATH"] = ":".join(merged)
    if workdir is not None:
        env["PWD"] = str(workdir.resolve())
        env["TMPDIR"] = str(workdir.resolve())
        env["TMPPREFIX"] = str((workdir / ".zsh_tmp").resolve())
        env["PYTHONPYCACHEPREFIX"] = str((workdir / ".pycache").resolve())
    else:
        env["TMPDIR"] = str(sealed_home.resolve())
        env["TMPPREFIX"] = str((sealed_home / ".zsh_tmp").resolve())
        env["PYTHONPYCACHEPREFIX"] = str((sealed_home / ".pycache").resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Scrub any stray env var whose value leaks the benchmark repo path
    ev_str = str(EVOBENCH)
    for k in list(env.keys()):
        if k.startswith("ROBORSI_ROBORSIGEN_") or ev_str in str(env.get(k, "")):
            env.pop(k, None)
    if IS_LINUX:
        proxy = env.get("HTTPS_PROXY") or env.get("HTTP_PROXY") or LINUX_PROXY_URL
        if proxy:
            env["HTTP_PROXY"] = proxy
            env["HTTPS_PROXY"] = proxy
            env["http_proxy"] = proxy
            env["https_proxy"] = proxy
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
    for _k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
        env.pop(_k, None)
    return env


def _sb_escape(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def _both_tmp_variants(path: Path | str) -> list[str]:
    """On macOS /tmp -> /private/tmp; emit both resolved and /tmp aliases so Seatbelt always matches."""
    raw = str(path)
    res = str(Path(path).resolve())
    out = []
    for cand in (raw, res):
        if cand and cand not in out:
            out.append(cand)
        if cand.startswith("/private/tmp/"):
            alt = "/tmp/" + cand[len("/private/tmp/"):]
            if alt not in out:
                out.append(alt)
        elif cand.startswith("/tmp/"):
            alt = "/private/tmp/" + cand[len("/tmp/"):]
            if alt not in out:
                out.append(alt)
    return out


def build_seatbelt_profile(
    *,
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
) -> str:
    """Build a strict macOS Seatbelt (.sb) profile enforcing kernel-level anti-hacking isolation.

    Guarantees:
      - DENIES reading the entire `evobench` repo, `~/.codex`, and all sibling `/tmp` & `/var/tmp` files.
      - DENIES writing anywhere under `/Users`, `/tmp`, or `/var/tmp` except `allowed_rw_dirs`.
      - ALLOWS reading ONLY `allowed_rw_dirs`, `allowed_ro_dirs`, `allowed_sockets`, and system libs/node.
    """
    real_codex = (Path.home() / ".codex").resolve()
    real_gemini = (Path.home() / ".gemini").resolve()
    deny_read_paths = [
        str(EVOBENCH),
        str(EVOBENCH.parent),  # blocks climbing into sibling workspace folders
        str(real_codex),
        str(real_gemini),
        "/tmp",
        "/private/tmp",
        "/var/tmp",
        "/private/var/tmp",
    ]
    # Note: do NOT block EVOBENCH.parent if it would also block system or user runtime binaries.
    allow_read_subpaths: list[str] = []
    for d in (*allowed_rw_dirs, *allowed_ro_dirs):
        for v in _both_tmp_variants(d):
            if v not in allow_read_subpaths:
                allow_read_subpaths.append(v)
    allow_meta_literals = ["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"]
    # Allow stat/realpath traversal along ancestor dirs of explicitly authorized rw/ro dirs (never readdir/read-data!)
    for d in (*allowed_rw_dirs, *allowed_ro_dirs):
        for v in _both_tmp_variants(d):
            cur = Path(v)
            for anc in (cur, *cur.parents):
                s_anc = str(anc)
                if s_anc and s_anc != "/" and s_anc not in allow_meta_literals:
                    allow_meta_literals.append(s_anc)
    allow_socket_literals: list[str] = []
    for s in allowed_sockets:
        for v in _both_tmp_variants(s):
            if v not in allow_socket_literals:
                allow_socket_literals.append(v)

    allow_write_subpaths: list[str] = []
    for d in allowed_rw_dirs:
        for v in _both_tmp_variants(d):
            if v not in allow_write_subpaths:
                allow_write_subpaths.append(v)
    allow_write_literals: list[str] = []
    for s in allowed_sockets:
        for v in _both_tmp_variants(s):
            if v not in allow_write_literals:
                allow_write_literals.append(v)

    lines = [
        "(version 1)",
        "(allow default)",
        ";; Kernel-enforced anti-cheat: deny reading benchmark source, real ~/.codex, and other /tmp files",
        "(deny file-read*",
    ]
    for p in deny_read_paths:
        lines.append(f'    (subpath "{_sb_escape(p)}")')
    lines.append(")")
    lines.append(";; Allow stat/realpath on /tmp & /var/tmp ONLY (still blocks ls / readdir on /tmp!)")
    lines.append("(allow file-read-metadata")
    for p in allow_meta_literals:
        lines.append(f'    (literal "{_sb_escape(p)}")')
    lines.append(")")
    lines.append("(allow file-read*")
    for p in allow_socket_literals:
        lines.append(f'    (literal "{_sb_escape(p)}")')
    for p in allow_read_subpaths:
        lines.append(f'    (subpath "{_sb_escape(p)}")')
    lines.append(")")

    lines.append(";; Kernel-enforced write containment: allow writes ONLY in authorized episode workspace & CODEX_HOME")
    lines.append("(deny file-write*")
    for p in ("/Users", "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"):
        lines.append(f'    (subpath "{p}")')
    lines.append(")")
    if allow_write_subpaths or allow_write_literals:
        lines.append("(allow file-write*")
        for p in allow_write_literals:
            lines.append(f'    (literal "{_sb_escape(p)}")')
        for p in allow_write_subpaths:
            lines.append(f'    (subpath "{_sb_escape(p)}")')
        lines.append(")")
    return "\n".join(lines) + "\n"


def can_use_seatbelt() -> bool:
    return platform.system() == "Darwin" and shutil.which("sandbox-exec") is not None


def can_use_linux_setpriv() -> bool:
    return IS_LINUX and os.geteuid() == 0 and shutil.which("setpriv") is not None


def has_live_uid_procs(uid: int) -> bool:
    """Return True if any live Linux process currently has real/effective/saved UID == uid."""
    if not IS_LINUX or int(uid) < 60000:
        return False
    target = int(uid)
    try:
        for ent in os.scandir("/proc"):
            if not ent.name.isdigit():
                continue
            try:
                for ln in Path(f"/proc/{ent.name}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("Uid:"):
                        if target in (int(x) for x in ln.split()[1:4]):
                            return True
                        break
            except Exception:
                continue
    except OSError:
        return True
    return False


def cleanup_unpriv_tmp(uid: int | None = None) -> int:
    """Remove top-level /tmp scratch entries owned by an unprivileged agent UID (>= 60000).

    Refuses to scrub if any live process still runs under target_uid (fail-safe against sibling lanes).
    """
    if not IS_LINUX or os.geteuid() != 0:
        return 0
    target_uid = LINUX_UNPRIV_UID if uid is None else int(uid)
    if target_uid < 60000 or has_live_uid_procs(target_uid):
        return 0
    removed = 0
    try:
        entries = list(os.scandir("/tmp"))
    except OSError:
        return 0
    for ent in entries:
        try:
            st = ent.stat(follow_symlinks=False)
        except OSError:
            continue
        if st.st_uid != target_uid:
            continue
        try:
            if ent.is_symlink() or not ent.is_dir(follow_symlinks=False):
                os.unlink(ent.path)
            else:
                shutil.rmtree(ent.path, ignore_errors=True)
            removed += 1
        except OSError:
            pass
    return removed


def run_subprocess_pgrp(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    input: str | None = None,
    timeout: float | None = None,
) -> tuple[int, str, str, bool]:
    """Run a command in its own POSIX session and SIGKILL the entire process group on timeout/cancel.

    Returns `(returncode, stdout, stderr, timed_out)`. Prevents orphaned `agy`/`codex` grandchildren
    from surviving timeouts, burning API quota, or holding open `/tmp/rg_*` dirs.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        return proc.returncode, (out or ""), (err or ""), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            out, err = proc.communicate(timeout=15)
        except Exception:
            out, err = "", ""
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        return 124, (out or ""), (err or ""), True
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise


def _prep_linux_unpriv_paths(
    *,
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
) -> None:
    """Grant UID 65534 (nobody) access ONLY to explicitly authorized episode paths while benchmark dirs stay 0700 root."""
    for d in allowed_rw_dirs:
        p = Path(d)
        if not p.exists():
            continue
        if str(p.resolve()).startswith("/tmp/"):
            try:
                os.chmod(p, 0o700)
            except OSError:
                pass
        for root, dirs, files in os.walk(p, topdown=True, followlinks=False):
            os.chown(root, LINUX_UNPRIV_UID, LINUX_UNPRIV_GID)
            for fn in files:
                fp = os.path.join(root, fn)
                if not os.path.islink(fp):
                    try:
                        os.chown(fp, LINUX_UNPRIV_UID, LINUX_UNPRIV_GID)
                    except OSError:
                        pass
            for dn in dirs:
                dp = os.path.join(root, dn)
                if not os.path.islink(dp):
                    try:
                        os.chown(dp, LINUX_UNPRIV_UID, LINUX_UNPRIV_GID)
                    except OSError:
                        pass
    for d in allowed_ro_dirs:
        p = Path(d)
        if p.exists():
            try:
                if str(p.resolve()).startswith("/tmp/"):
                    os.chown(p, 0, LINUX_UNPRIV_GID)
                    os.chmod(p, 0o550)
                    for r_, ds_, fs_ in os.walk(p, followlinks=False):
                        for d_ in ds_:
                            dp_ = os.path.join(r_, d_)
                            if not os.path.islink(dp_):
                                os.chown(dp_, 0, LINUX_UNPRIV_GID)
                                os.chmod(dp_, 0o550)
                        for f_ in fs_:
                            fp_ = os.path.join(r_, f_)
                            if not os.path.islink(fp_):
                                os.chown(fp_, 0, LINUX_UNPRIV_GID)
                                os.chmod(fp_, 0o440)
                else:
                    os.chmod(p, p.stat().st_mode | 0o555)
            except OSError:
                pass
    for s in allowed_sockets:
        sp = Path(s)
        if sp.exists():
            try:
                os.chmod(sp.parent, sp.parent.stat().st_mode | 0o111)
                os.chown(sp, LINUX_UNPRIV_UID, LINUX_UNPRIV_GID)
                os.chmod(sp, 0o600)
            except OSError:
                pass


def safe_copy_back(src_dir: Path, dst_dir: Path, *, skip_names: Iterable[str] = ()) -> None:
    """Copy ONLY regular files & real directories from an untrusted agent dir back to host dst_dir.

    Strictly rejects symlinks (on BOTH source and destination paths, including source root & destination
    ancestors), FIFOs, sockets, and device nodes to prevent symlink-escape exfiltration or host overwrite.
    """
    skip = set(skip_names)
    src_p = Path(src_dir)
    dst_p = Path(dst_dir)
    if src_p.is_symlink() or not src_p.is_dir():
        raise RuntimeError(f"Refusing safe_copy_back from symlink/non-directory source: {src_p}")
    if dst_p.is_symlink():
        raise RuntimeError(f"Refusing safe_copy_back into symlink destination: {dst_p}")
    # Check all ancestors of dst_p (exempting ONLY genuine macOS root system links /tmp->/private/tmp, /var->/private/var, /etc->/private/etc)
    _SYS_LINKS = {Path("/tmp"): "/private/tmp", Path("/var"): "/private/var", Path("/etc"): "/private/etc"}
    for anc in dst_p.parents:
        if anc == anc.parent:
            continue
        if anc in _SYS_LINKS and os.path.realpath(anc) == _SYS_LINKS[anc]:
            continue
        if anc.is_symlink():
            raise RuntimeError(f"Refusing safe_copy_back into symlink destination/ancestor: {anc}")
    dst_p.mkdir(parents=True, exist_ok=True)
    import stat as _stat_cb
    _O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
    _O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
    _O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
    _MAX_COPY_BYTES = 100 * 1024 * 1024

    def _copy_tree_fd(src_fd: int, dst_fd: int, is_top: bool) -> None:
        try:
            names = os.listdir(src_fd)
        except OSError:
            return
        for name in names:
            if is_top and name in skip:
                continue
            if name in (".", "..") or "/" in name:
                continue
            try:
                lst = os.lstat(name, dir_fd=src_fd)
            except OSError:
                continue
            if _stat_cb.S_ISLNK(lst.st_mode):
                continue
            if _stat_cb.S_ISDIR(lst.st_mode):
                try:
                    sub_src = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=src_fd)
                except OSError:
                    continue
                try:
                    try:
                        os.mkdir(name, 0o700, dir_fd=dst_fd)
                    except FileExistsError:
                        pass
                    try:
                        sub_dst = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=dst_fd)
                    except OSError:
                        continue
                    try:
                        _copy_tree_fd(sub_src, sub_dst, False)
                    finally:
                        os.close(sub_dst)
                finally:
                    os.close(sub_src)
            elif _stat_cb.S_ISREG(lst.st_mode):
                try:
                    sfd = os.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=src_fd)
                except OSError:
                    continue
                try:
                    st = os.fstat(sfd)
                    if not _stat_cb.S_ISREG(st.st_mode) or st.st_size > _MAX_COPY_BYTES:
                        continue
                    try:
                        os.unlink(name, dir_fd=dst_fd)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        continue
                    try:
                        dfd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o600, dir_fd=dst_fd)
                    except OSError:
                        continue
                    try:
                        remaining = st.st_size
                        while remaining > 0:
                            chunk = os.read(sfd, min(65536, remaining))
                            if not chunk:
                                break
                            mv = memoryview(chunk)
                            while mv:
                                written = os.write(dfd, mv)
                                if written <= 0:
                                    raise OSError("short write in safe_copy_back")
                                mv = mv[written:]
                            remaining -= len(chunk)
                    finally:
                        os.close(dfd)
                finally:
                    os.close(sfd)

    try:
        top_src = os.open(str(src_p), os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
    except OSError:
        return
    try:
        top_dst = os.open(str(dst_p), os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
    except OSError:
        os.close(top_src)
        return
    try:
        _copy_tree_fd(top_src, top_dst, True)
    finally:
        os.close(top_dst)
        os.close(top_src)


def wrap_codex_command(
    codex_argv: list[str],
    *,
    sealed_home: Path,
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
) -> list[str]:
    """Wrap a `codex exec ...` command in kernel confinement (macOS Seatbelt OR Linux setpriv UID 65534).

    FAILS CLOSED if neither kernel sandbox is available — never silently degrades to full-access.
    """
    if can_use_linux_setpriv():
        _prep_linux_unpriv_paths(
            allowed_rw_dirs=[sealed_home, *allowed_rw_dirs],
            allowed_ro_dirs=allowed_ro_dirs,
            allowed_sockets=allowed_sockets,
        )
        adjusted = list(codex_argv)
        for i in range(len(adjusted) - 1):
            if adjusted[i] == "--sandbox":
                adjusted[i + 1] = "danger-full-access"
        return [
            "setpriv",
            f"--reuid={LINUX_UNPRIV_UID}",
            f"--regid={LINUX_UNPRIV_GID}",
            "--clear-groups",
            "--no-new-privs",
            *adjusted,
        ]
    if not can_use_seatbelt():
        raise RuntimeError("macOS Seatbelt (sandbox-exec) or Linux setpriv (root->nobody) is required for hermetic Codex isolation; refusing unsealed execution.")
    profile = build_seatbelt_profile(
        allowed_rw_dirs=[sealed_home, *allowed_rw_dirs],
        allowed_ro_dirs=allowed_ro_dirs,
        allowed_sockets=allowed_sockets,
    )
    sb_path = sealed_home / "seatbelt.sb"
    sb_path.write_text(profile, encoding="utf-8")
    adjusted = list(codex_argv)
    for i in range(len(adjusted) - 1):
        if adjusted[i] == "--sandbox":
            adjusted[i + 1] = "danger-full-access"
    return ["sandbox-exec", "-f", str(sb_path), *adjusted]


def create_sandboxed_codex_shim(
    *,
    sealed_home: Path,
    allowed_rw_dirs: Iterable[Path | str],
    allowed_ro_dirs: Iterable[Path | str] = (),
    allowed_sockets: Iterable[Path | str] = (),
    real_codex_bin: str = CODEX_BIN,
) -> Path:
    """Create an executable shim for SDK callers (e.g. RPent `CODEX_BIN`) wrapped in kernel confinement (fail-closed)."""
    # Store executable shim in a root-owned 0755 dir OUTSIDE agent-writable sealed_home!
    shim_dir = Path(tempfile.mkdtemp(prefix="rg_codex_shim_", dir="/tmp"))
    os.chmod(shim_dir, 0o755)
    shim = shim_dir / "codex_sealed_shim.sh"
    unset_cmd = (
        "unset RG_HOST_SECRET RG_HOST_RESULT_PATH RG_LAYOUT_HASH RG_RPENT_VARIANT RG_RPENT_SCENE RG_RPENT_SEED ROBORSI_ROBORSIGEN_HOST_SECRET ROBORSI_ROBORSIGEN_TASK_ID "
        "ROBORSI_ROBORSIGEN_CHECK_OUT ROBORSI_ROBORSIGEN_RESET_OUT ROBORSI_ROBORSIGEN_SEED "
        "ROBORSI_ROBORSIGEN_SCENE ROBORSI_ROBORSIGEN_VARIANT ROBORSI_ROBORSIGEN_TASK "
        "ROBORSI_ROBORSIGEN_CHECK_JSON ROBORSI_ROBORSIGEN_RESET_OK_JSON ROBORSI_ROBORSIGEN_LAYOUT_HASH "
        "ROBORSI_ROBORSIGEN_ENDPOINT ROBORSI_ROBORSIGEN_ROBOT ROBORSI_ROBORSIGEN_ALLOW_EVALUATE "
        "ROBORSI_ROBORSIGEN_STEP_BUDGET ROBORSI_ROBORSIGEN_INSTRUCTION ROBORSI_PERCEPTION_URL ROBORSI_HOME "
        "PYTHONPATH VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV OPENAI_API_KEY CODEX_API_KEY "
        "CODEX_SERVICE_TIER OPENAI_SERVICE_TIER CODEX_ENABLE_WEB_SEARCH"
    )
    if can_use_linux_setpriv():
        _prep_linux_unpriv_paths(
            allowed_rw_dirs=[sealed_home, *allowed_rw_dirs],
            allowed_ro_dirs=allowed_ro_dirs,
            allowed_sockets=allowed_sockets,
        )
        shim.write_text(
            f"#!/bin/sh\n{unset_cmd}\n"
            f"export HTTP_PROXY={shlex.quote(LINUX_PROXY_URL)} HTTPS_PROXY={shlex.quote(LINUX_PROXY_URL)} NO_PROXY=127.0.0.1,localhost\n"
            f"exec /usr/bin/setpriv --reuid={LINUX_UNPRIV_UID} --regid={LINUX_UNPRIV_GID} --clear-groups --no-new-privs {shlex.quote(real_codex_bin)} \"$@\"\n",
            encoding="utf-8",
        )
        os.chmod(shim, 0o755)
        return shim
    if not can_use_seatbelt():
        raise RuntimeError("macOS Seatbelt (sandbox-exec) or Linux setpriv is required for RPent Codex shim; refusing unsealed execution.")
    profile = build_seatbelt_profile(
        allowed_rw_dirs=[sealed_home, *allowed_rw_dirs],
        allowed_ro_dirs=allowed_ro_dirs,
        allowed_sockets=allowed_sockets,
    )
    sb_path = sealed_home / "seatbelt.sb"
    sb_path.write_text(profile, encoding="utf-8")
    shim.write_text(
        f"#!/bin/sh\n{unset_cmd}\nexec /usr/bin/sandbox-exec -f {shlex.quote(str(sb_path))} {shlex.quote(real_codex_bin)} \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(shim, 0o755)
    return shim
