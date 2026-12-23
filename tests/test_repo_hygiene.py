"""Repository hygiene checks ensuring zero hardcoded personal paths or leaked secrets."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCAN_DIRS = ("rua_arena", "examples", "manifests", "docs", "tests")
SCAN_ROOT_FILES = ("README.md", "CONTRIBUTING.md", "pyproject.toml", ".env.example")

FORBIDDEN_PATTERNS = [
    (re.compile(r"/mnt/data/cpfs"), "hardcoded cluster /mnt/data/cpfs path"),
    (re.compile(r"/mnt/workspace/"), "hardcoded cluster /mnt/workspace path"),
    (re.compile(r"/Users/xingwuzhang"), "hardcoded local macOS user path"),
    (re.compile(r"/root/miniconda3"), "hardcoded /root/miniconda3 path"),
    (re.compile(r"mg\.aid\.pub"), "internal proxy endpoint"),
    (re.compile(r"127\.0\.0\.1:17890"), "hardcoded local proxy port"),
    (re.compile(r"\brax_local\b"), "internal rax_local path reference"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "potential OpenAI API key"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "potential Google API key"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "potential GitHub token"),
]


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    for rel in SCAN_ROOT_FILES:
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    for d in SCAN_DIRS:
        dp = REPO_ROOT / d
        if not dp.is_dir():
            continue
        for p in sorted(dp.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in (".py", ".md", ".sh", ".yaml", ".yml", ".toml", ".json", ".txt"):
                files.append(p)
    return files


def test_no_hardcoded_personal_paths_or_secrets() -> None:
    violations: list[str] = []
    this_file = Path(__file__).resolve()
    for p in _iter_repo_text_files():
        if p.resolve() == this_file:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for rx, desc in FORBIDDEN_PATTERNS:
                if rx.search(line):
                    violations.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {desc} -> {line.strip()[:100]}")
    assert not violations, "Repository hygiene violations found:\n" + "\n".join(violations[:20])
