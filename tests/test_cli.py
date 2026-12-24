"""Offline checks for the unified command-line interface."""

import subprocess
import sys
from pathlib import Path

import pytest

from rua_arena.cli import main


def test_score_forwards_repeated_options(tmp_path: Path) -> None:
    results = tmp_path / "run results.jsonl"
    results.write_text("", encoding="utf-8")
    report = tmp_path / "scores.md"

    assert main(["score", "--jsonl", f"first={results}", "--jsonl", f"second={results}", "--out", str(report)]) == 0

    rows = report.read_text(encoding="utf-8").splitlines()
    assert [row.split("|")[1].strip() for row in rows[2:]] == ["first", "second"]


def test_validate_submission_preserves_argument_order_and_exit_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for args in (["--allow-partial", str(tmp_path)], [str(tmp_path), "--allow-partial"]):
        # An empty directory still fails validation in partial mode.
        assert main(["validate-submission", *args]) == 1
        assert "Partial mode" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("eval", "--harness"),
        ("score", "--jsonl"),
        ("eval-custom", "--adapter"),
        ("validate-submission", "--allow-partial"),
    ],
)
def test_command_help_shows_downstream_options(command: str, option: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rua_arena", command, "--help"], capture_output=True, text=True, check=True
    )
    assert option in proc.stdout


def test_local_command_rejects_unknown_options() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["list-tasks", "--unknown"])
    assert exc.value.code == 2
