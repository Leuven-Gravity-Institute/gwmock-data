"""Tests for ``scripts/type_check.py``."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

import pytest
import type_check


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Record the commands the script runs instead of running them; each exits with 3."""
    ran: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert not check
        ran.append(command)
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(type_check.subprocess, "run", run)
    return ran


def test_windows_skips_and_says_so(
    commands: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Where PyCBC cannot be installed, nothing runs, the hook passes and the output says why."""
    monkeypatch.setattr(type_check.sys, "platform", "win32")
    assert type_check.main() == 0
    assert commands == []
    output = capsys.readouterr().out
    assert "SKIPPED" in output
    assert "PyCBC" in output


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_elsewhere_pyright_decides(
    platform: str, commands: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pyright runs once and its exit code is the script's."""
    monkeypatch.setattr(type_check.sys, "platform", platform)
    assert type_check.main() == 3
    assert commands == [type_check.COMMAND]


def test_the_environment_has_the_python_pyright_checks_for() -> None:
    """The environment's Python is the one ``[tool.pyright]`` names."""
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    python = type_check.COMMAND[type_check.COMMAND.index("--python") + 1]
    assert python == project["tool"]["pyright"]["pythonVersion"]
