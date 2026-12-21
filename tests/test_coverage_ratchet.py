"""Tests for scripts/coverage_ratchet.py, which holds each source file's coverage at its baseline."""

from __future__ import annotations

import json
from pathlib import Path

import base_tests
import coverage_ratchet
import pytest

PYPROJECT = """\
[tool.pytest.ini_options]
addopts = "--cov src"

[tool.coverage.run]
branch = true

[tool.coverage-ratchet]
baseline = "tests/coverage_baseline.json"
floor = 95.0
"""


def _summary(covered: int, statements: int, covered_branches: int = 0, branches: int = 0) -> dict:
    return {
        "summary": {
            "covered_lines": covered,
            "num_statements": statements,
            "covered_branches": covered_branches,
            "num_branches": branches,
        }
    }


def _entry(lines: float, branches: float = 100.0) -> dict[str, float]:
    return {"lines": lines, "branches": branches}


# --- configuration, snapshot and baseline ------------------------------------------------------------


def test_load_config_reads_and_validates_the_table() -> None:
    """The table needs exactly a baseline path and a floor from 0 to 100."""
    table = {"baseline": "tests/b.json", "floor": 90}
    assert coverage_ratchet.load_config({"tool": {"coverage-ratchet": table}}) == {
        "baseline": "tests/b.json",
        "floor": 90.0,
    }
    for bad in (
        {},
        {"baseline": "b.json"},
        {**table, "extra": 1},
        {**table, "floor": 101},
        {**table, "floor": True},
        {**table, "baseline": ""},
    ):
        with pytest.raises(coverage_ratchet.UsageError):
            coverage_ratchet.load_config({"tool": {"coverage-ratchet": bad}})
    with pytest.raises(coverage_ratchet.UsageError, match=r"no \[tool.coverage-ratchet\]"):
        coverage_ratchet.load_config({})


def test_snapshot_rounds_down_to_a_hundredth_of_a_per_cent() -> None:
    """Coverage is recorded rounded down, so a measurement never reads higher than it is."""
    report = {"files": {"src/b.py": _summary(2, 3, 1, 3), "src/a.py": _summary(10, 10)}}
    assert coverage_ratchet.snapshot(report) == {"src/a.py": _entry(100.0), "src/b.py": _entry(66.66, 33.33)}
    assert list(coverage_ratchet.snapshot(report)) == ["src/a.py", "src/b.py"]


def test_a_file_with_nothing_to_cover_is_whole() -> None:
    """A file without statements or branches counts as fully covered."""
    assert coverage_ratchet.snapshot({"files": {"src/__init__.py": _summary(0, 0)}}) == {
        "src/__init__.py": _entry(100.0)
    }


@pytest.mark.parametrize("report", [{}, {"files": {}}, [], {"files": {"src/a.py": {}}}, {"files": {"src/a.py": "x"}}])
def test_snapshot_refuses_a_report_without_usable_files(report: object) -> None:
    """An empty or malformed report is a usage error, never an empty measurement that passes."""
    with pytest.raises(coverage_ratchet.UsageError):
        coverage_ratchet.snapshot(report)  # type: ignore[arg-type]


def test_a_rendered_baseline_reads_back(tmp_path: Path) -> None:
    """The baseline written by update is the baseline read by check."""
    measured = {"src/a.py": _entry(99.42, 97.82)}
    path = tmp_path / "baseline.json"
    path.write_text(coverage_ratchet.render_baseline(measured))
    assert coverage_ratchet.read_baseline(path) == measured


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "does not exist"),
        ("{", "not valid JSON"),
        ("[]", "must map"),
        ('{"src/a.py": {"lines": 100}}', "exactly 'lines' and 'branches'"),
        ('{"src/a.py": {"lines": 100, "branches": 101}}', "from 0 to 100"),
        ('{"src/a.py": {"lines": true, "branches": 100}}', "from 0 to 100"),
        ('{"src/a.py": {"lines": 99.4249, "branches": 100}}', "whole hundredths"),
        ('{"src/a.py": {"lines": NaN, "branches": 100}}', "from 0 to 100"),
    ],
)
def test_read_baseline_refuses_a_bad_file(tmp_path: Path, text: str | None, message: str) -> None:
    """A missing or malformed baseline is a usage error."""
    path = tmp_path / "baseline.json"
    if text is not None:
        path.write_text(text)
    with pytest.raises(coverage_ratchet.UsageError, match=message):
        coverage_ratchet.read_baseline(path)


# --- the verdict ---------------------------------------------------------------------------------------


def test_coverage_equal_to_the_baseline_passes() -> None:
    """Every file at its baseline, including one below the floor that was already there, passes."""
    measured = {"src/a.py": _entry(66.66), "src/b.py": _entry(100.0)}
    assert coverage_ratchet.judge(measured, dict(measured), dict(measured), 95.0) == []


@pytest.mark.parametrize(("lines", "branches"), [(99.99, 100.0), (100.0, 99.99)])
def test_coverage_below_the_baseline_fails(lines: float, branches: float) -> None:
    """A file whose line or branch coverage fell fails, by as little as 0.01 %."""
    baseline = {"src/a.py": _entry(100.0)}
    problems = coverage_ratchet.judge({"src/a.py": _entry(lines, branches)}, baseline, baseline, 95.0)
    assert len(problems) == 1
    assert "coverage fell to 99.99% from the baseline 100.0%" in problems[0]


def test_coverage_above_the_baseline_fails_until_the_baseline_rises() -> None:
    """A gain must be recorded, or a later pull request could give it back unnoticed."""
    baseline = {"src/a.py": _entry(90.0)}
    problems = coverage_ratchet.judge({"src/a.py": _entry(95.0)}, baseline, baseline, 95.0)
    assert problems == ["src/a.py: lines coverage rose to 95.0% from the baseline 90.0%; raise the baseline with it"]


def test_every_measured_file_needs_an_entry_and_every_entry_a_file() -> None:
    """A file missing from the baseline, and an entry for a file not measured, both fail."""
    old = {"src/a.py": _entry(100.0), "src/gone.py": _entry(100.0)}
    problems = coverage_ratchet.judge({"src/a.py": _entry(100.0), "src/b.py": _entry(100.0)}, old, old, 95.0)
    assert problems == ["src/b.py is not in the baseline", "src/gone.py is in the baseline but was not measured"]


@pytest.mark.parametrize(
    ("lines", "branches", "passes"), [(95.0, 95.0, True), (94.99, 100.0, False), (100.0, 94.99, False)]
)
def test_a_new_file_must_reach_the_floor(lines: float, branches: float, passes: bool) -> None:
    """A file the base branch's baseline does not have needs the floor in lines and branches."""
    measured = {"src/new.py": _entry(lines, branches)}
    problems = coverage_ratchet.judge(measured, dict(measured), {}, 95.0)
    assert (problems == []) is passes
    if not passes:
        assert problems == [
            f"src/new.py is a new file and needs at least 95.0% line and branch coverage (lines {lines}%, branches {branches}%)"
        ]


# --- measuring and checking a checkout -------------------------------------------------------------------


def _checkout(root: Path, baseline: dict | None) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pyproject.toml").write_text(PYPROJECT)
    (root / "src/a.py").write_text("A = 1\n")
    if baseline is not None:
        (root / "tests/coverage_baseline.json").write_text(coverage_ratchet.render_baseline(baseline))
    return root


def _fake_pytest(monkeypatch: pytest.MonkeyPatch, report: dict | None, status: int = 0) -> list[dict]:
    """Replace the test run with one that writes *report* where it was asked to; returns the calls."""
    calls: list[dict] = []

    def fake(tree: Path, config: dict, env: dict) -> tuple[int, Path]:
        target = next(arg.split(":", 1)[1] for arg in config["pytest-args"] if arg.startswith("--cov-report=json:"))
        calls.append(
            {"tree": tree, "args": config["pytest-args"], "env": env, "files": sorted(p.name for p in tree.iterdir())}
        )
        if report is not None:
            Path(target).write_text(json.dumps(report))
        return status, tree / "junit.xml"

    monkeypatch.setattr(base_tests, "run_pytest", fake)
    return calls


def test_measure_runs_the_heads_tests_with_the_bases_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The head is copied without its coverage data, and judged by the base's pytest and coverage settings."""
    base = _checkout(tmp_path / "base", None)
    head = _checkout(tmp_path / "head", None)
    (head / "pyproject.toml").write_text("[tool.coverage.run]\nomit = ['src/*']\n")
    (head / ".coverage").write_text("forged")
    (head / ".coverage.host.1").write_text("forged")
    calls = _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(1, 1)}})
    status, measured = coverage_ratchet.measure(base, head, tmp_path / "work")
    assert (status, measured) == (0, {"src/a.py": _entry(100.0)})
    [call] = calls
    assert call["tree"] == tmp_path / "work/tree"
    assert not any(name.startswith(".coverage") for name in call["files"])
    assert (call["tree"] / base_tests.INI_NAME).read_text() == "[pytest]\naddopts = --cov src\n"
    config = tmp_path / "work" / coverage_ratchet.COVERAGE_CONFIG
    assert f"--cov-config={config}" in call["args"]
    assert config.read_text() == PYPROJECT
    assert call["env"]["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"


@pytest.mark.parametrize("inside", ["base", "head"])
def test_measure_refuses_a_work_directory_inside_a_checkout(tmp_path: Path, inside: str) -> None:
    """The work tree may not land inside either checkout."""
    base = _checkout(tmp_path / "base", None)
    head = _checkout(tmp_path / "head", None)
    with pytest.raises(coverage_ratchet.UsageError, match="must not be inside"):
        coverage_ratchet.measure(base, head, tmp_path / inside / "work")


def test_measure_without_a_report_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that writes no coverage report cannot pass."""
    base = _checkout(tmp_path / "base", None)
    _fake_pytest(monkeypatch, None, status=4)
    with pytest.raises(coverage_ratchet.UsageError, match=r"no coverage report .*status 4"):
        coverage_ratchet.measure(base, base, tmp_path / "work")


def test_check_passes_a_head_at_its_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A head whose measurement matches its baseline passes."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", {"src/a.py": _entry(100.0)})
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(4, 4)}})
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 0
    )
    assert "matches tests/coverage_baseline.json" in capsys.readouterr().out


def test_check_fails_a_deleted_test_and_prints_the_baseline_it_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Coverage lost with a deleted test fails, and the job log shows the baseline it would need."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", {"src/a.py": _entry(100.0)})
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(3, 4)}})
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 1
    )
    captured = capsys.readouterr()
    assert "src/a.py: lines coverage fell to 75.0% from the baseline 100.0%" in captured.err
    assert '"lines": 75.0' in captured.out


def test_check_judges_new_files_by_the_bases_baseline_and_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A head cannot dodge the floor by lowering it or by listing a new file in its own baseline."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", {"src/a.py": _entry(100.0), "src/new.py": _entry(50.0)})
    (head / "pyproject.toml").write_text(PYPROJECT.replace("95.0", "0.0"))
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(1, 1), "src/new.py": _summary(1, 2)}})
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 1
    )


def test_check_without_a_head_baseline_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A head that removed the baseline stops the check with a usage error."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", None)
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(1, 1)}})
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 2
    )


def test_update_writes_the_measured_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Update measures the checkout and records what it found."""
    root = _checkout(tmp_path / "root", {"src/a.py": _entry(1.0)})
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(99, 100, 1, 2)}})
    assert coverage_ratchet.main(["update", "--root", str(root)]) == 0
    assert coverage_ratchet.read_baseline(root / "tests/coverage_baseline.json") == {"src/a.py": _entry(99.0, 50.0)}


def test_check_judges_the_baselines_as_they_were_before_the_tests_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test code that rewrites the baseline files during its run does not change the verdict."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", {"src/a.py": _entry(100.0)})
    rewritten = coverage_ratchet.render_baseline({"src/a.py": _entry(50.0)})
    calls = _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(1, 2)}})
    original = base_tests.run_pytest

    def tamper(tree: Path, config: dict, env: dict) -> tuple[int, Path]:
        for root in (base, head):
            (root / "tests/coverage_baseline.json").write_text(rewritten)
        return original(tree, config, env)

    monkeypatch.setattr(base_tests, "run_pytest", tamper)
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 1
    )
    assert len(calls) == 1


def test_check_fails_when_the_tests_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing test run fails the check even when its coverage matches the baseline."""
    base = _checkout(tmp_path / "base", {"src/a.py": _entry(100.0)})
    head = _checkout(tmp_path / "head", {"src/a.py": _entry(100.0)})
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(4, 4)}}, status=1)
    assert (
        coverage_ratchet.main(["check", "--base", str(base), "--head", str(head), "--work", str(tmp_path / "w")]) == 1
    )
    assert "pytest exited with status 1: the tests must pass" in capsys.readouterr().err


def test_update_refuses_to_write_a_baseline_from_failing_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Update leaves the baseline as it was when the tests fail."""
    root = _checkout(tmp_path / "root", {"src/a.py": _entry(1.0)})
    before = (root / "tests/coverage_baseline.json").read_text()
    _fake_pytest(monkeypatch, {"files": {"src/a.py": _summary(99, 100, 1, 2)}}, status=1)
    assert coverage_ratchet.main(["update", "--root", str(root)]) == 1
    assert (root / "tests/coverage_baseline.json").read_text() == before
    assert "pytest exited with status 1; not writing" in capsys.readouterr().err
