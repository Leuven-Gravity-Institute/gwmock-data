"""Hold each source file's line and branch coverage at a committed baseline.

The baseline (``tests/coverage_baseline.json``) records, per source file, the percentage of its
lines and of its branches that the tests cover, rounded down to 0.01 %. This script measures the
coverage of a pull request's own tests on its own code and compares it with the baseline the pull
request carries. The check passes only if

* the tests pass: pytest exits with status 0, since the coverage of a failing run says nothing
  about the code (``update`` likewise refuses to write a baseline from one);
* every source file's coverage equals its baseline entry: a file whose coverage fell fails, and so
  does one whose coverage rose without the baseline being raised with it, so that the baseline
  records every gain and a later pull request cannot give it back unnoticed;
* the baseline has an entry for every measured file, and none for a file that was not measured;
* a file the base branch's baseline does not have reaches the floor, ``floor`` per cent of its
  lines and of its branches.

Lowering an entry of the baseline is a weakening of the checks: ``scripts/spec_check.py`` reports it
as ``coverage-lowered: <file>``, so it has to be declared in the spec-change record, in a pull
request that changes no code.

The tests are the pull request's own, so a deleted test lowers the coverage it gave. They run with
the base branch's pytest settings, coverage settings and plugins (as in ``scripts/base_tests.py``),
and any coverage data file the pull request carries is removed first. What the check does not guard
against is test code that tampers with its own measurement: it runs as the same user as this script
and could, for example, write a coverage report of its own. Nor does it measure code moved out of the
measured source directories, or code the base branch's coverage settings exclude (``exclude_also``).
A source file renamed or moved within them is a new file here, held only to the floor; the spec
check reports one whose baseline entry is lower than that of the file it replaced.

The script uses the standard library only. Configuration, read from the base branch's
``pyproject.toml``:

.. code-block:: toml

    [tool.coverage-ratchet]
    baseline = "tests/coverage_baseline.json"  # the committed baseline
    floor = 95.0  # minimum line and branch coverage, in per cent, of a new file

Usage::

    python scripts/coverage_ratchet.py check --base <base checkout> --head <checkout under test> --work <new dir>
    python scripts/coverage_ratchet.py update [--root <checkout>]

``update`` measures a checkout the same way and writes its baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import base_tests

#: The two kinds of coverage the baseline records per file.
KINDS = ("lines", "branches")

#: Hundredths of a per cent in a whole: coverage is recorded to 0.01 %.
_WHOLE = 10_000

#: Name of the copy of the base branch's ``pyproject.toml`` that configures coverage.
COVERAGE_CONFIG = "coverage-config.toml"


class UsageError(Exception):
    """A problem with the configuration, the baseline or the measurement, as opposed to a verdict."""


def load_config(pyproject: dict) -> dict:
    """The ``[tool.coverage-ratchet]`` table, validated."""
    table = pyproject.get("tool", {}).get("coverage-ratchet")
    if not isinstance(table, dict):
        raise UsageError("pyproject.toml has no [tool.coverage-ratchet] table")
    if set(table) != {"baseline", "floor"}:
        raise UsageError("[tool.coverage-ratchet] must have exactly the keys 'baseline' and 'floor'")
    if not isinstance(table["baseline"], str) or not table["baseline"]:
        raise UsageError("[tool.coverage-ratchet] baseline must be a path")
    floor = table["floor"]
    if isinstance(floor, bool) or not isinstance(floor, int | float) or not 0 <= floor <= 100:  # noqa: PLR2004
        raise UsageError("[tool.coverage-ratchet] floor must be a number from 0 to 100")
    return {"baseline": table["baseline"], "floor": float(floor)}


def _hundredths(covered: int, total: int) -> int:
    """Coverage in hundredths of a per cent, rounded down; a file with nothing to cover is whole."""
    return _WHOLE if total == 0 else covered * _WHOLE // total


def snapshot(report: dict) -> dict[str, dict[str, float]]:
    """Per-file line and branch coverage from a coverage.py JSON report, rounded down to 0.01 %."""
    files = report.get("files") if isinstance(report, dict) else None
    if not isinstance(files, dict) or not files:
        raise UsageError("the coverage report lists no files")
    result = {}
    for name, data in files.items():
        summary = data.get("summary", {}) if isinstance(data, dict) else {}
        try:
            lines = _hundredths(summary["covered_lines"], summary["num_statements"])
            branches = _hundredths(summary.get("covered_branches", 0), summary.get("num_branches", 0))
        except (KeyError, TypeError) as exc:
            raise UsageError(f"the coverage report has no usable summary for {name}") from exc
        result[Path(name).as_posix()] = {"lines": lines / 100, "branches": branches / 100}
    return dict(sorted(result.items()))


def read_baseline(path: Path) -> dict[str, dict[str, float]]:
    """A baseline file, validated: per file, ``lines`` and ``branches`` percentages from 0 to 100."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise UsageError(f"{path.name} does not exist; create it with 'coverage_ratchet.py update'") from exc
    except json.JSONDecodeError as exc:
        raise UsageError(f"{path.name} is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(document, dict):
        raise UsageError(f"{path.name} must map each source file to its coverage")
    for name, entry in document.items():
        valid = isinstance(entry, dict) and set(entry) == set(KINDS)
        valid = valid and all(_percentage(entry[kind]) for kind in KINDS)
        if not valid:
            raise UsageError(
                f"{path.name}: {name} must have exactly 'lines' and 'branches', each from 0 to 100 in whole hundredths"
            )
    return document


def _percentage(value: object) -> bool:
    """Whether *value* is a percentage the baseline can hold: 0 to 100, in whole hundredths."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 100:  # noqa: PLR2004
        return False
    return abs(value * 100 - round(value * 100)) < 1e-6  # noqa: PLR2004


def render_baseline(measured: dict[str, dict[str, float]]) -> str:
    """The text of a baseline file recording *measured*."""
    return json.dumps(measured, indent=4, sort_keys=True) + "\n"


def _at(value: float) -> int:
    return round(value * 100)


def judge(
    measured: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    base_baseline: dict[str, dict[str, float]],
    floor: float,
) -> list[str]:
    """Problems with *measured* coverage, given the pull request's baseline and the base branch's."""
    problems = []
    for name, now in measured.items():
        recorded = baseline.get(name)
        if recorded is None:
            problems.append(f"{name} is not in the baseline")
        else:
            for kind in KINDS:
                if _at(now[kind]) < _at(recorded[kind]):
                    problems.append(f"{name}: {kind} coverage fell to {now[kind]}% from the baseline {recorded[kind]}%")
                elif _at(now[kind]) > _at(recorded[kind]):
                    problems.append(
                        f"{name}: {kind} coverage rose to {now[kind]}% from the baseline {recorded[kind]}%; "
                        "raise the baseline with it"
                    )
        if name not in base_baseline and any(_at(now[kind]) < _at(floor) for kind in KINDS):
            problems.append(
                f"{name} is a new file and needs at least {floor}% line and branch coverage "
                f"(lines {now['lines']}%, branches {now['branches']}%)"
            )
    problems += [f"{name} is in the baseline but was not measured" for name in sorted(set(baseline) - set(measured))]
    return problems


def measure(base: Path, head: Path, work: Path) -> tuple[int, dict[str, dict[str, float]]]:
    """Run *head*'s tests on *head*'s code with *base*'s settings, in a copy under *work*.

    Returns pytest's status and the per-file coverage.
    """
    for checkout in (base, head):
        if work.is_relative_to(checkout):
            raise UsageError(f"work directory {work} must not be inside the checkout {checkout}")
    pyproject = base_tests.read_pyproject(base)
    try:
        config = base_tests.load_config(pyproject)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    work.mkdir()
    tree = work / "tree"
    shutil.copytree(head, tree, ignore=base_tests._SKIP, symlinks=True)
    # Coverage data the pull request carries would be appended to (the settings may say --cov-append).
    for stale in tree.glob(".coverage*"):
        if stale.is_file():
            stale.unlink()
    options = pyproject.get("tool", {}).get("pytest", {}).get("ini_options", {})
    (tree / base_tests.INI_NAME).write_text(base_tests.render_ini(options))
    shutil.copy2(base / "pyproject.toml", work / COVERAGE_CONFIG)
    report = work / "coverage.json"
    arguments = [*config["pytest-args"], f"--cov-config={work / COVERAGE_CONFIG}", f"--cov-report=json:{report}"]
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")
    status, _ = base_tests.run_pytest(tree, {**config, "pytest-args": arguments}, env)
    try:
        document = json.loads(report.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise UsageError(f"no coverage report from the test run (pytest status {status})") from exc
    return status, snapshot(document)


def check(base: Path, head: Path, work: Path) -> int:
    """Measure *head* and judge it against the baselines. Returns an exit status."""
    config = load_config(base_tests.read_pyproject(base))
    # Read before any code under test runs: it can write to the checkouts, not to this memory.
    base_path = base / config["baseline"]
    base_baseline = read_baseline(base_path) if base_path.is_file() else {}
    baseline = read_baseline(head / config["baseline"])
    status, measured = measure(base, head, work)
    print(f"pytest exited with status {status}; {len(measured)} source file(s) measured")
    problems = judge(measured, baseline, base_baseline, config["floor"])
    if status != 0:
        problems.insert(0, f"pytest exited with status {status}: the tests must pass for their coverage to count")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        print(f"\n{config['baseline']} for this measurement would read:\n{render_baseline(measured)}")
        return 1
    print(f"coverage of every source file matches {config['baseline']}")
    return 0


def update(root: Path) -> int:
    """Measure *root* and write its baseline. Returns an exit status."""
    config = load_config(base_tests.read_pyproject(root))
    with tempfile.TemporaryDirectory() as scratch:
        status, measured = measure(root, root, Path(scratch).resolve() / "work")
    if status != 0:
        print(f"error: pytest exited with status {status}; not writing {config['baseline']}", file=sys.stderr)
        return 1
    (root / config["baseline"]).write_text(render_baseline(measured), encoding="utf-8")
    print(f"wrote {config['baseline']} ({len(measured)} file(s); pytest exited with status {status})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="judge a checkout against the baseline")
    checking.add_argument("--base", type=Path, required=True, help="checkout of the base branch")
    checking.add_argument("--head", type=Path, required=True, help="checkout of the code under test")
    checking.add_argument("--work", type=Path, required=True, help="directory to build (must not exist)")
    updating = commands.add_parser("update", help="write a checkout's baseline")
    updating.add_argument("--root", type=Path, default=Path(), help="the checkout (default: here)")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return check(args.base.resolve(), args.head.resolve(), args.work.resolve())
        return update(args.root.resolve())
    except (UsageError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
