"""Run the base branch's tests against a pull request's code.

A pull request can change its own tests. This script judges the pull request's code with the tests
as they are on the base branch instead, so a regression fails here whatever the pull request did to
its tests. It builds a work tree from the code under test (normally the pull request merged into
the base branch) and replaces every protected directory with the base branch's
copy. Files that the pull request only *adds* under a protected directory are kept, so new tests run
too, in addition to the base tests and never instead of them. No ``conftest.py`` is taken from the
code under test, under a protected directory or in any directory above one, since its hooks would
apply to the base tests too.

The base branch's tests also run against the base branch's own code, as a reference. pytest is
configured from the base branch's ``[tool.pytest.ini_options]`` in both runs, and plugin autoloading
is switched off, so only the plugins named in the base branch's ``[tool.base-tests]`` table load.
The check passes only if pytest exits 0 against the code under test, no test fails or errors there,
and every test that passes in the reference run also passes against the code under test: one that
is skipped, deselected or never collected there fails the check, however that came about. A run
that ends early fails it as well, because its report is missing or incomplete. The reference
report is read, and its outcomes kept in memory, before any code under test runs, so nothing the
code under test does can change what it is compared with.

What the check does not guard against is code under test that tampers with its own test run or
with this script: it runs as the same user as this script, so it could, for example, write a JUnit
report of its own and end the process, or signal or alter this script's process.

The script uses the standard library only, because it runs before the work tree's environment
exists. Configuration, read from the base branch's ``pyproject.toml``::

    [tool.base-tests]
    protected = ["tests"]                 # directories replaced by the base copy
    plugins = ["pytest_cov", "pytest_mock"]  # pytest plugins to load explicitly
    sync-args = ["--group", "dev"]        # extra arguments to `uv sync`
    pytest-args = []                      # extra arguments to pytest

Usage::

    python scripts/base_tests.py --base <base checkout> --head <checkout under test> --work <new dir>

The work directory receives two trees, ``reference`` (the base branch) and ``candidate`` (the code
under test), each with its own environment and JUnit report.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

#: Directories never copied into the work tree.
_SKIP = shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache", "mutants")

DEFAULT_CONFIG: dict[str, list[str]] = {
    "protected": ["tests"],
    "plugins": [],
    "sync-args": [],
    "pytest-args": [],
}

#: Name of the pytest configuration file written into the work tree.
INI_NAME = "base-tests-pytest.ini"


def read_pyproject(root: Path) -> dict:
    """Return the parsed ``pyproject.toml`` under *root* (empty if there is none)."""
    path = root / "pyproject.toml"
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_config(pyproject: dict) -> dict[str, list[str]]:
    """Merge the ``[tool.base-tests]`` table over the defaults, rejecting unknown keys."""
    table = pyproject.get("tool", {}).get("base-tests", {})
    unknown = set(table) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown [tool.base-tests] keys: {sorted(unknown)}")
    config = {key: list(value) for key, value in DEFAULT_CONFIG.items()}
    for key, value in table.items():
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"[tool.base-tests] {key} must be a list of strings")
        config[key] = list(value)
    if not config["protected"]:
        raise ValueError("[tool.base-tests] protected must name at least one directory")
    return config


def render_ini(options: dict) -> str:
    """Render a ``[tool.pytest.ini_options]`` table as a ``pytest.ini`` file."""
    lines = ["[pytest]"]
    for key, value in options.items():
        if isinstance(value, list):
            items = [str(item) for item in value]
            text = shlex.join(items) if key == "addopts" else "\n" + "\n".join(f"    {item}" for item in items)
        elif isinstance(value, bool):
            text = "true" if value else "false"
        else:
            text = str(value)
        lines.append(f"{key} = {text}")
    return "\n".join(lines) + "\n"


def _added_files(base_dir: Path, head_dir: Path) -> list[Path]:
    """Files under *head_dir* with no counterpart under *base_dir*, as paths relative to *head_dir*."""
    if not head_dir.is_dir():
        return []
    added = []
    for path in sorted(head_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(head_dir)
        if not (base_dir / relative).exists():
            added.append(relative)
    return added


def assemble(base: Path, head: Path, work: Path, protected: list[str]) -> dict[str, list[str]]:
    """Build the work tree: *head* with each protected directory replaced by *base*'s copy.

    Returns the files added by the code under test that were kept, and the ``conftest.py`` files from
    the code under test that were dropped, for the job log.
    """
    if work.exists():
        raise FileExistsError(f"work directory {work} already exists")
    shutil.copytree(head, work, ignore=_SKIP, symlinks=True)
    report: dict[str, list[str]] = {"kept": [], "dropped": []}
    # pytest also loads a conftest.py from every directory above the tests (up to the rootdir), so
    # one added there would reach every base test. None is taken from the code under test.
    for name in protected:
        for ancestor in [Path(), *Path(name).parents][: len(Path(name).parts)]:
            candidate = work / ancestor / "conftest.py"
            if candidate.is_file():
                candidate.unlink()
                report["dropped"].append((ancestor / "conftest.py").as_posix())
    for name in protected:
        base_dir, head_dir, work_dir = base / name, head / name, work / name
        if work_dir.exists():
            shutil.rmtree(work_dir)
        if base_dir.is_dir():
            shutil.copytree(base_dir, work_dir, ignore=_SKIP, symlinks=True)
        for relative in _added_files(base_dir, head_dir):
            label = f"{name}/{relative.as_posix()}"
            if relative.name != "conftest.py":
                target = work_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(head_dir / relative, target)
                report["kept"].append(label)
            else:
                report["dropped"].append(label)
    return report


def base_test_modules(base: Path, protected: list[str]) -> list[str]:
    """Dotted module names of the base branch's test files, as JUnit ``classname`` prefixes."""
    modules = []
    for name in protected:
        for path in sorted((base / name).rglob("test_*.py")):
            if "__pycache__" not in path.parts:
                modules.append(".".join(path.relative_to(base).with_suffix("").parts))
    return modules


#: Outcomes of a test case, from best to worst.
_OUTCOMES = ("passed", "skipped", "failed")


def read_report(junit: Path) -> tuple[dict[str, str], list[str]]:
    """Read a JUnit report into ``{"classname::name": outcome}``, with any problem that voids it.

    The outcome is ``passed``, ``skipped`` or ``failed`` (a failure or an error). A case reported
    twice keeps its worse outcome.
    """
    if not junit.is_file():
        return {}, [f"no JUnit report at {junit}: the run ended before pytest finished"]
    text = junit.read_text(encoding="utf-8", errors="replace")
    # The report is written by the code under test, so it is untrusted input: without a DTD there
    # are no entity definitions to expand, which is what the XML parser attacks rely on.
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return {}, [f"the JUnit report at {junit} contains a DTD, which a pytest report never does"]
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return {}, [f"the JUnit report at {junit} is not well-formed XML: {exc}"]
    outcomes: dict[str, str] = {}
    for case in root.iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = "failed"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        previous = outcomes.get(key, outcome)
        outcomes[key] = max(previous, outcome, key=_OUTCOMES.index)
    if not outcomes:
        return {}, [f"the JUnit report at {junit} holds no test cases"]
    return outcomes, []


def missing_modules(outcomes: dict[str, str], expected_modules: list[str]) -> list[str]:
    """The expected test modules with no case in *outcomes*."""
    seen = {key.split("::", 1)[0] for key in outcomes}
    return [m for m in expected_modules if not any(s == m or s.startswith(m + ".") for s in seen)]


#: How many test names a problem message lists before it gives a count instead.
_SHOWN = 10


def _names(keys: list[str]) -> str:
    shown = ", ".join(keys[:_SHOWN])
    return shown + (f", and {len(keys) - _SHOWN} more" if len(keys) > _SHOWN else "")


def compare(reference: dict[str, str], candidate: dict[str, str]) -> list[str]:
    """Problems with the candidate run, judged against the reference run of the same tests.

    Any failed or errored case is a problem, and so is every case that passed in the reference run
    but did not pass in the candidate run (skipped there, or absent).
    """
    problems = []
    failed = sorted(key for key, outcome in candidate.items() if outcome == "failed")
    if failed:
        problems.append(f"{len(failed)} test(s) failed or errored: {_names(failed)}")
    passing = sorted(key for key, outcome in reference.items() if outcome == "passed")
    skipped = [key for key in passing if candidate.get(key) == "skipped"]
    if skipped:
        problems.append(
            f"{len(skipped)} test(s) that pass on the base branch were skipped against the code under "
            f"test: {_names(skipped)}"
        )
    absent = [key for key in passing if key not in candidate]
    if absent:
        problems.append(
            f"{len(absent)} test(s) that pass on the base branch did not run against the code under "
            f"test: {_names(absent)}"
        )
    return problems


def run_pytest(tree: Path, config: dict[str, list[str]], env: dict[str, str]) -> tuple[int, Path]:
    """Create *tree*'s environment and run pytest there. Returns pytest's status and the report path."""
    subprocess.run(["uv", "sync", "--frozen", *config["sync-args"]], cwd=tree, env=env, check=True)
    junit = tree / "base-tests-junit.xml"
    plugin_args = [arg for plugin in config["plugins"] for arg in ("-p", plugin)]
    command = ["uv", "run", "--no-sync", "python", "-m", "pytest", "-c", INI_NAME, "--rootdir", "."]
    command += [*plugin_args, f"--junitxml={junit}", *config["pytest-args"]]
    return subprocess.run(command, cwd=tree, env=env, check=False).returncode, junit


def judge_reference(status: int, junit: Path, expected_modules: list[str]) -> tuple[dict[str, str], list[str]]:
    """The reference run's outcomes, with any problem that leaves nothing to judge against."""
    outcomes, problems = read_report(junit)
    if not problems:
        failed = sorted(key for key, outcome in outcomes.items() if outcome == "failed")
        if status != 0 or failed:
            problems.append(
                f"the base branch's tests do not pass on the base branch itself (pytest status "
                f"{status}): {_names(failed)}; fix the base branch first"
            )
        missing = missing_modules(outcomes, expected_modules)
        if missing:
            problems.append(f"the reference run has no results from base test module(s): {', '.join(missing)}")
    return outcomes, [f"reference run: {problem}" for problem in problems]


def judge_candidate(reference_outcomes: dict[str, str], status: int, junit: Path) -> list[str]:
    """All problems with the candidate run, given the reference run's outcomes."""
    outcomes, problems = read_report(junit)
    if problems:
        return problems
    problems = compare(reference_outcomes, outcomes)
    if status != 0:
        problems.insert(0, f"pytest exited with status {status}")
    return problems


def _report(problems: list[str]) -> int:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print("the base branch's tests pass against the code under test")
    return 1 if problems else 0


def run(base: Path, head: Path, work: Path) -> int:
    """Build both trees, run pytest in each, and judge the code under test. Returns an exit status."""
    base, head, work = base.resolve(), head.resolve(), work.resolve()
    for checkout in (base, head):
        if work.is_relative_to(checkout):
            raise ValueError(f"work directory {work} must not be inside the checkout {checkout}")
    pyproject = read_pyproject(base)
    config = load_config(pyproject)
    work.mkdir()
    reference, candidate = work / "reference", work / "candidate"
    assemble(base, base, reference, config["protected"])
    report = assemble(base, head, candidate, config["protected"])
    for label in report["kept"]:
        print(f"added by the pull request, run as well: {label}")
    for label in report["dropped"]:
        print(f"from the code under test, not used (a conftest.py would reach base tests): {label}")

    ini = render_ini(pyproject.get("tool", {}).get("pytest", {}).get("ini_options", {}))
    for tree in (reference, candidate):
        (tree / INI_NAME).write_text(ini)

    # The trees are copies without version-control metadata, so a build backend that reads the
    # version from them (hatch-vcs, setuptools-scm) is given a placeholder instead.
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")
    print("reference run: the base branch's tests against the base branch's code", flush=True)
    reference_status, reference_junit = run_pytest(reference, config, env)
    # Read before the code under test runs: it can write to the reference tree, not to this memory.
    reference_outcomes, problems = judge_reference(
        reference_status, reference_junit, base_test_modules(base, config["protected"])
    )
    if problems:
        return _report(problems)
    print("candidate run: the base branch's tests against the code under test", flush=True)
    candidate_status, candidate_junit = run_pytest(candidate, config, env)
    return _report(judge_candidate(reference_outcomes, candidate_status, candidate_junit))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="checkout of the base branch")
    parser.add_argument("--head", type=Path, required=True, help="checkout of the code under test")
    parser.add_argument("--work", type=Path, required=True, help="directory to build (must not exist)")
    args = parser.parse_args(argv)
    try:
        return run(args.base.resolve(), args.head.resolve(), args.work.resolve())
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
