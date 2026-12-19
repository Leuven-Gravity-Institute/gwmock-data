"""Run the base branch's tests against a pull request's code.

A pull request can change its own tests. This script judges the pull request's code with the tests
as they are on the base branch instead, so a regression fails here whatever the pull request did to
its tests. It builds a work tree from the code under test (normally GitHub's merge ref, the code the
base branch would hold after merging) and replaces every protected directory with the base branch's
copy. Files that the pull request only *adds* under a protected directory are kept, so new tests run
too, in addition to the base tests and never instead of them. A ``conftest.py`` is kept only when
its whole directory is new: one beside existing tests, or in a directory above them, could change
how they run.

pytest is configured from the base branch's ``[tool.pytest.ini_options]``, not the pull request's,
and plugin autoloading is switched off, so only the plugins named in the base branch's
``[tool.base-tests]`` table load. The run passes only if pytest exits 0 and its JUnit report shows
tests from every base test module, none failed and none errored, which also catches a run that ends
early.

The script uses the standard library only, because it runs before the work tree's environment
exists. Configuration, read from the base branch's ``pyproject.toml``::

    [tool.base-tests]
    protected = ["tests"]                 # directories replaced by the base copy
    plugins = ["pytest_cov", "pytest_mock"]  # pytest plugins to load explicitly
    sync-args = ["--group", "dev"]        # extra arguments to `uv sync`
    pytest-args = []                      # extra arguments to pytest

Usage::

    python scripts/base_tests.py --base <base checkout> --head <checkout under test> --work <new dir>
"""

from __future__ import annotations

import argparse
import os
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
            text = " ".join(items) if key == "addopts" else "\n" + "\n".join(f"    {item}" for item in items)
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


def _keep_added(relative: Path, base_dir: Path) -> bool:
    """Whether an added file may join the base copy: a ``conftest.py`` only in a wholly new directory."""
    if relative.name != "conftest.py":
        return True
    return not (base_dir / relative.parent).exists()


def assemble(base: Path, head: Path, work: Path, protected: list[str]) -> dict[str, list[str]]:
    """Build the work tree: *head* with each protected directory replaced by *base*'s copy.

    Returns, per protected directory, the added files that were kept and the ones that were dropped,
    for the job log.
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
            if _keep_added(relative, base_dir):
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


def check_report(junit: Path, expected_modules: list[str]) -> list[str]:
    """Return the problems with a JUnit report: missing, empty, failed, errored or incomplete."""
    if not junit.is_file():
        return [f"no JUnit report at {junit}: the run ended before pytest finished"]
    text = junit.read_text(encoding="utf-8", errors="replace")
    # The report is written by the code under test, so it is untrusted input: without a DTD there
    # are no entity definitions to expand, which is what the XML parser attacks rely on.
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return [f"the JUnit report at {junit} contains a DTD, which a pytest report never does"]
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return [f"the JUnit report at {junit} is not well-formed XML: {exc}"]
    cases = list(root.iter("testcase"))
    problems = []
    if not cases:
        problems.append("the JUnit report holds no test cases")
    failed = [c for c in cases if c.find("failure") is not None or c.find("error") is not None]
    if failed:
        names = ", ".join(f"{c.get('classname')}::{c.get('name')}" for c in failed[:10])
        problems.append(f"{len(failed)} test(s) failed or errored: {names}")
    seen = {c.get("classname", "") for c in cases}
    missing = [m for m in expected_modules if not any(s == m or s.startswith(m + ".") for s in seen)]
    if missing:
        problems.append(f"no results from base test module(s): {', '.join(missing)}")
    return problems


def run(base: Path, head: Path, work: Path) -> int:
    """Assemble the work tree, run pytest there, and judge the result. Returns an exit status."""
    pyproject = read_pyproject(base)
    config = load_config(pyproject)
    report = assemble(base, head, work, config["protected"])
    for label in report["kept"]:
        print(f"added by the pull request, run as well: {label}")
    for label in report["dropped"]:
        print(f"from the code under test, not used (a conftest.py that would reach base tests): {label}")

    options = pyproject.get("tool", {}).get("pytest", {}).get("ini_options", {})
    (work / INI_NAME).write_text(render_ini(options))

    # The work tree is a copy without version-control metadata, so a build backend that reads the
    # version from it (hatch-vcs, setuptools-scm) is given a placeholder instead.
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")
    subprocess.run(["uv", "sync", "--frozen", *config["sync-args"]], cwd=work, env=env, check=True)
    junit = work / "base-tests-junit.xml"
    plugin_args = [arg for plugin in config["plugins"] for arg in ("-p", plugin)]
    command = ["uv", "run", "--no-sync", "python", "-m", "pytest", "-c", INI_NAME, "--rootdir", "."]
    command += [*plugin_args, f"--junitxml={junit}", *config["pytest-args"]]
    status = subprocess.run(command, cwd=work, env=env, check=False).returncode

    problems = check_report(junit, base_test_modules(base, config["protected"]))
    if status != 0:
        problems.insert(0, f"pytest exited with status {status}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print("the base branch's tests pass against the code under test")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="checkout of the base branch")
    parser.add_argument("--head", type=Path, required=True, help="checkout of the code under test")
    parser.add_argument("--work", type=Path, required=True, help="directory to build (must not exist)")
    args = parser.parse_args(argv)
    return run(args.base.resolve(), args.head.resolve(), args.work.resolve())


if __name__ == "__main__":
    sys.exit(main())
