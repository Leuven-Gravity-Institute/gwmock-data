"""Tests for scripts/base_tests.py, which judges a pull request's code with the base branch's tests."""

from __future__ import annotations

from pathlib import Path

import base_tests
import pytest


def _write(root: Path, relative: str, text: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def trees(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A base and a head checkout that differ the ways a pull request can differ."""
    base, head = tmp_path / "base", tmp_path / "head"
    for root in (base, head):
        _write(root, "pyproject.toml", "")
        _write(root, "tests/conftest.py", "# base conftest\n")
        _write(root, "tests/helpers.py", "VALUE = 1\n")
        _write(root, "tests/test_kept.py", "# base version\n")
        _write(root, "tests/test_deleted_by_pr.py", "# base version\n")
    _write(base, "src/pkg/__init__.py", "# base code\n")
    _write(head, "src/pkg/__init__.py", "# head code\n")
    (head / "tests/test_deleted_by_pr.py").unlink()
    _write(head, "tests/test_kept.py", "# weakened by the pull request\n")
    _write(head, "tests/helpers.py", "VALUE = 2\n")
    _write(head, "tests/test_new.py", "# new test\n")
    _write(head, "tests/new_helper.py", "# new helper\n")
    _write(head, "tests/sub_new/conftest.py", "# conftest in a new directory\n")
    _write(head, "tests/sub_new/test_more.py", "# new test in a new directory\n")
    _write(head, "tests/hdf5/conftest.py", "# conftest beside base tests\n")
    _write(base, "tests/hdf5/test_hdf5.py", "# base version\n")
    _write(head, "tests/hdf5/test_hdf5.py", "# base version\n")
    return base, head, tmp_path / "work"


def test_code_comes_from_head_and_tests_from_base(trees: tuple[Path, Path, Path]) -> None:
    """The work tree holds the code under test and the base branch's tests."""
    base, head, work = trees
    base_tests.assemble(base, head, work, ["tests"])
    assert (work / "src/pkg/__init__.py").read_text() == "# head code\n"
    assert (work / "tests/test_kept.py").read_text() == "# base version\n"
    assert (work / "tests/helpers.py").read_text() == "VALUE = 1\n"


def test_a_test_deleted_by_the_pull_request_still_runs(trees: tuple[Path, Path, Path]) -> None:
    """Deleting a test in the pull request does not take it out of the run."""
    base, head, work = trees
    base_tests.assemble(base, head, work, ["tests"])
    assert (work / "tests/test_deleted_by_pr.py").read_text() == "# base version\n"


def test_added_files_join_the_base_tests(trees: tuple[Path, Path, Path]) -> None:
    """New tests and helpers run in addition to the base tests, never instead of them."""
    base, head, work = trees
    report = base_tests.assemble(base, head, work, ["tests"])
    assert (work / "tests/test_new.py").exists()
    assert (work / "tests/new_helper.py").exists()
    assert (work / "tests/sub_new/conftest.py").exists()
    assert "tests/test_new.py" in report["kept"]


def test_an_added_conftest_beside_base_tests_is_dropped(trees: tuple[Path, Path, Path]) -> None:
    """A new conftest.py in an existing directory could change how base tests run, so it is not used."""
    base, head, work = trees
    report = base_tests.assemble(base, head, work, ["tests"])
    assert not (work / "tests/hdf5/conftest.py").exists()
    assert report["dropped"] == ["tests/hdf5/conftest.py"]
    assert (work / "tests/conftest.py").read_text() == "# base conftest\n"


def test_a_protected_directory_missing_from_head_is_restored(tmp_path: Path) -> None:
    """Removing the whole tests directory in the pull request does not remove the tests."""
    base, head, work = tmp_path / "base", tmp_path / "head", tmp_path / "work"
    _write(base, "tests/test_a.py", "# base\n")
    _write(head, "src/x.py", "")
    base_tests.assemble(base, head, work, ["tests"])
    assert (work / "tests/test_a.py").read_text() == "# base\n"


def test_assemble_refuses_an_existing_work_directory(trees: tuple[Path, Path, Path]) -> None:
    """The work tree is always built fresh, so nothing stale can mix in."""
    base, head, work = trees
    work.mkdir()
    with pytest.raises(FileExistsError):
        base_tests.assemble(base, head, work, ["tests"])


def test_load_config_defaults_and_validation() -> None:
    """The table is optional, but a typo or a wrong type is an error rather than ignored."""
    assert base_tests.load_config({})["protected"] == ["tests"]
    config = base_tests.load_config({"tool": {"base-tests": {"plugins": ["pytest_cov"]}}})
    assert config["plugins"] == ["pytest_cov"]
    with pytest.raises(ValueError, match="unknown"):
        base_tests.load_config({"tool": {"base-tests": {"protect": ["tests"]}}})
    with pytest.raises(ValueError, match="list of strings"):
        base_tests.load_config({"tool": {"base-tests": {"plugins": "pytest_cov"}}})
    with pytest.raises(ValueError, match="at least one"):
        base_tests.load_config({"tool": {"base-tests": {"protected": []}}})


def test_render_ini_matches_the_toml_table() -> None:
    """Addopts is joined with spaces, other lists one item per line, booleans as pytest spells them."""
    text = base_tests.render_ini(
        {"addopts": ["-q", "-m", "not slow"], "markers": ["slow: slow", "unit: unit"], "xfail_strict": True}
    )
    assert text.splitlines() == [
        "[pytest]",
        "addopts = -q -m not slow",
        "markers = ",
        "    slow: slow",
        "    unit: unit",
        "xfail_strict = true",
    ]


def _junit(path: Path, cases: str) -> Path:
    path.write_text(f'<?xml version="1.0"?><testsuites><testsuite>{cases}</testsuite></testsuites>')
    return path


def test_check_report_accepts_a_complete_passing_run(tmp_path: Path) -> None:
    """Every base module reported and nothing failed is a pass."""
    junit = _junit(
        tmp_path / "j.xml",
        '<testcase classname="tests.test_a" name="t1"/><testcase classname="tests.sub.test_b.TestX" name="t2"/>',
    )
    assert base_tests.check_report(junit, ["tests.test_a", "tests.sub.test_b"]) == []


def test_check_report_rejects_a_missing_report(tmp_path: Path) -> None:
    """A run that exits before pytest writes its report fails, whatever its exit status."""
    problems = base_tests.check_report(tmp_path / "absent.xml", ["tests.test_a"])
    assert len(problems) == 1
    assert "no JUnit report" in problems[0]


def test_check_report_rejects_failures_and_errors(tmp_path: Path) -> None:
    """A failed or errored case fails the run and is named."""
    junit = _junit(
        tmp_path / "j.xml",
        '<testcase classname="tests.test_a" name="t1"><failure/></testcase>'
        '<testcase classname="tests.test_a" name="t2"><error/></testcase>',
    )
    (problem,) = base_tests.check_report(junit, ["tests.test_a"])
    assert "2 test(s) failed or errored" in problem
    assert "tests.test_a::t1" in problem


def test_check_report_rejects_a_run_missing_a_base_module(tmp_path: Path) -> None:
    """A run that never reached one of the base modules (it ended early, or the module vanished) fails."""
    junit = _junit(tmp_path / "j.xml", '<testcase classname="tests.test_a" name="t1"/>')
    (problem,) = base_tests.check_report(junit, ["tests.test_a", "tests.test_b"])
    assert "tests.test_b" in problem
    assert "tests.test_a" not in problem.split(":", 1)[1]


def test_check_report_rejects_an_empty_report(tmp_path: Path) -> None:
    """A report with no cases is not a pass, even with no base modules to look for."""
    junit = _junit(tmp_path / "j.xml", "")
    assert base_tests.check_report(junit, []) == ["the JUnit report holds no test cases"]


def test_base_test_modules_lists_test_files_as_dotted_names(tmp_path: Path) -> None:
    """Only test_*.py files count, named as JUnit names their classname."""
    _write(tmp_path, "tests/test_a.py")
    _write(tmp_path, "tests/sub/test_b.py")
    _write(tmp_path, "tests/helpers.py")
    assert base_tests.base_test_modules(tmp_path, ["tests"]) == ["tests.sub.test_b", "tests.test_a"]


def test_check_report_rejects_a_dtd(tmp_path: Path) -> None:
    """The report comes from the code under test; one carrying entity definitions is refused unparsed."""
    junit = tmp_path / "j.xml"
    junit.write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>')
    (problem,) = base_tests.check_report(junit, [])
    assert "contains a DTD" in problem


def test_check_report_rejects_malformed_xml(tmp_path: Path) -> None:
    """A truncated report is a failure, not a crash of the checker."""
    junit = tmp_path / "j.xml"
    junit.write_text('<?xml version="1.0"?><testsuites><testsuite><testcase')
    (problem,) = base_tests.check_report(junit, [])
    assert "not well-formed" in problem


def test_a_conftest_above_the_tests_is_dropped(trees: tuple[Path, Path, Path]) -> None:
    """A conftest.py at the root would apply to every base test, so the code under test cannot add one."""
    base, head, work = trees
    _write(head, "conftest.py", "import pytest\n")
    report = base_tests.assemble(base, head, work, ["tests"])
    assert not (work / "conftest.py").exists()
    assert "conftest.py" in report["dropped"]


def test_conftests_above_a_nested_protected_directory_are_dropped(tmp_path: Path) -> None:
    """For a protected directory deeper in the tree, every directory above it is cleared."""
    base, head, work = tmp_path / "base", tmp_path / "head", tmp_path / "work"
    _write(base, "pkg/tests/test_a.py", "# base\n")
    _write(head, "pkg/tests/test_a.py", "# base\n")
    _write(head, "conftest.py", "")
    _write(head, "pkg/conftest.py", "")
    _write(head, "src/conftest.py", "# not above the tests: left alone\n")
    report = base_tests.assemble(base, head, work, ["pkg/tests"])
    assert sorted(report["dropped"]) == ["conftest.py", "pkg/conftest.py"]
    assert (work / "src/conftest.py").exists()
