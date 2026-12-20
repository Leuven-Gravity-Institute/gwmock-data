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
    assert (work / "tests/sub_new/test_more.py").exists()
    assert "tests/test_new.py" in report["kept"]


def test_no_added_conftest_is_used(trees: tuple[Path, Path, Path]) -> None:
    """An added conftest.py is dropped wherever it is: its hooks would reach the base tests too.

    One in a wholly new directory is no exception, since a hook such as
    ``pytest_collection_modifyitems`` there sees every collected test.
    """
    base, head, work = trees
    report = base_tests.assemble(base, head, work, ["tests"])
    assert not (work / "tests/hdf5/conftest.py").exists()
    assert not (work / "tests/sub_new/conftest.py").exists()
    assert sorted(report["dropped"]) == ["tests/hdf5/conftest.py", "tests/sub_new/conftest.py"]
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
        "addopts = -q -m 'not slow'",
        "markers = ",
        "    slow: slow",
        "    unit: unit",
        "xfail_strict = true",
    ]


def test_base_test_modules_lists_test_files_as_dotted_names(tmp_path: Path) -> None:
    """Only test_*.py files count, named as JUnit names their classname."""
    _write(tmp_path, "tests/test_a.py")
    _write(tmp_path, "tests/sub/test_b.py")
    _write(tmp_path, "tests/helpers.py")
    assert base_tests.base_test_modules(tmp_path, ["tests"]) == ["tests.sub.test_b", "tests.test_a"]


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


def _junit(path: Path, cases: str) -> Path:
    path.write_text(f'<?xml version="1.0"?><testsuites><testsuite>{cases}</testsuite></testsuites>')
    return path


def test_read_report_classifies_each_case(tmp_path: Path) -> None:
    """A case is failed (failure or error), skipped, or passed; a repeated case keeps its worse outcome."""
    junit = _junit(
        tmp_path / "j.xml",
        '<testcase classname="tests.test_a" name="ok"/>'
        '<testcase classname="tests.test_a" name="bad"><failure/></testcase>'
        '<testcase classname="tests.test_a" name="broken"><error/></testcase>'
        '<testcase classname="tests.test_a" name="skip"><skipped/></testcase>'
        '<testcase classname="tests.test_a" name="twice"/>'
        '<testcase classname="tests.test_a" name="twice"><skipped/></testcase>',
    )
    outcomes, problems = base_tests.read_report(junit)
    assert problems == []
    assert outcomes == {
        "tests.test_a::ok": "passed",
        "tests.test_a::bad": "failed",
        "tests.test_a::broken": "failed",
        "tests.test_a::skip": "skipped",
        "tests.test_a::twice": "skipped",
    }


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, "no JUnit report"),
        ('<?xml version="1.0"?><testsuites><testsuite></testsuite></testsuites>', "holds no test cases"),
        ('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>', "contains a DTD"),
        ('<?xml version="1.0"?><testsuites><testsuite><testcase', "not well-formed"),
    ],
    ids=["missing", "empty", "dtd", "truncated"],
)
def test_read_report_voids_an_unusable_report(tmp_path: Path, content: str | None, expected: str) -> None:
    """A report that is missing, empty, carries a DTD or is truncated yields no outcomes and one problem."""
    junit = tmp_path / "j.xml"
    if content is not None:
        junit.write_text(content)
    outcomes, problems = base_tests.read_report(junit)
    assert outcomes == {}
    assert len(problems) == 1
    assert expected in problems[0]


def test_compare_accepts_the_same_results_plus_new_tests() -> None:
    """Passing everything the reference passed, plus new passing tests, is a pass."""
    reference = {"t::a": "passed", "t::b": "skipped"}
    candidate = {"t::a": "passed", "t::b": "skipped", "t::new": "passed"}
    assert base_tests.compare(reference, candidate) == []


def test_compare_rejects_a_reference_pass_skipped_against_the_candidate() -> None:
    """A test that passes on the base branch but is skipped against the code under test fails the check."""
    (problem,) = base_tests.compare({"t::a": "passed"}, {"t::a": "skipped"})
    assert "skipped against the code under test: t::a" in problem


def test_compare_rejects_a_reference_pass_that_did_not_run() -> None:
    """A test that passes on the base branch and is absent (deselected, never collected) fails the check."""
    (problem,) = base_tests.compare({"t::a": "passed", "t::b": "passed"}, {"t::b": "passed"})
    assert "did not run against the code under test: t::a" in problem


def test_compare_rejects_any_failure_including_new_tests() -> None:
    """A failed or errored case fails the check, whether or not the reference run had it."""
    (problem,) = base_tests.compare({"t::a": "passed"}, {"t::a": "passed", "t::new": "failed"})
    assert problem == "1 test(s) failed or errored: t::new"


def test_compare_names_at_most_ten_tests() -> None:
    """Long lists are cut to ten names and a count, so the log stays readable."""
    reference = {f"t::{i:02d}": "passed" for i in range(12)}
    (problem,) = base_tests.compare(reference, {})
    assert problem.startswith("12 test(s)")
    assert problem.endswith("t::09, and 2 more")


def test_missing_modules_matches_classname_prefixes() -> None:
    """A module counts as present through any case whose classname is it or a class inside it."""
    outcomes = {"tests.test_a::x": "passed", "tests.sub.test_b.TestX::y": "passed", "tests.test_ab::z": "passed"}
    expected = ["tests.test_a", "tests.sub.test_b", "tests.test_c"]
    assert base_tests.missing_modules(outcomes, expected) == ["tests.test_c"]


def _run(tmp_path: Path, name: str, status: int, cases: str) -> tuple[int, Path]:
    return status, _junit(tmp_path / f"{name}.xml", cases)


def test_judge_passes_a_candidate_matching_the_reference(tmp_path: Path) -> None:
    """Both runs green with the same cases: no problems."""
    cases = '<testcase classname="tests.test_a" name="x"/>'
    outcomes, problems = base_tests.judge_reference(*_run(tmp_path, "r", 0, cases), ["tests.test_a"])
    assert problems == []
    assert base_tests.judge_candidate(outcomes, *_run(tmp_path, "c", 0, cases)) == []


def test_judge_fails_an_all_skipped_candidate_that_exits_zero(tmp_path: Path) -> None:
    """The bypass of an added hook that skips every test: pytest exits 0, but the check fails."""
    reference = {"tests.test_a::x": "passed"}
    candidate = _run(tmp_path, "c", 0, '<testcase classname="tests.test_a" name="x"><skipped/></testcase>')
    (problem,) = base_tests.judge_candidate(reference, *candidate)
    assert "skipped against the code under test: tests.test_a::x" in problem


def test_judge_reports_a_nonzero_candidate_status_first(tmp_path: Path) -> None:
    """Pytest's own status is reported, ahead of the per-test problems."""
    reference = {"tests.test_a::x": "passed"}
    candidate = _run(tmp_path, "c", 1, '<testcase classname="tests.test_a" name="x"><failure/></testcase>')
    problems = base_tests.judge_candidate(reference, *candidate)
    assert problems == ["pytest exited with status 1", "1 test(s) failed or errored: tests.test_a::x"]


def test_judge_fails_when_the_reference_run_is_not_green(tmp_path: Path) -> None:
    """With the base branch failing its own tests there is nothing to judge against, so the check fails."""
    reference = _run(tmp_path, "r", 1, '<testcase classname="tests.test_a" name="x"><failure/></testcase>')
    _, (problem,) = base_tests.judge_reference(*reference, ["tests.test_a"])
    assert problem.startswith("reference run: the base branch's tests do not pass on the base branch itself")


def test_judge_fails_when_the_reference_run_misses_a_module(tmp_path: Path) -> None:
    """A reference run without results from a base module cannot vouch for it."""
    reference = _run(tmp_path, "r", 0, '<testcase classname="tests.test_a" name="x"/>')
    _, (problem,) = base_tests.judge_reference(*reference, ["tests.test_a", "tests.test_b"])
    assert problem == "reference run: the reference run has no results from base test module(s): tests.test_b"


def test_judge_fails_without_a_candidate_report(tmp_path: Path) -> None:
    """A candidate run that ends before pytest writes its report fails, whatever its status."""
    (problem,) = base_tests.judge_candidate({"tests.test_a::x": "passed"}, 0, tmp_path / "absent.xml")
    assert "no JUnit report" in problem


def _fake_runs(monkeypatch: pytest.MonkeyPatch, reference_cases: str, candidate) -> list[str]:
    """Replace run_pytest: the reference run writes *reference_cases*; the candidate run calls *candidate*."""
    calls: list[str] = []

    def fake(tree: Path, config: dict, env: dict) -> tuple[int, Path]:
        calls.append(tree.name)
        junit = tree / "base-tests-junit.xml"
        if tree.name == "reference":
            _junit(junit, reference_cases)
            return 0, junit
        return candidate(tree, junit)

    monkeypatch.setattr(base_tests, "run_pytest", fake)
    return calls


def test_run_compares_with_the_reference_as_read_before_the_candidate_ran(
    trees: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code under test that rewrites the reference report afterwards does not change the verdict."""
    base, head, work = trees
    names = [f"tests.test_{m}" for m in ("a", "b")]
    passing = "".join(f'<testcase classname="{n}" name="x"/>' for n in names)
    skipped = "".join(f'<testcase classname="{n}" name="x"><skipped/></testcase>' for n in names)

    def candidate(tree: Path, junit: Path) -> tuple[int, Path]:
        _junit(tree.parent / "reference" / "base-tests-junit.xml", skipped)
        _junit(junit, skipped)
        return 0, junit

    calls = _fake_runs(monkeypatch, passing, candidate)
    monkeypatch.setattr(base_tests, "base_test_modules", lambda base, protected: names)
    assert base_tests.run(base, head, work) == 1
    assert calls == ["reference", "candidate"]


def test_run_stops_before_the_candidate_when_the_reference_is_red(
    trees: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing to judge against, the code under test is not run at all."""
    base, head, work = trees
    calls = _fake_runs(monkeypatch, '<testcase classname="tests.test_a" name="x"><failure/></testcase>', None)
    assert base_tests.run(base, head, work) == 1
    assert calls == ["reference"]


@pytest.mark.parametrize("inside", ["base", "head"])
def test_run_refuses_a_work_directory_inside_a_checkout(trees: tuple[Path, Path, Path], inside: str) -> None:
    """Copying a checkout into a directory inside itself would never end."""
    base, head, _ = trees
    work = {"base": base, "head": head}[inside] / "work"
    with pytest.raises(ValueError, match="must not be inside the checkout"):
        base_tests.run(base, head, work)
    assert not work.exists()


def test_main_reports_a_usage_problem_without_a_traceback(
    trees: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A work directory inside a checkout is a usage error: status 2 and one line saying why."""
    base, head, _ = trees
    assert base_tests.main(["--base", str(base), "--head", str(head), "--work", str(head / "work")]) == 2
    assert capsys.readouterr().err.startswith("error: work directory")


def test_run_resolves_a_symlinked_work_directory_into_a_checkout(trees: tuple[Path, Path, Path]) -> None:
    """A work path that reaches a checkout through a symlink is refused too, not only one from main()."""
    base, head, _ = trees
    link = base.parent / "link-to-head"
    link.symlink_to(head, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be inside the checkout"):
        base_tests.run(base, head, link / "work")
    assert not (head / "work").exists()
