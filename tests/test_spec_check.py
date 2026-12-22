"""Tests for scripts/spec_check.py, which requires every weakening of the checks to be declared."""

from __future__ import annotations

import ast
import copy
import json
import re
import shutil
import subprocess
import symtable
import sys
import tomllib
from pathlib import Path

import pytest
import spec_check

TEST_FILE = """\
import numpy as np
import pytest

POSITION_TOLERANCE = 1e-9


def _close(a, b):
    assert np.allclose(a, b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_grid(n):
    assert n > 0
    np.testing.assert_allclose(n, int(n), atol=0.0)
    with pytest.raises(ValueError):
        raise ValueError


class TestSplit:
    def test_split(self):
        assert self is not None
"""

PYPROJECT = """\
[tool.ruff]
line-length = 120

[tool.coverage.report]
fail_under = 90

[dependency-groups]
dev = ["pytest>=9", "h5py>=3.16; python_version < '3.15'"]
"""

WORKFLOW = """\
jobs:
    test:
        steps:
            - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803 # v6
            - run: pytest
"""

PRE_COMMIT = """\
repos:
    - repo: https://github.com/astral-sh/ruff-pre-commit
      rev: v0.17.8
      hooks:
          - id: ruff
"""


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def trees(tmp_path: Path) -> tuple[Path, Path]:
    """A base and a head checkout, identical until a test changes the head."""
    base, head = tmp_path / "base", tmp_path / "head"
    for root in (base, head):
        _write(root, "pyproject.toml", PYPROJECT)
        _write(root, "src/pkg/__init__.py", "VALUE = 1  # noqa: E501\n")
        _write(root, "src/pkg/data.txt", "data\n")
        _write(root, "tests/test_grid.py", TEST_FILE)
        _write(root, "tests/spec_changes.toml", "# record\n")
        _write(root, ".github/workflows/ci.yml", WORKFLOW)
        _write(root, ".pre-commit-config.yaml", PRE_COMMIT)
    return base, head


def _items(trees: tuple[Path, Path]) -> list[str]:
    base, head = trees
    return spec_check.find_items(base, head, spec_check.load_config({}))


def _edit(trees: tuple[Path, Path], relative: str, old: str, new: str) -> None:
    path = trees[1] / relative
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))


# --- each kind of item, and the unweakened change beside it ----------------------------------------


def test_an_unchanged_tree_has_no_items(trees: tuple[Path, Path]) -> None:
    """An unchanged tree has no items."""
    assert _items(trees) == []


def test_a_removed_test_is_an_item(trees: tuple[Path, Path]) -> None:
    """A removed test is an item."""
    _edit(trees, "tests/test_grid.py", "    def test_split(self):\n        assert self is not None\n", "    pass\n")
    assert _items(trees) == ["test-removed: tests/test_grid.py::TestSplit.test_split"]


def test_a_renamed_test_is_an_item_and_an_added_test_is_not(trees: tuple[Path, Path]) -> None:
    """A renamed test is an item and an added test is not."""
    _edit(trees, "tests/test_grid.py", "def test_split(self)", "def test_split_renamed(self)")
    _write(trees[1], "tests/test_new.py", "def test_new():\n    assert True\n")
    assert _items(trees) == ["test-removed: tests/test_grid.py::TestSplit.test_split"]


def test_a_deleted_test_file_lists_each_of_its_tests(trees: tuple[Path, Path]) -> None:
    """A deleted test file lists each of its tests."""
    (trees[1] / "tests/test_grid.py").unlink()
    assert _items(trees) == [
        "assert-removed: tests/test_grid.py::_close",
        "test-removed: tests/test_grid.py::TestSplit.test_split",
        "test-removed: tests/test_grid.py::test_grid",
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("    assert n > 0\n", ""),
        ("    np.testing.assert_allclose(n, int(n), atol=0.0)\n", ""),
        ("    with pytest.raises(ValueError):\n        raise ValueError\n", ""),
    ],
    ids=["assert", "assert-call", "raises"],
)
def test_a_removed_assertion_is_an_item(trees: tuple[Path, Path], old: str, new: str) -> None:
    """A removed assertion is an item."""
    _edit(trees, "tests/test_grid.py", old, new)
    items = _items(trees)
    assert "assert-removed: tests/test_grid.py::test_grid" in items


def test_a_replaced_or_added_assertion_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A replaced or added assertion is not an item."""
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", "    assert n >= 1\n    assert n < 4\n")
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("old", "new", "where"),
    [
        ("    assert n > 0\n", "    assert True\n", "test_grid"),
        ("    assert n > 0\n", '    assert (n > 0, "n must be positive")\n', "test_grid"),
        ("    assert n > 0\n", "    assert n > 0 or True\n", "test_grid"),
        ("    assert n > 0\n", "    assert not None\n", "test_grid"),
        ("    assert n > 0\n", "    assert n is n\n", "test_grid"),
        ("int(n), atol=0.0)", "n, atol=0.0)", "test_grid"),
        ("assert self is not None", "self.assertTrue(True)", "TestSplit.test_split"),
        ("assert self is not None", "self.assertEqual(1, 1)", "TestSplit.test_split"),
        ("int(n), atol=0.0)", "actual=n, desired=n, atol=0.0)", "test_grid"),
        ("assert self is not None", "self.assertEqual(first=1, second=1)", "TestSplit.test_split"),
        ("assert self is not None", "self.assertTrue(expr=True)", "TestSplit.test_split"),
        ("assert self is not None", "self.assertIs(None, None)", "TestSplit.test_split"),
        ("assert self is not None", "self.assertIs(self, self)", "TestSplit.test_split"),
        ("    assert n > 0\n", "    assert [1, *n]\n", "test_grid"),
    ],
    ids=[
        "true",
        "tuple",
        "or-true",
        "not-none",
        "same-sides",
        "same-arguments",
        "true-helper",
        "equal-constants",
        "keyword-arguments",
        "keyword-constants",
        "keyword-truth",
        "same-singleton",
        "same-object",
        "unpacked-with-element",
    ],
)
def test_an_assertion_replaced_by_one_that_cannot_fail_is_an_item(
    trees: tuple[Path, Path], old: str, new: str, where: str
) -> None:
    """An assertion that holds whatever the code does is not counted, so swapping one in is an item."""
    _edit(trees, "tests/test_grid.py", old, new)
    assert _items(trees) == [f"assert-removed: tests/test_grid.py::{where}"]


@pytest.mark.parametrize(
    "new",
    [
        "    assert (n > 0)\n",
        "    assert n > 0 or n < 0\n",
        "    assert int(n) == int(n)\n",
        "    assert n == 1 or n != 1 and n > 0\n",
        "    assert ()\n",
        "    assert n[0] == n[0]\n",
        "    assert n.real == n.real\n",
        "    assert [*n]\n",
        "    assert (*n,)\n",
        "    assert {**n}\n",
    ],
    ids=[
        "parenthesised",
        "or-of-conditions",
        "same-calls",
        "mixed",
        "empty-tuple",
        "same-subscript",
        "same-attribute",
        "unpacked-list",
        "unpacked-tuple",
        "unpacked-dict",
    ],
)
def test_an_assertion_that_can_fail_still_counts(trees: tuple[Path, Path], new: str) -> None:
    """Parentheses, calls compared with themselves and conditions that can be false still count."""
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", new)
    assert _items(trees) == []


@pytest.mark.parametrize(
    "call",
    [
        "mock.assert_called_once_with(1)",
        "mock.assert_called_with(n, n)",
        "self.assertFalse(True)",
        "mock.assertEqual(n, n)",
        "assert_allclose(n, n)",
        "self.assertIs([], [])",
        "self.assertIs(1, 1.0)",
        "self.assertIs(0, False)",
        "self.assertEqual(**n)",
    ],
)
def test_an_assert_helper_that_can_fail_still_counts(trees: tuple[Path, Path], call: str) -> None:
    """A mock's call check compares with the calls made, not its arguments, so removing one is an item."""
    for root in trees:
        _write(root, "tests/test_mock.py", f"def test_mock(mock, n, self):\n    {call}\n    assert n\n")
    _write(trees[1], "tests/test_mock.py", "def test_mock(mock, n, self):\n    assert n\n")
    assert _items(trees) == ["assert-removed: tests/test_mock.py::test_mock"]


@pytest.mark.parametrize(
    ("header", "call", "items"),
    [
        ("import numpy as np\n", "np.testing.assert_allclose(n, n, equal_nan=False)", ["assert-removed"]),
        ("import numpy as np\n", "np.testing.assert_allclose(n, n, equal_nan=True)", []),
        (
            "from numpy.testing import assert_allclose\n\n\ndef assert_allclose(a, b):\n    pass\n",
            "assert_allclose(n, n)",
            ["assert-removed"],
        ),
        ("import numpy as np\n\nnp = object()\n", "np.testing.assert_allclose(n, n)", ["assert-removed"]),
        ("import numpy.testing as npt\n", "npt.assert_allclose(n, n)", []),
        ("import numpy as np\n\n\ndef other(np):\n    pass\n", "np.testing.assert_allclose(n, n)", []),
        (
            "from numpy.testing import assert_allclose\n\n\ndef other():\n    for assert_allclose in []:\n        pass\n",
            "assert_allclose(n, n)",
            [],
        ),
        ("import numpy as np\n\nnp = np\n", "np.testing.assert_allclose(n, n)", []),
        ("import numpy as np\n\n\nclass C:\n    np = 1\n", "np.testing.assert_allclose(n, n)", []),
        (
            "import numpy as np\n\n\ndef other():\n    global np\n    np = 1\n",
            "np.testing.assert_allclose(n, n)",
            ["assert-removed"],
        ),
        (
            "import numpy as np\n\n\ndef other(value=(np := 1)):\n    pass\n",
            "np.testing.assert_allclose(n, n)",
            ["assert-removed"],
        ),
        (
            "import numpy as np\n\n\ndef other():\n    global np\n    return np\n",
            "np.testing.assert_allclose(n, n)",
            [],
        ),
        ("import numpy as np\n\nother = lambda np: np\n", "np.testing.assert_allclose(n, n)", []),
        ("import numpy as np\n", "(lambda np: np.testing.assert_allclose(n, n))(n)", ["assert-removed"]),
        ("import numpy as np\n", "f = (lambda x: np, lambda np: np.testing.assert_allclose(n, n))", ["assert-removed"]),
        ("import numpy as np\n", "f = (lambda np: np, lambda x: np.testing.assert_allclose(n, n))", []),
        ("import numpy as np\n", "f = (lambda x: x, lambda x: np.testing.assert_allclose(n, n))", []),
    ],
    ids=[
        "equal-nan-false",
        "equal-nan-true",
        "local-helper",
        "rebound-module",
        "imported-alias",
        "argument-of-other-function",
        "loop-variable-of-other-function",
        "same-name-assignment",
        "class-attribute",
        "global-rebinding",
        "walrus-in-module-default",
        "global-read-only",
        "lambda-argument-elsewhere",
        "lambda-argument",
        "same-line-lambdas-binding-second",
        "same-line-lambdas-binding-first",
        "same-line-lambdas-binding-neither",
    ],
)
def test_an_imported_helper_counts_unless_it_cannot_fail(
    trees: tuple[Path, Path], header: str, call: str, items: list[str]
) -> None:
    """A NaN-rejecting comparison, or a helper the module defines itself, can fail, so removing it is an item."""
    body = f"\n\ndef test_helper(n):\n    {call}\n    assert n\n"
    for root in trees:
        _write(root, "tests/test_helper.py", header + body)
    _write(trees[1], "tests/test_helper.py", header + body.replace(f"    {call}\n", ""))
    assert _items(trees) == [f"{item}: tests/test_helper.py::test_helper" for item in items]


@pytest.mark.parametrize(
    "binding",
    [
        "    np = object()\n",
        "    for np in [object()]:\n        pass\n",
        "    with n as np:\n        pass\n",
        "    np = np\n",
        "    def check(value=(np := object())):\n        pass\n",
        "    match n:\n        case {**np}:\n            pass\n",
    ],
    ids=["assignment", "loop", "with", "same-name-assignment", "walrus-in-default", "match-mapping-rest"],
)
def test_a_helper_name_the_test_itself_binds_still_counts(trees: tuple[Path, Path], binding: str) -> None:
    """A test that binds the helper's name itself, wherever in its body, calls whatever it bound."""
    header = "import numpy as np\n\n\ndef test_helper(n):\n"
    body = f"{binding}    def inner():\n        np.testing.assert_allclose(n, n)\n    inner()\n    assert n\n"
    for root in trees:
        _write(root, "tests/test_helper.py", header + body)
    _write(
        trees[1],
        "tests/test_helper.py",
        header + body.replace("        np.testing.assert_allclose(n, n)\n", "        pass\n"),
    )
    assert _items(trees) == ["assert-removed: tests/test_helper.py::test_helper.inner"]


@pytest.mark.parametrize(
    ("line", "count"),
    [
        ("f = (lambda x: np, lambda np: np.testing.assert_allclose(n, n))", 2),
        ("f = (lambda np: np, lambda x: np.testing.assert_allclose(n, n))", 1),
    ],
    ids=["binding-second", "binding-first"],
)
def test_scopes_on_one_line_are_matched_to_their_own_symbol_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, count: int
) -> None:
    """Two lambdas on one line are told apart by their tables' identities, not by wrapper addresses.

    ``get_children`` may give a new wrapper object for the same table on another call, sometimes at
    a freed wrapper's address. Here every call gives fresh copies, all kept alive, so a match by
    address would take the first lambda's table for both.
    """
    kept = []
    children = symtable.SymbolTable.get_children

    def keep(table: symtable.SymbolTable) -> list[symtable.SymbolTable]:
        found = [copy.copy(child) for child in children(table)]
        kept.extend(found)
        return found

    monkeypatch.setattr(symtable.SymbolTable, "get_children", keep)
    path = tmp_path / "test_lambdas.py"
    path.write_text(f"import numpy as np\n\n\ndef test_helper(n):\n    {line}\n    assert n\n")
    assert spec_check.scan_tests(path, "test_lambdas.py").functions["test_helper"].asserts == count


def test_an_assertion_that_could_not_fail_can_be_removed(trees: tuple[Path, Path]) -> None:
    """Removing an assertion that could never fail is not an item."""
    for root in trees:
        _write(root, "tests/test_extra.py", "def test_extra():\n    assert True\n    assert 1 + 1 == 2\n")
    _write(trees[1], "tests/test_extra.py", "def test_extra():\n    assert 1 + 1 == 2\n")
    assert _items(trees) == []


def test_a_tolerance_removed_with_its_assertion_is_part_of_that_item(trees: tuple[Path, Path]) -> None:
    """Removing an assertion that carried a tolerance gives one item, not one per tolerance."""
    _edit(trees, "tests/test_grid.py", "    np.testing.assert_allclose(n, int(n), atol=0.0)\n", "")
    assert _items(trees) == ["assert-removed: tests/test_grid.py::test_grid"]


def test_a_tolerance_loosened_beside_a_removed_assertion_is_still_an_item(trees: tuple[Path, Path]) -> None:
    """A raised tolerance is reported even when the same function also lost an assertion."""
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", "")
    _edit(trees, "tests/test_grid.py", "atol=0.0)", "atol=1e-3)")
    assert _items(trees) == [
        "assert-removed: tests/test_grid.py::test_grid",
        "tolerance-loosened: tests/test_grid.py::test_grid atol",
    ]


@pytest.fixture
def two_tolerances(trees: tuple[Path, Path]) -> tuple[Path, Path]:
    """A test with two assertions that each set ``atol``, on both sides."""
    for root in trees:
        _write(
            root,
            "tests/test_two.py",
            "import numpy as np\n\n\ndef test_two():\n"
            "    assert np.allclose(1, 1, atol=1e-12)\n"
            "    assert np.allclose(2, 2, atol=1e-12)\n",
        )
    return trees


def test_a_tolerance_raised_beside_a_removed_assertion_is_an_item(two_tolerances: tuple[Path, Path]) -> None:
    """Removing one assertion does not hide a raised tolerance on the other."""
    _edit(two_tolerances, "tests/test_two.py", "    assert np.allclose(1, 1, atol=1e-12)\n", "")
    _edit(two_tolerances, "tests/test_two.py", "atol=1e-12)", "atol=1e-3)")
    assert _items(two_tolerances) == [
        "assert-removed: tests/test_two.py::test_two",
        "tolerance-loosened: tests/test_two.py::test_two atol",
    ]


def test_a_tolerance_kept_beside_a_removed_assertion_is_not_an_item(two_tolerances: tuple[Path, Path]) -> None:
    """Removing one assertion while the other keeps its tolerance is only the removal."""
    _edit(two_tolerances, "tests/test_two.py", "    assert np.allclose(1, 1, atol=1e-12)\n", "")
    assert _items(two_tolerances) == ["assert-removed: tests/test_two.py::test_two"]


def _two_calls(trees: tuple[Path, Path], base: str, head: str) -> list[str]:
    """The items of a test whose two-assertion body *base* becomes *head*."""
    for root, body in zip(trees, (base, head), strict=True):
        _write(root, "tests/test_two.py", "import numpy as np\n\n\ndef test_two(x, y):\n" + body)
    return _items(trees)


def test_a_tolerance_is_compared_with_its_own_call(trees: tuple[Path, Path]) -> None:
    """Removing the assertion with the larger tolerance does not hide raising the smaller one."""
    base = "    assert np.allclose(x, 1, atol=1e-3)\n    assert np.allclose(y, 2, atol=1e-9)\n"
    assert _two_calls(trees, base, "    assert np.allclose(y, 2, atol=1e-6)\n") == [
        "assert-removed: tests/test_two.py::test_two",
        "tolerance-loosened: tests/test_two.py::test_two atol",
    ]


def test_tolerances_of_calls_edited_in_place_are_compared_in_order(trees: tuple[Path, Path]) -> None:
    """Editing both assertions' arguments while keeping their tolerances is not an item."""
    base = "    assert np.allclose(x, 1, atol=1e-3)\n    assert np.allclose(y, 2, atol=1e-9)\n"
    head = "    assert np.allclose(x + 0, 1, atol=1e-3)\n    assert np.allclose(y + 0, 2, atol=1e-9)\n"
    assert _two_calls(trees, base, head) == []
    head = "    assert np.allclose(x + 0, 1, atol=1e-3)\n    assert np.allclose(y + 0, 2, atol=1e-6)\n"
    assert _two_calls(trees, base, head) == ["tolerance-loosened: tests/test_two.py::test_two atol"]


def test_a_tightened_number_beside_an_unchanged_expression_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A tolerance that is not a number does not stop the number beside it from being lowered."""
    base = "    assert np.allclose(x, 1, atol=TOL)\n    assert np.allclose(y, 2, atol=1e-6)\n"
    head = "    assert np.allclose(x, 1, atol=TOL)\n    assert np.allclose(y, 2, atol=1e-9)\n"
    assert _two_calls(trees, base, head) == []


@pytest.mark.parametrize(
    ("head", "items"),
    [
        ("    assert np.allclose(x, y, atol=1e-6)\n", ["tolerance-loosened: tests/test_two.py::test_two atol"]),
        ("    assert np.allclose(x, y, atol=1e-3)\n", []),
        ("    assert np.allclose(x, y, atol=1e-9)\n", []),
    ],
    ids=["raised-survivor", "kept-looser", "kept-tighter"],
)
def test_identical_calls_losing_one_compare_the_survivor_with_the_tightest(
    trees: tuple[Path, Path], head: str, items: list[str]
) -> None:
    """A surviving identical call keeps a value it had, or goes no higher than the tightest."""
    base = "    assert np.allclose(x, y, atol=1e-3)\n    assert np.allclose(x, y, atol=1e-9)\n"
    assert _two_calls(trees, base, head) == ["assert-removed: tests/test_two.py::test_two", *items]


def test_an_added_assertion_beside_an_edited_one_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """Editing a call's arguments while adding an assertion with a looser tolerance is not an item."""
    base = "    assert np.allclose(x, 1, atol=1e-3)\n    assert np.allclose(y, 2, atol=1e-9)\n"
    head = (
        "    assert np.allclose(x, 1, atol=1e-3)\n    assert np.allclose(y + 0, 2, atol=1e-9)\n"
        "    assert np.allclose(x, 3, atol=1e-2)\n"
    )
    assert _two_calls(trees, base, head) == []
    head = head.replace("y + 0, 2, atol=1e-9", "y + 0, 2, atol=1e-6")
    assert _two_calls(trees, base, head) == ["tolerance-loosened: tests/test_two.py::test_two atol"]


def test_an_edited_call_is_compared_with_the_call_it_resembles(trees: tuple[Path, Path]) -> None:
    """An edited call taking the value of another, removed call is still a raised tolerance."""
    base = "    assert np.allclose(x, 1, atol=1e-9)\n    assert np.allclose(y, 2, atol=1e-6)\n"
    head = "    assert np.allclose(x + 0, 1, atol=1e-6)\n"
    assert _two_calls(trees, base, head) == [
        "assert-removed: tests/test_two.py::test_two",
        "tolerance-loosened: tests/test_two.py::test_two atol",
    ]
    head = "    assert np.allclose(y + 0, 2, atol=1e-6)\n"
    assert _two_calls(trees, base, head) == ["assert-removed: tests/test_two.py::test_two"]


def test_a_tolerance_dropped_from_a_kept_call_beside_an_added_one_is_an_item(trees: tuple[Path, Path]) -> None:
    """A call that keeps its place but loses its tolerance is not paired with an added call."""
    base = "    assert np.allclose(x, y, atol=0.0)\n"
    head = "    assert np.allclose(x, y)\n    assert np.allclose(x, 2, atol=0.0)\n"
    assert _two_calls(trees, base, head) == ["tolerance-loosened: tests/test_two.py::test_two atol"]


def _added_keyword(trees: tuple[Path, Path], base: str, head: str) -> list[str]:
    """The items of a test whose body *base* becomes *head*, with numpy and pytest imported."""
    for root, body in zip(trees, (base, head), strict=True):
        _write(
            root,
            "tests/test_two.py",
            "import numpy as np\nimport pytest\nfrom numpy import allclose as ac\n\n\n"
            "def test_two(x, y, opts, more, close, make, TOL):\n" + body,
        )
    return _items(trees)


@pytest.mark.parametrize(
    ("base", "head", "keys"),
    [
        ("np.allclose(x, y, atol=0.0)", "np.allclose(x, y, atol=0.0, rtol=1e-3)", ["rtol"]),
        ("np.testing.assert_allclose(x, y)", "np.testing.assert_allclose(x, y, atol=1e-12)", ["atol"]),
        ("x == pytest.approx(y)", "x == pytest.approx(y, abs=1e-3)", ["abs"]),
        ("np.allclose(x, y)", "np.allclose(x, y, rtol=TOL)", ["rtol"]),
        ("close(x, y)", "close(x, y, atol=1e-9)", ["atol"]),
        ("np.allclose(x, y)", "np.allclose(x, y + 0, rtol=1e-3)", ["rtol"]),
        ("np.allclose(x, y)", "np.allclose(x, y, **opts)", ["atol", "rtol"]),
        ("np.allclose(x, y, atol=0.0, **{})", 'np.allclose(x, y, atol=0.0, **{}, **{"rtol": 1e-3})', ["rtol"]),
        ("np.allclose(x, y, **opts)", "np.allclose(x, y, rtol=1e-3, **opts)", ["rtol"]),
        ("np.allclose(x, y, **opts)", "np.allclose(x, y, **more)", ["atol", "rtol"]),
        ("np.allclose(x, y, **opts)", "np.allclose(x, y)", ["atol", "rtol"]),
        ("np.allclose(x, y)", "ac(x, y, rtol=1e-3)", ["rtol"]),
        ("np.allclose(x, y)", "np.isclose(x, y, rtol=1e-3).all()", ["rtol"]),
    ],
    ids=[
        "beside-another",
        "assert-allclose",
        "approx-abs",
        "not-a-number",
        "unknown-function",
        "edited",
        "mapping",
        "second-mapping",
        "beside-a-mapping",
        "other-mapping",
        "mapping-dropped",
        "aliased",
        "renamed",
    ],
)
def test_a_tolerance_added_to_a_kept_call_is_compared_with_the_default(
    trees: tuple[Path, Path], base: str, head: str, keys: list[str]
) -> None:
    """A tolerance a call gains replaces the function's default, and is an item when looser."""
    items = _added_keyword(trees, f"    assert {base}\n", f"    assert {head}\n")
    assert items == [f"tolerance-loosened: tests/test_two.py::test_two {key}" for key in keys]


def test_a_tolerance_added_to_one_of_two_identical_calls_is_an_item(trees: tuple[Path, Path]) -> None:
    """A copy of a call that gains the tolerance the other copy has is still compared with the default."""
    base = "    assert np.allclose(x, y, rtol=1e-3)\n    assert np.allclose(x, y)\n"
    head = "    assert np.allclose(x, y, rtol=1e-3)\n    assert np.allclose(x, y, rtol=1e-3)\n"
    assert _added_keyword(trees, base, head) == ["tolerance-loosened: tests/test_two.py::test_two rtol"]


@pytest.mark.parametrize(
    ("base", "head"),
    [
        ("np.allclose(x, y, atol=0.0)", "np.allclose(x, y, atol=0.0, rtol=1e-9)"),
        ("np.allclose(x, y)", "np.allclose(x, y, rtol=1e-5)"),
        ("np.testing.assert_allclose(x, y)", "np.testing.assert_allclose(x, y, atol=0)"),
        ("x == pytest.approx(y)", "x == pytest.approx(y, rel=1e-9)"),
        ("np.allclose(x, y)", "np.allclose(x, y + 0)"),
        ("np.allclose(x, y, **opts)", "np.allclose(x, y, **opts)"),
        ("np.allclose(x, y, **opts)", "np.allclose(x + 0, y, **opts)"),
        ("make(x, **opts)", "make(x)"),
        ("np.allclose(x, y)", "ac(x, y, rtol=1e-5)"),
    ],
    ids=[
        "stricter",
        "the-default",
        "assert-allclose-zero",
        "approx-rel",
        "edited-without",
        "mapping-kept",
        "mapping-kept-on-edit",
        "mapping-dropped-unknown-function",
        "aliased-default",
    ],
)
def test_a_tolerance_added_no_looser_than_the_default_is_not_an_item(
    trees: tuple[Path, Path], base: str, head: str
) -> None:
    """A tolerance a call gains no looser than its default, or mappings it keeps, is not an item.

    Dropping a mapping from a function whose defaults are not known is not followed either.
    """
    assert _added_keyword(trees, f"    assert {base}\n", f"    assert {head}\n") == []


@pytest.mark.parametrize(
    ("old", "new", "items"),
    [
        ("opts = {}", 'opts = {"rtol": 1e-3}', ["rtol"]),
        ("opts = dict()", "opts = dict(rtol=1e-3)", ["rtol"]),
        ('opts = {"rtol": 1e-9}', 'opts = {"rtol": 1e-3}', ["rtol"]),
        ('opts = {"rtol": 1e-9}', "opts = {}", ["rtol"]),
        ('opts = {"rtol": 1e-3}', 'opts = {"rtol": 1e-9}', []),
        ('opts = {"a": 1}', 'opts = {"a": 2, "b": 3}', []),
        ("opts = {**more}", 'opts = {**more, "rtol": 1e-3}', ["rtol"]),
        ("more = {}\n    opts = {**more}", 'more = {"rtol": 1e-3}\n    opts = {**more}', ["rtol"]),
        ("opts = {}", "opts = {make: 1e-3}", ["abs", "atol", "rel", "rtol"]),
        ("opts = {}", 'opts = {k: v for k, v in [("rtol", 1e-3)]}', ["abs", "atol", "rel", "rtol"]),
    ],
    ids=[
        "key-added",
        "keyword-added",
        "raised",
        "removed",
        "lowered",
        "other-keys",
        "merged",
        "through-another-mapping",
        "computed-key",
        "comprehension",
    ],
)
def test_a_tolerance_in_a_mapping_passed_elsewhere_is_compared(
    trees: tuple[Path, Path], old: str, new: str, items: list[str]
) -> None:
    """A mapping bound to a name and passed as ``**opts`` is followed like a call that sets it."""
    call = "    assert np.allclose(x, y, atol=0.0, **opts)\n"
    found = _added_keyword(trees, f"    {old}\n{call}", f"    {new}\n{call}")
    assert found == [f"tolerance-loosened: tests/test_two.py::test_two {key}" for key in items]


@pytest.mark.parametrize(
    ("helper", "call", "where"),
    [
        ("@pytest.fixture\ndef opts():\n    return {}", "**opts", "tests/conftest.py::opts"),
        ("def make():\n    return {}", "**make()", "tests/conftest.py::make"),
    ],
    ids=["fixture", "helper"],
)
def test_a_tolerance_in_a_mapping_returned_from_another_file_is_compared(
    trees: tuple[Path, Path], helper: str, call: str, where: str
) -> None:
    """A fixture or helper whose mapping a test in another file passes as ``**name`` is followed."""
    for root in trees:
        _write(
            root,
            "tests/test_two.py",
            f"import numpy as np\n\n\ndef test_two(x, y, opts):\n    assert np.allclose(x, y, {call})\n",
        )
    for root, value in zip(trees, ("{}", '{"rtol": 1e-3}'), strict=True):
        _write(root, "tests/conftest.py", "import pytest\n\n\n" + helper.replace("{}", value) + "\n")
    assert _items(trees) == [f"tolerance-loosened: {where} rtol"]


@pytest.mark.parametrize(
    ("helper", "where"),
    [("def make():\n    return {}", "make"), ("make = lambda: {}", "<module>")],
    ids=["function", "lambda"],
)
def test_a_tolerance_in_a_helper_s_mapping_in_the_same_file_is_compared(
    trees: tuple[Path, Path], helper: str, where: str
) -> None:
    """A helper whose mapping a test passes as ``**make()`` is followed."""
    for root, value in zip(trees, ("{}", '{"rtol": 1e-3}'), strict=True):
        _write(
            root,
            "tests/test_two.py",
            "import numpy as np\n\n\n" + helper.replace("{}", value) + "\n\n\n"
            "def test_two(x, y):\n    assert np.allclose(x, y, atol=0.0, **make())\n",
        )
    assert _items(trees) == [f"tolerance-loosened: tests/test_two.py::{where} rtol"]


@pytest.mark.parametrize(
    ("imports", "items"),
    [
        ("from helpers import OPTS", ["tolerance-loosened: tests/helpers.py::<module> rtol"]),
        ("from helpers import *", ["tolerance-loosened: tests/helpers.py::<module> rtol"]),
        ("OPTS = {}", []),
        ("from other import OPTS", []),
    ],
    ids=["imported", "star-imported", "same-name-in-another-file", "imported-from-another-module"],
)
def test_a_module_s_mapping_is_followed_where_another_file_imports_and_passes_it(
    trees: tuple[Path, Path], imports: str, items: list[str]
) -> None:
    """A module-level mapping another file passes as ``**name`` counts only when it imports it from there."""
    for root, value in zip(trees, ("1e-9", "1e-3"), strict=True):
        _write(root, "tests/other.py", "OPTS = {}\n")
        _write(root, "tests/helpers.py", f'OPTS = {{"rtol": {value}}}\n')
        _write(
            root,
            "tests/test_two.py",
            f"import numpy as np\n\n{imports}\n\n\ndef test_two(x, y):\n    assert np.allclose(x, y, **OPTS)\n",
        )
    assert _items(trees) == items


def test_a_module_s_dict_call_another_file_imports_and_passes_is_compared(trees: tuple[Path, Path]) -> None:
    """A module-level ``dict(...)`` is followed like a module-level ``{...}``."""
    for root, value in zip(trees, ("1e-9", "1e-3"), strict=True):
        _write(root, "tests/helpers.py", f"OPTS = dict(rtol={value})\n")
        _write(
            root,
            "tests/test_two.py",
            "import numpy as np\n\nfrom helpers import OPTS\n\n\n"
            "def test_two(x, y):\n    assert np.allclose(x, y, **OPTS)\n",
        )
    assert _items(trees) == ["tolerance-loosened: tests/helpers.py::<module> rtol"]


@pytest.mark.parametrize(
    ("helper", "where"),
    [("def make():\n    return {}", "make"), ("make = lambda: {}", "<module>")],
    ids=["function", "lambda"],
)
def test_a_helper_imported_under_another_name_is_followed(trees: tuple[Path, Path], helper: str, where: str) -> None:
    """A helper a test imports as ``options`` and passes as ``**options()`` is followed under its own name."""
    for root, value in zip(trees, ('{"rtol": 1e-9}', '{"rtol": 1e-3}'), strict=True):
        _write(root, "tests/helpers.py", helper.replace("{}", value) + "\n")
        _write(
            root,
            "tests/test_two.py",
            "import numpy as np\n\nfrom helpers import make as options\n\n\n"
            "def test_two(x, y):\n    assert np.allclose(x, y, **options())\n",
        )
    assert _items(trees) == [f"tolerance-loosened: tests/helpers.py::{where} rtol"]


@pytest.mark.parametrize(
    ("head", "items"),
    [
        (('strict = {"rtol": 1e-3}', 'loose = {"rtol": 1e-9}'), ["rtol"]),
        (('loose = {"rtol": 1e-3}', 'strict = {"rtol": 1e-9}'), []),
    ],
    ids=["values-swapped", "lines-swapped"],
)
def test_mappings_bound_to_different_names_are_not_taken_for_each_other(
    trees: tuple[Path, Path], head: tuple[str, str], items: list[str]
) -> None:
    """Swapping the tolerances of two bound mappings loosens the one that gets the larger value."""
    calls = "    assert np.allclose(x, y, **strict)\n    assert np.allclose(a, b, **loose)\n"
    base = '    strict = {"rtol": 1e-9}\n    loose = {"rtol": 1e-3}\n'
    found = _added_keyword(trees, base + calls, "".join(f"    {line}\n" for line in head) + calls)
    assert found == [f"tolerance-loosened: tests/test_two.py::test_two {key}" for key in items]


@pytest.mark.parametrize(
    "text",
    [
        '@pytest.fixture\ndef payload():\n    return {"rtol": {}}\n',
        (
            "def test_one(x, y, opts):\n    assert np.allclose(x, y, **opts)\n\n\n"
            'def test_two():\n    opts = {"rtol": {}}\n    assert opts\n'
        ),
    ],
    ids=["fixture-never-passed", "same-name-in-another-function"],
)
def test_a_mapping_passed_nowhere_it_is_bound_is_not_followed(trees: tuple[Path, Path], text: str) -> None:
    """A fixture no test passes as ``**name``, or a name passed so only by another function, is data."""
    for root, value in zip(trees, ("1e-9", "1e-3"), strict=True):
        _write(root, "tests/test_two.py", "import numpy as np\nimport pytest\n\n\n" + text.replace("{}", value))
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("base", "head"),
    [
        ('payload = {"rtol": 1e-9}', 'payload = {"rtol": 1e-3}'),
        ('payload = {"a": 1}', 'payload = {"a": 1, "rel": 2}'),
        ("payload = dict(more)", "payload = dict(more, rtol=1e-3)"),
    ],
    ids=["raised", "gained", "gained-by-dict"],
)
def test_a_mapping_that_never_reaches_a_call_is_not_followed(trees: tuple[Path, Path], base: str, head: str) -> None:
    """Data that only happens to have a tolerance's name as a key is not a tolerance."""
    assert _added_keyword(trees, f"    {base}\n    assert payload\n", f"    {head}\n    assert payload\n") == []
    for root, line in zip(trees, (base, head), strict=True):
        _write(root, "tests/test_two.py", f"{line}\n\n\ndef test_two():\n    assert payload\n")
    assert _items(trees) == []


def test_a_new_call_to_another_function_does_not_take_an_edited_call_s_place(trees: tuple[Path, Path]) -> None:
    """An edited call is paired with its own function's new call before another tolerance function's."""
    base = "    assert np.allclose(x, y)\n"
    head = "    assert np.allclose(x + an_unrelated_long_expression, y, equal_nan=True)\n"
    head += "    assert np.isclose(x, y, rtol=1e-3).all()\n"
    assert _added_keyword(trees, base, head) == []


def test_an_added_assertion_with_a_tolerance_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A new call's tolerance replaces nothing, beside a call that keeps passing none."""
    base = "    assert np.allclose(x, y)\n"
    head = "    assert np.allclose(x, y)\n    assert np.allclose(x, 3, rtol=1e-2)\n"
    assert _added_keyword(trees, base, head) == []


def test_a_removed_assertion_in_a_helper_is_an_item(trees: tuple[Path, Path]) -> None:
    """A removed assertion in a helper is an item."""
    _edit(trees, "tests/test_grid.py", "    assert np.allclose(a, b, rtol=0.0, atol=1e-12)\n", "    pass\n")
    assert "assert-removed: tests/test_grid.py::_close" in _items(trees)


def test_a_removed_parametrize_case_is_an_item_and_an_added_one_is_not(trees: tuple[Path, Path]) -> None:
    """A removed parametrize case is an item and an added one is not."""
    _edit(trees, "tests/test_grid.py", "[1, 2, 3]", "[1, 2, 3, 4]")
    assert _items(trees) == []
    _edit(trees, "tests/test_grid.py", "[1, 2, 3, 4]", "[1, 2]")
    assert _items(trees) == ["cases-removed: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("@pytest.mark.parametrize", '@pytest.mark.skip(reason="later")\n@pytest.mark.parametrize'),
        ("@pytest.mark.parametrize", "@pytest.mark.xfail\n@pytest.mark.parametrize"),
        ("    assert n > 0\n", '    pytest.importorskip("h5py")\n    assert n > 0\n'),
        ("    assert n > 0\n", '    pytest.skip("not now")\n    assert n > 0\n'),
    ],
    ids=["skip-marker", "xfail-marker", "importorskip", "skip-call"],
)
def test_an_added_skip_is_an_item(trees: tuple[Path, Path], old: str, new: str) -> None:
    """An added skip is an item."""
    _edit(trees, "tests/test_grid.py", old, new)
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("imports", "old", "new"),
    [
        ("from pytest import importorskip\n", "    assert n > 0\n", '    importorskip("h5py")\n    assert n > 0\n'),
        ("from pytest import skip as off\n", "    assert n > 0\n", '    off("not now")\n    assert n > 0\n'),
        ("import pytest as pt\n", "    assert n > 0\n", '    pt.skip("not now")\n    assert n > 0\n'),
        ("from pytest import mark\n", "@pytest.mark.parametrize", "@mark.skip\n@pytest.mark.parametrize"),
        ("from unittest import skipIf\n", "@pytest.mark.parametrize", '@skipIf(True, "off")\n@pytest.mark.parametrize'),
    ],
    ids=["importorskip", "skip-alias", "module-alias", "a-mark", "unittest-skipIf"],
)
def test_a_skip_imported_by_name_is_an_item(trees: tuple[Path, Path], imports: str, old: str, new: str) -> None:
    """A skip is found through the name it was imported as."""
    _edit(trees, "tests/test_grid.py", "import pytest\n", "import pytest\n" + imports)
    _edit(trees, "tests/test_grid.py", old, new)
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("imports", "call"),
    [
        ("from pytest import *\n", 'skip("not now")'),
        ("from unittest import *\n", "skipIf(True, 'off')(lambda: None)"),
        ("off = pytest.skip\n", 'off("not now")'),
    ],
    ids=["pytest-star", "unittest-star", "rebound-alias"],
)
def test_a_skip_reached_through_a_star_import_or_rebound_name_is_an_item(
    trees: tuple[Path, Path], imports: str, call: str
) -> None:
    """A skip is found through a star import of pytest or unittest, or a module-level name bound to it."""
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace("import pytest\n", "import pytest\n" + imports, 1))
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", f"    {call}\n    assert n > 0\n")
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    "imports",
    [
        "from itertools import islice as skip\nfrom pytest import *\n",
        "from pytest import skip\nfrom itertools import islice as skip\n",
        "from pytest import skip\nskip = print\n",
    ],
    ids=["star-after-other", "other-after-pytest", "module-rebinding-after-pytest"],
)
def test_a_skip_is_found_whatever_order_its_name_is_bound_in(trees: tuple[Path, Path], imports: str) -> None:
    """A name any binding in the module ties to a skip is a skip, whichever binding comes last."""
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace("import pytest\n", "import pytest\n" + imports, 1))
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", '    skip("later")\n    assert n > 0\n')
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("imports", "call"),
    [
        ("s: object = pytest.skip\n", 's("later")'),
        ("a = b = pytest.skip\n", 'b("later")'),
        ("offer = off\noff = pytest.skip\n", 'offer("later")'),
        ("import pytest as a\na = a.skip\n", 'a("later")'),
    ],
    ids=["annotated", "chained", "alias-of-alias", "self-referencing"],
)
def test_a_skip_reached_through_any_assignment_is_an_item(trees: tuple[Path, Path], imports: str, call: str) -> None:
    """A name an annotated or chained assignment, or a chain of aliases in any order, ties to a skip is a skip."""
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace("import pytest\n", "import pytest\n" + imports, 1))
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", f"    {call}\n    assert n > 0\n")
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("imports", "call"),
    [
        ("keep, off = print, pytest.skip\n", 'off("later")'),
        ("[off, *rest] = [pytest.skip, 1, 2]\n", 'off("later")'),
        ("*rest, off = 1, 2, pytest.skip\n", 'off("later")'),
        ("(keep, (off, other)) = (print, (pytest.skip, 1))\n", 'off("later")'),
        ("keep, off = pytest.skip\n", 'off("later")'),
        ("print(off := pytest.skip)\n", 'off("later")'),
        ("for off in (print, pytest.skip):\n    pass\n", 'off("later")'),
        ("for keep, off in [(print, pytest.skip)]:\n    pass\n", 'off("later")'),
        ("skips = [off for off in [pytest.skip]]\n", 'off("later")'),
        ("import contextlib\nwith contextlib.nullcontext(pytest.skip) as off:\n    pass\n", 'off("later")'),
        (
            "import contextlib\nwith contextlib.nullcontext(enter_result=pytest.skip) as off:\n    pass\n",
            'off("later")',
        ),
        ("with pytest.skip as off:\n    pass\n", 'off("later")'),
        ("class Holder:\n    pass\nholder = Holder()\nholder.off = pytest.skip\n", 'holder.off("later")'),
        (
            "holder = type('Holder', (), {})\nholder.inner = holder\nholder.inner.off = pytest.skip\n",
            'holder.inner.off("later")',
        ),
        ("pt = pytest\n", 'pt.skip("later")'),
        ("import pytest as py\npt = py\nqt = pt\n", 'qt.importorskip("h5py")'),
        ("pt: object = pytest\n", 'pt.importorskip("h5py")'),
        ("import unittest\nut = unittest\n", "ut.skip('later')(lambda: None)"),
    ],
    ids=[
        "tuple",
        "list-with-star",
        "star-suffix",
        "nested-tuple",
        "unpacked-value",
        "walrus",
        "for-target",
        "for-tuple-target",
        "comprehension-target",
        "with-target",
        "with-keyword",
        "with-dotted",
        "attribute-target",
        "nested-attribute-target",
        "pytest-module-alias",
        "alias-of-a-module-alias",
        "annotated-module-alias",
        "unittest-module-alias",
    ],
)
def test_a_skip_reached_through_any_binding_form_is_an_item(trees: tuple[Path, Path], imports: str, call: str) -> None:
    """A name bound to a skip by unpacking, ``:=``, a ``for`` or ``with`` target or an attribute is a skip.

    So is an attribute read through a name bound to the pytest or unittest module itself.
    """
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace("import pytest\n", "import pytest\n" + imports, 1))
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", f"    {call}\n    assert n > 0\n")
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


@pytest.mark.parametrize(
    ("imports", "call"),
    [
        ("off, keep = pytest.skip, print\n", 'keep("later")'),
        ("[keep, *rest] = [print, pytest.skip]\n", 'keep("later")'),
        ("for keep, off in [(print, pytest.skip)]:\n    pass\n", 'keep("later")'),
        ("class Holder:\n    pass\nholder = Holder()\nholder.off = pytest.skip\n", 'holder.keep("later")'),
    ],
    ids=["tuple-neighbour", "star-neighbour", "for-tuple-neighbour", "other-attribute"],
)
def test_a_name_unpacked_beside_a_skip_is_not_a_skip(trees: tuple[Path, Path], imports: str, call: str) -> None:
    """Unpacking pairs targets and values by position, and an attribute alias binds only that attribute."""
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace("import pytest\n", "import pytest\n" + imports, 1))
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", f"    {call}\n    assert n > 0\n")
    assert _items(trees) == []


def test_a_name_only_assigned_over_an_imported_skip_is_not_a_skip(trees: tuple[Path, Path]) -> None:
    """Binding a name that an import bound to a skip, without reading it, is not a skip."""
    for root in trees:
        _write(
            root,
            "tests/test_grid.py",
            TEST_FILE.replace("import pytest\n", "import pytest\nfrom pytest import skip\n", 1),
        )
    _edit(
        trees, "tests/test_grid.py", "    assert n > 0\n", "    for skip in range(n):\n        pass\n    assert n > 0\n"
    )
    assert _items(trees) == []


@pytest.mark.parametrize(
    "binding",
    [
        "    def helper():\n        skip = 1\n",
        "    _ = [skip for skip in range(3)]\n",
        "    class C:\n        skip = 1\n",
        "    global skip\n    skip = None\n",
        "    skip = print\n",
    ],
    ids=["nested-function", "comprehension", "class-body", "global", "local-rebinding"],
)
def test_a_name_rebound_in_any_scope_does_not_hide_an_imported_skip(trees: tuple[Path, Path], binding: str) -> None:
    """Names read are resolved through their imports whatever else binds them: rebinding can only add an item."""
    for root in trees:
        _write(
            root,
            "tests/test_grid.py",
            TEST_FILE.replace("import pytest\n", "import pytest\nfrom pytest import skip\n", 1),
        )
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", f'{binding}    skip("later")\n    assert n > 0\n')
    assert _items(trees) == ["skip-added: tests/test_grid.py::test_grid"]


def test_a_call_named_like_a_skip_from_another_module_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A name that is not pytest's or unittest's skip is not a skip, whatever it is called."""
    _edit(trees, "tests/test_grid.py", "import pytest\n", "import pytest\nfrom itertools import islice as skip\n")
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", "    assert n > 0\n    list(skip([n], 1))\n")
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("imports", "call"),
    [("from pytest import raises", "raises"), ("import pytest as pt", "pt.raises")],
    ids=["by-name", "module-alias"],
)
def test_a_removed_raises_imported_by_name_is_an_item(trees: tuple[Path, Path], imports: str, call: str) -> None:
    """``pytest.raises`` counts as an assertion under the name it was imported as."""
    body = f"{imports}\n\n\ndef test_r():\n    with {call}(ValueError):\n        raise ValueError\n"
    for root in trees:
        _write(root, "tests/test_r.py", body)
    _edit(trees, "tests/test_r.py", f"    with {call}(ValueError):\n        raise ValueError\n", "    pass\n")
    assert _items(trees) == ["assert-removed: tests/test_r.py::test_r"]


RAISES_TEST = "def test_r(f):\n    with raises(ValueError):\n        f()\n"


@pytest.mark.parametrize(
    ("head", "test"),
    [
        ("raises = contextlib.nullcontext", RAISES_TEST),
        ("raises = lambda *args: contextlib.nullcontext()", RAISES_TEST),
        ("def raises(*args):\n    return contextlib.nullcontext()", RAISES_TEST),
        ("from contextlib import nullcontext as raises", RAISES_TEST),
        ("", RAISES_TEST.replace("(f):\n", "(f):\n    raises = contextlib.nullcontext\n")),
        ("", RAISES_TEST.replace("(f)", "(f, raises)")),
        ("pytest = contextlib", RAISES_TEST.replace("raises(", "pytest.raises(")),
        ("raises = contextlib.nullcontext\ncatch = raises", RAISES_TEST.replace("raises(", "catch(")),
        ("from . import raises", RAISES_TEST),
        ("from . import fake as pytest", RAISES_TEST.replace("raises(", "pytest.raises(")),
        ("", RAISES_TEST.replace("(f):\n", "(f):\n    from .helpers import raises\n")),
        ('globals()["raises"] = contextlib.nullcontext', RAISES_TEST),
        ("def setup():\n    global raises\n    raises = contextlib.nullcontext", RAISES_TEST),
        ("def setup():\n    global raises\n    [raises := contextlib.nullcontext for _ in range(1)]", RAISES_TEST),
        ("x: (raises := contextlib.nullcontext) = pytest.raises", RAISES_TEST),
        (
            "",
            RAISES_TEST.replace(
                "(f):\n",
                "(f):\n    from pytest import raises\n\n    def middle():\n        def inner():\n"
                "            nonlocal raises\n            raises = contextlib.nullcontext\n\n        inner()\n\n"
                "    middle()\n",
            ),
        ),
    ],
    ids=[
        "assigned",
        "lambda",
        "def",
        "imported-over",
        "local",
        "argument",
        "module-replaced",
        "alias-of-rebound",
        "relative-import",
        "relative-module",
        "local-relative-import",
        "globals",
        "global-in-function",
        "walrus-in-comprehension-global",
        "walrus-in-annotation",
        "nonlocal-two-scopes-out",
    ],
)
def test_a_raises_rebound_to_something_that_asserts_nothing_is_an_item(
    trees: tuple[Path, Path], head: str, test: str
) -> None:
    """``with raises(...)`` counts only where the name cannot be anything but pytest's helper."""
    imports = "import contextlib\n\nimport pytest\nfrom pytest import raises\n"
    _write(trees[0], "tests/test_r.py", f"{imports}\n\n{RAISES_TEST}")
    _write(trees[1], "tests/test_r.py", f"{imports}{head}\n\n\n{test}")
    # ``globals()["raises"] = ...`` may also replace it for other files.
    replaced = ["raises-replaced: tests/test_r.py"] if "globals()" in head else []
    assert _items(trees) == ["assert-removed: tests/test_r.py::test_r", *replaced]


REPLACING_TEST = "import contextlib\nimport sys\n\nimport pytest\n\n\ndef test_other(monkeypatch):\n    {}\n"


@pytest.mark.parametrize(
    "line",
    [
        "pytest.raises = contextlib.nullcontext",
        "del pytest.warns",
        'monkeypatch.setattr("pytest.raises", contextlib.nullcontext)',
        "import pytest as pt\n\n    pt.raises = contextlib.nullcontext",
        'monkeypatch.setattr(target=pytest, name="raises", value=contextlib.nullcontext)',
        'put = setattr\n    put(pytest, "raises", contextlib.nullcontext)',
        'sys.modules["pytest"] = contextlib',
        'monkeypatch.setitem(sys.modules, "pytest", contextlib)',
        'import importlib\n\n    importlib.import_module("pytest").raises = contextlib.nullcontext',
        'sys.modules["pytest"].raises = contextlib.nullcontext',
        'from unittest import mock\n\n    mock.patch.dict(sys.modules, {"pytest": contextlib}).start()',
    ],
    ids=[
        "assigned",
        "deleted",
        "monkeypatched",
        "local-alias",
        "keywords",
        "aliased-setattr",
        "sys-modules",
        "sys-modules-setitem",
        "import-module",
        "sys-modules-attribute",
        "patch-dict",
    ],
)
def test_pytest_raises_replaced_in_a_test_file_is_an_item(trees: tuple[Path, Path], line: str) -> None:
    """A test file that may replace pytest.raises at run time is an item, however it reaches it.

    The replacement can reach every test that runs after it, so it is reported itself; the other
    files' ``raises`` still count, so removing one of them is still an item too.
    """
    for relative in ("tests/test_other.py", "tests/conftest.py"):
        _write(trees[1], relative, REPLACING_TEST.format(line))
        assert _items(trees) == [f"raises-replaced: {relative}"]
        (trees[1] / relative).unlink()


REPLACED = ["raises-replaced: tests/test_other.py"]


@pytest.mark.parametrize(
    ("before", "after", "items"),
    [
        ("self.raises = None", "pytest.raises = contextlib.nullcontext", REPLACED),
        (
            'monkeypatch.setattr(pytest, "raises", None)',
            'monkeypatch.setattr(pytest, "raises", contextlib.nullcontext)',
            REPLACED,
        ),
        ("pytest.raises = None", "pytest.raises = contextlib.nullcontext", REPLACED),
        (
            "replacement = pytest.raises\n    pytest.raises = replacement",
            "replacement = contextlib.nullcontext\n    pytest.raises = replacement",
            REPLACED,
        ),
        ("pytest.raises = None\n    x = 1", "x = 1\n    pytest.raises = None", REPLACED),
        ("pytest.raises = None", "pytest.raises = (None)  # reformatted", []),
        ("x = 1", "x = 2", []),
        ("x = 1", 'assert getattr(pytest, "raises") and hasattr(pytest, "warns")', REPLACED),
        ("x = 1", 'getattr = setattr\n    getattr(pytest, "raises", contextlib.nullcontext)', REPLACED),
        ("x = 1", 'builtins.getattr = setattr\n    getattr(pytest, "raises", contextlib.nullcontext)', REPLACED),
        ("x = 1", 'with pytest.raises(ValueError, match="raises"):\n        raise ValueError("it raises")', []),
        ("x = 1", 'configure(match="raises")', REPLACED),
        ("x = 1", 'data = {"pytest": 1}', REPLACED),
        ("x = 1", "pytest.__dict__.update(raises=contextlib.nullcontext)", REPLACED),
    ],
    ids=[
        "changed-in-place",
        "new-value",
        "new-assigned-value",
        "value-behind-a-name",
        "moved",
        "reformatted",
        "no-site",
        "read-only",
        "shadowed-getattr",
        "builtins-getattr",
        "match",
        "match-elsewhere",
        "data-key",
        "keyword-name",
    ],
)
def test_a_file_that_may_replace_raises_is_an_item_when_its_code_changes(
    trees: tuple[Path, Path], before: str, after: str, items: list[str]
) -> None:
    """A file with a replacement site is an item when its code changes, whatever part changed.

    What the replacement puts in place, and when it runs, may be set anywhere in the file. Only
    formatting and comments may change freely, and a file with no site may change at all. The
    ``match=`` of ``pytest.raises`` is no site; ``match=`` on another call is, and so is a
    ``getattr`` or ``hasattr`` call, which another module may have made write. ``{"pytest": 1}`` replaces
    nothing, but has the shape of ``patch.dict(sys.modules, {"pytest": ...})``, so it is reported,
    to be declared.
    """
    _write(trees[0], "tests/test_other.py", REPLACING_TEST.format(before))
    _write(trees[1], "tests/test_other.py", REPLACING_TEST.format(after))
    assert _items(trees) == items


@pytest.mark.parametrize(
    ("module", "imports", "items"),
    [
        ("tests/helper.py", "from helper import replacement", REPLACED),
        ("tests/tools/helper.py", "from tools.helper import replacement", REPLACED),
        ("tests/helper.py", "from relay import replacement", REPLACED),
        ("src/pkg/fakes.py", "from pkg.fakes import replacement", []),
        ("src/pkg/__init__.py", "from pkg import replacement", []),
        ("tests/tools/helper.py", "from tools import helper", REPLACED),
        ("tests/conftest.py", "", REPLACED),
        ("conftest.py", "", REPLACED),
        ("tests/__init__.py", "from . import replacement", REPLACED),
        ("tests/helper.py", "from other import replacement", []),
    ],
    ids=[
        "helper",
        "package-helper",
        "through-another-module",
        "source-module",
        "package",
        "module-imported-by-name",
        "conftest",
        "root-conftest",
        "relative-package",
        "not-imported",
    ],
)
def test_a_file_that_may_replace_raises_is_an_item_when_a_module_it_imports_changes(
    trees: tuple[Path, Path], module: str, imports: str, items: list[str]
) -> None:
    """What the replacement puts in place may come from a module it imports, at any remove.

    Only modules under the test directories are followed: an item needs a pull request that changes
    no code, which a change to a source module could never be.
    """
    for root in trees:
        _write(root, "tests/relay.py", "from helper import replacement\n")
        _write(root, "tests/other.py", "replacement = None\n")
        _write(root, "tests/test_other.py", f"{imports}\n" + REPLACING_TEST.format("pytest.raises = replacement"))
    _write(trees[0], module, "import pytest\n\nreplacement = pytest.raises\n")
    _write(trees[1], module, "import contextlib\n\nreplacement = contextlib.nullcontext\n")
    assert _items(trees) == items


@pytest.mark.parametrize(
    ("module", "imports"),
    [("tests/helper.py", "import helper\n"), ("tests/conftest.py", "")],
    ids=["helper", "conftest"],
)
def test_a_file_that_may_replace_raises_is_an_item_when_a_module_it_imports_is_removed(
    trees: tuple[Path, Path], module: str, imports: str
) -> None:
    """A removed module, or conftest.py, is changed too: what it supplied is gone or found elsewhere."""
    for root in trees:
        _write(root, "tests/test_other.py", imports + REPLACING_TEST.format("pytest.raises = None"))
    _write(trees[0], module, "replacement = None\n")
    assert _items(trees) == REPLACED


def test_a_conftest_above_a_test_directory_is_followed(tmp_path: Path) -> None:
    """Pytest loads ``checks/conftest.py`` for ``checks/unit``, though only the latter is a test directory."""
    roots = tmp_path / "base", tmp_path / "head"
    for root, value in zip(roots, ("1", "2"), strict=True):
        _write(root, "checks/unit/test_r.py", REPLACING_TEST.format("pytest.raises = replacement"))
        _write(root, "checks/conftest.py", f"replacement = {value}\n")
    assert spec_check._replacement_items(*roots, ["checks/unit"]) == {"raises-replaced: checks/unit/test_r.py"}


def test_a_conftest_above_a_test_directory_linked_outside_the_checkout_is_refused(tmp_path: Path) -> None:
    """raises-replaced reads it, so it is held to the same rule as every other file the check reads."""
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    root = tmp_path / "head"
    _write(root, "tests/test_r.py", "def test_r():\n    pass\n")
    (root / "conftest.py").symlink_to(outside)
    with pytest.raises(spec_check.UsageError, match=r"conftest\.py is a link to outside the checkout"):
        spec_check.refuse_outside_links(root, spec_check.load_config({}))


def test_a_builtin_replaced_in_an_imported_module_does_not_hide_a_replacement(
    trees: tuple[Path, Path],
) -> None:
    """``getattr`` can be made to write one module away, so a call to it is a site."""
    _write(trees[0], "tests/test_other.py", REPLACING_TEST.format("x = 1"))
    _write(
        trees[1],
        "tests/test_other.py",
        "import helper\n" + REPLACING_TEST.format('getattr(pytest, "raises", contextlib.nullcontext)'),
    )
    _write(
        trees[1],
        "tests/helper.py",
        "import builtins\n\nreal = builtins.getattr\nbuiltins.getattr = lambda o, n, *v: setattr(o, n, *v) if v else real(o, n)\n",
    )
    assert _items(trees) == REPLACED


GLOBAL_READ = (
    "    raises = contextlib.nullcontext\n\n    def check():\n        global raises\n        {}\n\n    check()\n"
)


@pytest.mark.parametrize(
    ("body", "call"),
    [
        (GLOBAL_READ, "with raises(ValueError):\n            f()"),
        ("    {}\n", "with next(pytest.raises(ValueError) for pytest.state in [0]):\n        f()"),
        ("    {}\n", "with next(raises for raises in [raises(ValueError)]):\n        f()"),
        ("    {}\n", "with (lambda raises=raises(ValueError): raises)():\n        f()"),
    ],
    ids=["global-read", "comprehension-attribute-target", "first-iterable", "lambda-default"],
)
def test_a_raises_read_where_python_reads_it_is_an_item_when_removed(
    trees: tuple[Path, Path], body: str, call: str
) -> None:
    """A name is read in the scope Python reads it in, so the genuine helper there keeps counting.

    ``global raises`` reads the module's, over an enclosing alias; a comprehension's attribute
    target stores nothing under its receiver's name; a comprehension's first iterable and a lambda's
    defaults run in the scope around them.
    """
    imports = "import contextlib\n\nimport pytest\nfrom pytest import raises\n\n\ndef test_r(f):\n"
    _write(trees[0], "tests/test_r.py", imports + body.format(call))
    _write(trees[1], "tests/test_r.py", imports + body.format("f()"))
    key = "test_r.check" if body is GLOBAL_READ else "test_r"
    assert [item for item in _items(trees) if item.startswith("assert-removed")] == [
        f"assert-removed: tests/test_r.py::{key}"
    ]


def test_the_same_alias_bound_twice_is_one_binding() -> None:
    """A duplicated alias adds no meaning, so a chain of n of them stays one meaning, not 2 ** n."""
    chain = "".join(f"a{n + 1} = a{n}\na{n + 1} = a{n}\n" for n in range(8))
    module = ast.parse(f"import pytest\na0 = pytest.raises\n{chain}")
    bindings = spec_check._Bindings(module)
    assert [len(bindings.sites[id(module)][f"a{n + 1}"]) for n in range(8)] == [1] * 8
    assert spec_check._meanings_in("a8", (module,), bindings) == [["pytest", "raises"]]


def test_a_test_local_replacement_on_both_sides_does_not_hide_a_removed_raises(trees: tuple[Path, Path]) -> None:
    """A replacement the base branch already has is not an item, and does not stop other files counting."""
    imports = "import contextlib\n\nimport pytest\nfrom pytest import raises\n"
    for root in trees:
        _write(root, "tests/test_other.py", REPLACING_TEST.format('monkeypatch.setattr(pytest, "raises", None)'))
        _write(root, "tests/test_r.py", f"{imports}\n\n{RAISES_TEST}")
    assert _items(trees) == []
    _write(trees[1], "tests/test_r.py", f"{imports}\n\ndef test_r(f):\n    f()\n")
    assert _items(trees) == ["assert-removed: tests/test_r.py::test_r"]


@pytest.mark.parametrize(
    ("head", "test"),
    [
        ("", RAISES_TEST),
        ("catch = pytest.raises\nraises = catch", RAISES_TEST),
        ("", RAISES_TEST.replace("(f):\n", "(f):\n    raises = pytest.raises\n")),
        ("", RAISES_TEST + "\n\ndef test_s(raises):\n    assert raises\n"),
        (
            "",
            RAISES_TEST.replace("(f):\n", "(f):\n    raises = pytest.raises\n")
            + "\n\ndef other(raises):\n    return raises\n",
        ),
        ("", RAISES_TEST + "\n\ndef other():\n    from contextlib import nullcontext as raises\n\n    return raises\n"),
        (
            "def setup():\n    global raises\n    raises = contextlib.nullcontext",
            RAISES_TEST.replace("(f):\n", "(f):\n    raises = pytest.raises\n"),
        ),
        ("pytest = pytest", RAISES_TEST.replace("raises(", "pytest.raises(")),
    ],
    ids=[
        "imported",
        "alias-chain",
        "local-alias",
        "argument-elsewhere",
        "local-alias-argument-elsewhere",
        "import-elsewhere",
        "local-alias-global-rebound",
        "self-bound",
    ],
)
def test_a_raises_that_stays_pytest_s_is_still_counted(trees: tuple[Path, Path], head: str, test: str) -> None:
    """An alias of ``pytest.raises``, or the name bound only in another function, keeps the assertion."""
    imports = "import contextlib\n\nimport pytest\nfrom pytest import raises\n"
    _write(trees[0], "tests/test_r.py", f"{imports}\n\n{RAISES_TEST}")
    _write(trees[1], "tests/test_r.py", f"{imports}{head}\n\n\n{test}")
    assert [item for item in _items(trees) if item.startswith("assert-removed")] == []


@pytest.mark.parametrize(
    ("head", "test"),
    [
        (
            "",
            RAISES_TEST.replace("(f):\n", "(f):\n    raises = pytest.raises\n")
            + "\n\ndef other(raises):\n    return raises\n",
        ),
        ("pytest = pytest", RAISES_TEST.replace("raises(", "pytest.raises(")),
        (
            "pytest = contextlib",
            RAISES_TEST.replace("(f):\n", "(f):\n    import pytest\n\n").replace("raises(", "pytest.raises("),
        ),
        (
            "",
            "def outer():\n    catch = pytest.raises\n\n    "
            + RAISES_TEST.replace("raises(", "catch(").replace("\n    ", "\n        "),
        ),
        (
            "",
            "class TestR:\n    raises = contextlib.nullcontext\n\n    "
            + RAISES_TEST.replace("(f)", "(self, f)").replace("\n    ", "\n        "),
        ),
        ("", RAISES_TEST.replace("(f)", "(f, g=lambda raises: raises)")),
    ],
    ids=[
        "local-alias-argument-elsewhere",
        "self-bound",
        "imported-in-the-test",
        "alias-in-enclosing-function",
        "class-attribute",
        "lambda-default",
    ],
)
def test_a_raises_that_stays_pytest_s_is_an_item_when_removed(trees: tuple[Path, Path], head: str, test: str) -> None:
    """A genuine ``pytest.raises`` the base branch counts, removed, is an item whatever else binds its name."""
    imports = "import contextlib\n\nimport pytest\nfrom pytest import raises\n"
    _write(trees[0], "tests/test_r.py", f"{imports}{head}\n\n\n{test}")
    removed = re.sub(r"( *)with [\w.]+\(ValueError\):\n *", r"\1", test)
    _write(trees[1], "tests/test_r.py", f"{imports}{head}\n\n\n{removed}")
    assert [item for item in _items(trees) if item.startswith("assert-removed")] == [
        f"assert-removed: tests/test_r.py::{'outer.' if 'outer' in test else 'TestR.' if 'TestR' in test else ''}test_r"
    ]


@pytest.mark.parametrize(
    ("cases", "items"),
    [("[1, 2]", ["cases-removed: tests/test_grid.py::test_grid"]), ("[1, 2, 3, 4]", [])],
    ids=["fewer", "more"],
)
def test_cases_passed_as_argvalues_are_counted(trees: tuple[Path, Path], cases: str, items: list[str]) -> None:
    """Parametrize cases given by keyword are counted like positional ones."""
    for root in trees:
        _write(root, "tests/test_grid.py", TEST_FILE.replace('"n", [1, 2, 3]', '"n", argvalues=[1, 2, 3]'))
    _edit(trees, "tests/test_grid.py", "argvalues=[1, 2, 3]", f"argvalues={cases}")
    assert _items(trees) == items


def test_a_skip_added_to_an_existing_test_class_is_an_item(trees: tuple[Path, Path]) -> None:
    """A skip marker on a class the base branch has reaches every test in it."""
    _edit(trees, "tests/test_grid.py", "class TestSplit:", '@pytest.mark.skip(reason="later")\nclass TestSplit:')
    assert _items(trees) == ["skip-added: tests/test_grid.py::TestSplit"]


@pytest.mark.parametrize(
    ("relative", "text", "item"),
    [
        (
            "tests/conftest.py",
            'import pytest\n\n\ndef pytest_runtest_setup(item):\n    pytest.skip("off")\n',
            "skip-added: tests/conftest.py::pytest_runtest_setup",
        ),
        (
            "tests/conftest.py",
            'import pytest\n\npytest.skip("off", allow_module_level=True)\n',
            "skip-added: tests/conftest.py::<module>",
        ),
        (
            "tests/io/conftest.py",
            'import pytest\n\n\n@pytest.fixture(autouse=True)\ndef _off():\n    pytest.skip("off")\n',
            "skip-added: tests/io/conftest.py::_off",
        ),
    ],
    ids=["hook", "module", "autouse-fixture"],
)
def test_a_skip_in_an_added_conftest_is_an_item(trees: tuple[Path, Path], relative: str, text: str, item: str) -> None:
    """A conftest.py the pull request adds reaches existing tests."""
    _write(trees[1], relative, text)
    assert _items(trees) == [item]


def test_a_skip_in_an_added_helper_or_fixture_of_an_existing_file_is_an_item(trees: tuple[Path, Path]) -> None:
    """A helper or fixture added to an existing test module can skip the tests already there."""
    _edit(
        trees,
        "tests/test_grid.py",
        "class TestSplit:",
        '@pytest.fixture(autouse=True)\ndef _off():\n    pytest.skip("off")\n\n\nclass TestSplit:',
    )
    assert _items(trees) == ["skip-added: tests/test_grid.py::_off"]


def test_a_skip_in_an_added_test_class_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A test class the pull request adds may skip its own tests, fixtures included."""
    _edit(
        trees,
        "tests/test_grid.py",
        "class TestSplit:",
        '@pytest.mark.skipif(True, reason="")\nclass TestNew:\n'
        '    @pytest.fixture(autouse=True)\n    def _need(self):\n        pytest.importorskip("h5py")\n\n'
        "    def test_new(self):\n        assert True\n\n\nclass TestSplit:",
    )
    assert _items(trees) == []


SKIP_OFF = '        pytest.skip("off")\n'
MARKED_OFF = '\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n'
INNER_OFF = 'class TestOuter:\n    class TestInner:\n        def test_off(self):\n            pytest.skip("off")\n'


@pytest.mark.parametrize(
    ("imports", "added", "item"),
    [
        ("", '@pytest.fixture(autouse=True)\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", '@pytest.fixture\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("from pytest import fixture as fx\n", '@fx\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", 'def wrap(f):\n    return f\n\n\n@wrap\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", '@pytest.hookimpl\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", 'DECORATORS = [print]\n\n\n@DECORATORS[0]\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "",
            "class TestNew:\n    def __init__(self):\n        pass\n\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            "class TestNew:\n    def __new__(cls):\n        return object.__new__(cls)\n\n"
            "    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            "class Base:\n    def __init__(self):\n        pass\n\n\nclass Middle(Base):\n    pass\n\n\n"
            "class TestNew(Middle):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "from tests.helpers import Base\n",
            "class TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        ("", "class TestNew(make_base()):\n    def test_off(self):\n" + SKIP_OFF, "TestNew.test_off"),
        ("", "class TestNew(metaclass=type):\n    def test_off(self):\n" + SKIP_OFF, "TestNew.test_off"),
        (
            "import dataclasses\n",
            "@dataclasses.dataclass\nclass TestNew:\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            "class TestOuter:\n    def __init__(self):\n        pass\n\n    class TestInner:\n"
            "        def test_off(self):\n    " + SKIP_OFF,
            "TestOuter.TestInner.test_off",
        ),
        (
            "",
            "class TestNew:\n    __init__ = lambda self: None\n\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        ("", "class TestNew:\n    __new__ = dict\n\n    def test_off(self):\n" + SKIP_OFF, "TestNew.test_off"),
        ("", "class TestNew:\n    __test__ = False\n\n    def test_off(self):\n" + SKIP_OFF, "TestNew.test_off"),
        (
            "",
            "class Base:\n    def __init_subclass__(cls):\n        pass\n\n\n"
            "class TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "import dataclasses\n",
            "@dataclasses.dataclass\nclass Base:\n    x: int = 0\n\n\n"
            "class TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            "class Base:\n    pass\n\n\nBase = dict\n\n\nclass TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "import unittest\n",
            "class Fake:\n    class TestCase:\n        def __init__(self):\n            pass\n\n\n"
            "unittest = Fake\n\n\nclass TestNew(unittest.TestCase):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "from pytest import mark\n",
            'mark = pytest.fixture(autouse=True)\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from pytest import mark\n",
            'def rebind():\n    global mark\n    mark = None\n\n\nrebind()\n\n\n@mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from pytest import mark as quiet\n",
            'def rebind():\n    globals()["quiet"] = None\n\n\nrebind()\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from tests.helpers import *\n",
            '@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            '@pytest.mark.slow\n@pytest.fixture(autouse=True)\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("from .pytest import mark\n", '@mark.slow\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "",
            "class Base:\n    pass\n\n\ndef rebind():\n    global Base\n    Base = dict\n\n\nrebind()\n\n\n"
            "class TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "from tests.helpers import *\n",
            "class TestNew(object):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "from pytest import mark\n",
            'exec("mark = pytest.fixture(autouse=True)")\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\nfrom pytest import mark\n",
            'setattr(sys.modules[__name__], "mark", pytest.fixture(autouse=True))\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\n",
            'def rebind():\n    setattr(sys.modules[__name__], "x", 1)\n\n\nrebind()\n\n\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", 'run = exec\nrun("x = 1")\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("import builtins\n", 'builtins.exec("x = 1")\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "",
            'class TestNew:\n    exec("__init__ = lambda self: None")\n\n    def test_off(self):\n' + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            'class TestNew:\n    locals()["__init__"] = lambda self: None\n\n    def test_off(self):\n' + SKIP_OFF,
            "TestNew.test_off",
        ),
        (
            "",
            'def test_off():\n    pytest.skip("off")\n\n\ntest_off = pytest.fixture(autouse=True)(test_off)\n',
            "test_off",
        ),
        (
            "",
            "class TestNew:\n    def test_off(self):\n" + SKIP_OFF + "\n\nTestNew.__init__ = lambda self: None\n",
            "TestNew.test_off",
        ),
        (
            "from pytest import mark\n",
            'mark, other = pytest.fixture, 1\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from pytest import mark\n",
            'holder = (mark := pytest.fixture)\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", 'needs = needs.mark\n\n\n@needs\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "",
            "class TestNew:\n    def test_off(self):\n"
            + SKIP_OFF
            + '\n\nsetattr(TestNew, "__init__", lambda self: None)\n',
            "TestNew.test_off",
        ),
        ("", 'eval("1")\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "",
            'class Holder:\n    x = 1\n\n\ndelattr(Holder, "x")\n\n\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", 'vars()["x"] = 1\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", '__import__("os")\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import importlib\n",
            'importlib.import_module("os")\n\n\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\nfrom pytest import mark as quiet\n",
            'module = sys.modules[__name__]\nmodule.quiet = pytest.fixture\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\nfrom pytest import mark\n",
            "class Helper:\n    def go(self):\n"
            + '        setattr(sys.modules[__name__], "mark", pytest.fixture(autouse=True))\n\n\n'
            + 'Helper().go()\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'class Helper:\n    def go(self):\n        exec("x = 1")\n\n\nif False:\n    object().go()\n\n\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\nfrom pytest import mark as quiet\n",
            'sys._getframe(0).f_globals["quiet"] = pytest.fixture\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            "class TestNew:\n    def test_off(self):\n"
            + SKIP_OFF
            + '\n\ntype.__setattr__(TestNew, "__init__", lambda self: None)\n',
            "TestNew.test_off",
        ),
        (
            "",
            INNER_OFF + "\n        def __init__(self):\n            pass\n",
            "TestOuter.TestInner.test_off",
        ),
        (
            "",
            INNER_OFF + "\n    TestInner.__init__ = lambda self: None\n",
            "TestOuter.TestInner.test_off",
        ),
        ("", INNER_OFF + "\n    TestInner = TestInner\n", "TestOuter.TestInner.test_off"),
        ("import sys\n", 'sys._getframe(0).f_locals\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("import sys\n", 'sys._getframe(0).f_builtins\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import helper\n",
            'if pytest is None:\n    later()\n\n\ndef later():\n    helper.change("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import sys\nfrom pytest import mark\n",
            "class Helper:\n    def __init__(self):\n"
            + '        setattr(sys.modules[__name__], "mark", pytest.fixture(autouse=True))\n\n\n'
            + 'Helper()\n\n\n@mark\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import operator\n",
            'operator.methodcaller("__setattr__", "mark", pytest.fixture)(pytest)' + MARKED_OFF,
            "test_off",
        ),
        ("", "print(pytest.mark)" + MARKED_OFF, "test_off"),
        ("", "for module in [pytest]:\n    module.mark = pytest.fixture" + MARKED_OFF, "test_off"),
        ("", "def module():\n    return pytest\n\n\nmodule().mark = pytest.fixture" + MARKED_OFF, "test_off"),
        ("", "class Holder:\n    module = pytest\n    module.mark = pytest.fixture" + MARKED_OFF, "test_off"),
        (
            "",
            'def rebind():\n    from pytest import mark as own\n\n    own.slow = pytest.fixture\n\n\nrebind()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", "module = pytest\nmodule.mark = pytest.fixture" + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'module = pkgutil.resolve_name("pytest:mark")' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'module = pkgutil.resolve_name(name="pytest:mark")' + MARKED_OFF, "test_off"),
        ("", 'getattr(pytest, "mark").slow = pytest.fixture' + MARKED_OFF, "test_off"),
        (
            "import _pytest.mark as internals\n",
            'internals.MARK_GEN.slow = pytest.fixture\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", "def helper():\n    pass\n\n\nhelper.__globals__.update(x=1)" + MARKED_OFF, "test_off"),
        ("", "class TestNew:\n    def test_off(self):\n" + SKIP_OFF + "\n\nprint(TestNew)\n", "TestNew.test_off"),
        (
            "",
            "class Base:\n    pass\n\n\nprint(Base)\n\n\nclass TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        ("", 'def test_off():\n    pytest.skip("off")\n\n\nprint(test_off)\n', "test_off"),
        ("", INNER_OFF + "\n    print(TestInner)\n", "TestOuter.TestInner.test_off"),
        ("", INNER_OFF + "\n\nprint(TestOuter.TestInner)\n", "TestOuter.TestInner.test_off"),
        (
            "import unittest\n",
            "print(unittest.TestCase)\n\n\nclass TestNew(unittest.TestCase):\n    def test_off(self):\n" + SKIP_OFF,
            "TestNew.test_off",
        ),
        ("import unittest\n", "print(unittest)" + MARKED_OFF, "test_off"),
        ("import _pytest\n", "print(_pytest)" + MARKED_OFF, "test_off"),
        (
            "import tests.test_grid as own\nfrom pytest import mark as quiet\n",
            'own.quiet = pytest.fixture\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from tests import test_grid\nfrom pytest import mark as quiet\n",
            'test_grid.quiet = pytest.fixture\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\nfrom pytest import mark as quiet\n",
            'setattr(helper.find(), "quiet", pytest.fixture)\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\nfrom pytest import mark as quiet\n",
            'helper.find().__setattr__("quiet", pytest.fixture)\n\n\n@quiet.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", INNER_OFF + "\n    TestInner = None\n", "TestOuter.TestInner.test_off"),
        ("from tests.helpers import change\n", "change(pytest)" + MARKED_OFF, "test_off"),
        ("import functools\n", 'functools.partial(setattr, pytest, "mark")(pytest.fixture)' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'module = pkgutil.resolve_name(*["pytest:mark"])' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'module = pkgutil.resolve_name(f"pytest:mark")' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'name = "unittest"\nmodule = pkgutil.resolve_name(name)' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'pkgutil.resolve_name("py" + "test").mark = pytest.fixture' + MARKED_OFF, "test_off"),
        ("import pkgutil\n", 'pkgutil.resolve_name("py" + "test").mark.slow = pytest.fixture' + MARKED_OFF, "test_off"),
        ("import helper\n", 'helper.put(helper.find("py" + "test"), "mark", pytest.fixture)' + MARKED_OFF, "test_off"),
        ("import helper\n", 'helper.put(helper.find("py" + "test"), mark=pytest.fixture)' + MARKED_OFF, "test_off"),
        ("import helper\n", 'helper.put(helper.find("unit" + "test"), "TestCase", object)' + MARKED_OFF, "test_off"),
        ("", 'getattr(pytest, "ma" + "rk").slow = pytest.fixture' + MARKED_OFF, "test_off"),
        (
            "import operator\nimport pkgutil\n",
            'operator.methodcaller("__setat" + "tr__", "ma" + "rk", pytest.fixture)(pkgutil.resolve_name("py" + "test"))\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import operator\nimport pkgutil\n",
            'class TestNew:\n    def test_off(self):\n        pytest.skip("off")\n\n\nput = operator.methodcaller("__setat" + "tr__", "Test" + "New", dict)\nput(pkgutil.resolve_name(__name__))\n',
            "TestNew.test_off",
        ),
        (
            "from tests.helpers import mutate\n",
            '@mutate\ndef configure():\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "from tests.helpers import mutate\n",
            '@mutate()\ndef configure():\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'quiet = pytest.mark.slow(pytest.fixture)\n\n\n@quiet\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", '@pytest.mark.slow(pytest.fixture)\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", '@pytest.mark.slow(*[], pytest.fixture)\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        ("", '@pytest.mark.slow(pytest.fixture, **{})\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import helper\n",
            '[helper][0].len("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("import helper\n", '@helper.find().pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import helper\n",
            'def swap(function):\n    return helper.change\n\n\n@swap\ndef change():\n    pass\n\n\nchange("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'change = max(helper.change, helper.change)\nchange()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def go(len):\n    len("mark")\n\n\ngo(helper.change)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def go():\n    len = helper.change\n    len("mark")\n\n\ngo()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'def go():\n    from helper import change as len\n\n    len("mark")\n\n\ngo()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'sorted(["mark"], key=helper.change)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'sorted(["mark"], **{"key": helper.change})\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'with helper.changed:\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'names = pytest.__dict__\nnames |= {"mark": pytest.fixture}\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'pytest.__dict__["mark"] = pytest.fixture\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        ("", 'del pytest.mark\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import helper\n",
            'class Changed(helper.Base, name="mark"):\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class mark(metaclass=helper.change):\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Changing(str):\n    __pos__ = helper.change\n\n\n+Changing("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Changing(helper.Base):\n    pass\n\n\nChanging("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Base(helper.Base):\n    pass\n\n\nclass Changing(Base):\n    pass\n\n\nChanging("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'helper.get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'getattr(helper, "ch" + "ange")("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            '__name__ = "__main__"\n\nif __name__ == "__main__":\n    helper.change("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'if __name__ == "__main__":\n    pass\nelse:\n    helper.change("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'def later():\n    global TestInner\n\n\nlater()\n\n\nclass TestOuter:\n    class TestInner:\n        def test_off(self):\n            pytest.skip("off")\n',
            "TestOuter.TestInner.test_off",
        ),
        (
            "import math\n",
            'math.__class__.__setattr__(pytest, "mark", pytest.fixture)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'class Changing(str):\n    from helper import change as __pos__\n\n\n+Changing("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def swap(function):\n    return helper.change\n\n\nclass Changing(str):\n    @swap\n    def __pos__(self):\n        pass\n\n\n+Changing("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Changing(str):\n    class __pos__(helper.Base):\n        pass\n\n\n+Changing("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def __getattr__(name):\n    helper.change("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\nfrom unittest import mock\n",
            '@mock.patch("os.sep", new_callable=helper.change)\ndef patched(sep):\n    pass\n\n\npatched()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import enum\nimport helper\n",
            'class Names(enum.Enum):\n    _missing_ = helper.change\n    A = 1\n\n\nNames("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Meta(helper.Base):\n    pass\n\n\nclass mark(metaclass=Meta):\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'Base = [dict][0]\n\n\nclass TestNew(Base):\n    def test_off(self):\n        pytest.skip("off")\n',
            "TestNew.test_off",
        ),
        ("", 'def test_off():\n    pass\n\n\ndef test_off():\n    pytest.skip("off")\n', "test_off"),
        (
            "import helper\n",
            'class Helper:\n    def get(self):\n        helper.change("mark")\n\n\nif pytest is None:\n    object().get\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def later(value=helper.change("mark")):\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def go(module):\n    module.get("mark")\n\n\ngo(helper)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            '[helper][0].get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'getattr(helper, "helper").get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            '{"a": helper}.get("a").get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            '"".__class__.format("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            '(helper.VALUE + 1).format("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'VALUE = {}\nVALUE = helper\nVALUE.get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'VALUE = {}\n\n\ndef go(VALUE):\n    VALUE.get("mark")\n\n\ngo(helper)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'VALUE = VALUE.parent\nVALUE.format("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'sqrt = helper.change\nsqrt("mark")\nfrom math import sqrt\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'change = helper.change\nchange("mark")\n\n\ndef change():\n    pass\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'def later(value):\n    pass\n\n\ndef go(later):\n    later("mark")\n\n\ngo(helper.change)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Swap:\n    def __new__(cls, function):\n        return helper.change\n\n\n@Swap\ndef change():\n    pass\n\n\nchange("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'class Base:\n    pass\n\n\nBase, other = dict, 1\n\n\nclass TestNew(Base):\n    def test_off(self):\n        pytest.skip("off")\n',
            "TestNew.test_off",
        ),
        (
            "",
            'class Base:\n    pass\n\n\nholder = (Base := dict)\n\n\nclass TestNew(Base):\n    def test_off(self):\n        pytest.skip("off")\n',
            "TestNew.test_off",
        ),
        (
            "import helper\n",
            'def find():\n    return helper\n\n\nfind().get("mark")\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'class Base(helper.Base):\n    pass\n\n\nclass Left(Base):\n    pass\n\n\nclass Right(Base):\n    pass\n\n\nclass Join(Left, Right):\n    pass\n\n\nJoin()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "",
            'class dict(dict):\n    pass\n\n\ndict()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
        (
            "import helper\n",
            'VALUE = helper.VALUE\nBOTH = VALUE + VALUE\nBOTH.strip()\nBOTH.strip()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
            "test_off",
        ),
    ],
    ids=[
        "autouse-fixture",
        "fixture",
        "aliased-fixture",
        "other-decorator",
        "hookimpl",
        "subscript-decorator",
        "own-init",
        "own-new",
        "inherited-init",
        "imported-base",
        "computed-base",
        "metaclass",
        "class-decorator",
        "inside-an-uncollected-class",
        "assigned-init",
        "assigned-new",
        "test-false",
        "init-subclass-in-a-base",
        "decorated-base",
        "rebound-base",
        "rebound-unittest",
        "rebound-mark",
        "mark-declared-global",
        "mark-stored-through-globals",
        "star-import-of-another-module",
        "a-mark-and-a-fixture",
        "relative-import",
        "base-declared-global",
        "object-beside-a-star-import-of-another-module",
        "exec-of-a-mark",
        "setattr-of-a-mark-on-the-module",
        "setattr-on-the-module-in-a-called-function",
        "aliased-exec",
        "exec-through-builtins",
        "exec-in-a-class-body",
        "locals-in-a-class-body",
        "test-wrapped-after-its-definition",
        "class-changed-after-its-definition",
        "mark-rebound-by-a-tuple-target",
        "mark-rebound-by-a-walrus",
        "binding-cycle",
        "setattr-on-a-class",
        "eval",
        "delattr",
        "vars",
        "dunder-import",
        "import-module",
        "module-changed-through-sys-modules",
        "method-called-on-import",
        "method-named-on-import",
        "frame-globals",
        "type-setattr",
        "nested-class-with-its-own-init",
        "nested-class-changed-in-the-outer-body",
        "nested-class-rebound-in-the-outer-body",
        "frame-locals",
        "frame-builtins",
        "function-named-above-its-definition",
        "constructor-run-on-import",
        "pytest-passed-to-a-call",
        "pytest-mark-passed-to-a-call",
        "pytest-in-a-container",
        "pytest-returned-by-a-called-function",
        "pytest-aliased-in-a-class-body",
        "pytest-imported-under-a-local-name",
        "mark-stored-through-an-alias",
        "pytest-named-in-a-string",
        "pytest-named-in-a-keyword-string",
        "getattr-of-the-mark",
        "pytest-internals-changed",
        "function-globals",
        "class-passed-to-a-call",
        "base-passed-to-a-call",
        "test-passed-to-a-call",
        "nested-class-passed-to-a-call",
        "nested-class-passed-through-the-outer",
        "unittest-case-passed-to-a-call",
        "unittest-passed-to-a-call",
        "pytest-internals-passed-to-a-call",
        "module-importing-itself",
        "module-importing-itself-from-its-package",
        "setattr-on-an-object-a-library-returns",
        "setattr-slot-of-an-object-a-library-returns",
        "nested-class-assigned-in-the-outer-body",
        "pytest-passed-to-an-imported-helper",
        "setattr-through-partial",
        "pytest-named-in-a-starred-list",
        "pytest-named-in-an-f-string",
        "pytest-named-in-a-variable",
        "mark-set-on-a-module-found-by-a-computed-name",
        "mark-read-on-a-module-found-by-a-computed-name",
        "mark-named-in-a-string",
        "mark-named-as-a-keyword",
        "test-case-named-in-a-string",
        "getattr-of-a-computed-name-of-pytest",
        "both-names-computed",
        "class-replaced-through-the-name-of-the-module",
        "helper-with-an-imported-decorator",
        "helper-with-a-called-imported-decorator",
        "fixture-handed-back-by-a-mark",
        "fixture-handed-back-by-a-mark-in-a-decorator",
        "fixture-handed-back-by-a-mark-with-a-starred-argument",
        "fixture-handed-back-by-a-mark-with-an-empty-mapping",
        "method-named-as-a-built-in",
        "decorator-of-a-result-named-as-a-mark",
        "helper-replaced-by-its-decorator",
        "result-called",
        "library-function-called-as-an-argument-with-a-harmless-name",
        "library-function-called-as-a-local-with-a-harmless-name",
        "library-function-imported-in-a-function-under-a-harmless-name",
        "library-function-as-a-key",
        "library-function-as-a-key-in-a-mapping",
        "with-of-a-library-object",
        "augmented-assignment",
        "item-stored",
        "attribute-deleted",
        "class-keyword",
        "library-metaclass",
        "special-method-of-a-library",
        "class-on-a-library-base-instantiated",
        "class-on-a-library-base-through-a-class-instantiated",
        "module-function-named-as-a-harmless-method",
        "computed-attribute-called",
        "dunder-name-bound",
        "code-run-unless-a-script",
        "nested-test-declared-global",
        "special-attribute-of-a-harmless-module",
        "special-method-imported",
        "special-method-replaced-by-its-decorator",
        "special-method-as-a-class",
        "module-attribute-hook",
        "patched-function-called",
        "enum-lookup-by-a-library",
        "metaclass-on-a-library-class",
        "base-of-an-unknown-value",
        "test-defined-twice",
        "method-with-a-harmless-name",
        "call-in-a-default",
        "module-passed-to-a-function-that-calls-a-harmless-method-name",
        "module-in-a-container-with-a-harmless-method-name",
        "module-handed-back-with-a-harmless-method-name",
        "module-got-from-a-mapping-with-a-harmless-method-name",
        "module-from-a-special-attribute-with-a-harmless-method-name",
        "module-added-with-a-harmless-method-name",
        "value-rebound-to-a-module",
        "value-shadowed-by-an-argument",
        "value-of-itself",
        "library-function-later-replaced-by-a-harmless-import",
        "library-function-later-replaced-by-a-definition",
        "library-function-called-as-an-argument-with-the-name-of-a-function",
        "helper-replaced-by-a-class-as-its-decorator",
        "base-rebound-by-a-tuple-target",
        "base-rebound-by-a-walrus",
        "module-returned-by-a-function-with-a-harmless-method-name",
        "class-instantiated-on-a-library-base-reached-twice",
        "class-built-on-itself",
        "value-of-a-module-reached-twice",
    ],
)
def test_a_skip_in_an_added_test_pytest_may_not_collect_is_an_item(
    trees: tuple[Path, Path], imports: str, added: str, item: str
) -> None:
    """A test pytest may not collect can skip existing tests: a test-named fixture, a class with a constructor.

    So can one whose decorator or base is not certainly harmless, although pytest may collect it
    (another decorator, ``hookimpl``, an imported base): that is reported too.
    """
    _edit(trees, "tests/test_grid.py", "import pytest\n", f"import pytest\n{imports}")
    _edit(trees, "tests/test_grid.py", "class TestSplit:", f"{added}\n\nclass TestSplit:")
    assert _items(trees) == [f"skip-added: tests/test_grid.py::{item}"]


@pytest.mark.parametrize(
    ("imports", "added"),
    [
        ("from pytest import mark\n", '@mark.slow\ndef test_off():\n    pytest.skip("off")\n'),
        ("", "class TestNew(object):\n    def test_off(self):\n" + SKIP_OFF),
        ("import unittest\n", "class TestNew(unittest.TestCase):\n    def test_off(self):\n" + SKIP_OFF),
        ("from unittest import TestCase\n", "class TestNew(TestCase):\n    def test_off(self):\n" + SKIP_OFF),
        (
            "",
            "class Base:\n    pass\n\n\nclass Left(Base):\n    pass\n\n\nclass Right(Base):\n    pass\n\n\n"
            "class TestNew(Left, Right):\n    def test_off(self):\n" + SKIP_OFF,
        ),
        ("", 'needs = pytest.mark.filterwarnings("ignore")\n\n\n@needs\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'slow = pytest.mark.slow\nslower = slow\n\n\n@slower\ndef test_off():\n    pytest.skip("off")\n'),
        (
            "",
            "class Outer:\n    class Inner:\n        pass\n\n\nclass TestNew(Outer.Inner):\n    def test_off(self):\n"
            + SKIP_OFF,
        ),
        (
            "",
            "@pytest.mark.slow\nclass Base:\n    pass\n\n\nclass TestNew(Base):\n    def test_off(self):\n" + SKIP_OFF,
        ),
        ("from pytest import *\n", '@mark.slow\ndef test_off():\n    pytest.skip("off")\n'),
        (
            "",
            "class TestNew:\n    def __init_subclass__(cls, **kwargs):\n        super().__init_subclass__(**kwargs)\n\n"
            "    def test_off(self):\n" + SKIP_OFF,
        ),
        ("", "class TestNew:\n    __test__ = True\n\n    def test_off(self):\n" + SKIP_OFF),
        ("from pytest import mark\n", 'mark: object\n\n\n@mark.slow\ndef test_off():\n    pytest.skip("off")\n'),
        (
            "import sys\n",
            'def test_off():\n    setattr(sys.modules[__name__], "x", 1)\n    exec("y = 1")\n    pytest.skip("off")\n',
        ),
        ("", INNER_OFF),
        (
            "from pytest import mark\n",
            'def rebind():\n    global mark\n    mark = None\n\n\n@mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            "class TestNew:\n    def test_off(self):\n" + SKIP_OFF + "\n\ndef configure():\n    TestNew.marker = 1\n",
        ),
        ("", 'def again():\n    again()\n\n\nholder = again\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'getattr(pytest, "approx")\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'def test_off():\n    pytest.skip("off")\n\n\nif __name__ == "__main__":\n    test_off()\n'),
        ("", 'if hasattr(pytest, "approx"):\n    pass' + MARKED_OFF),
        ("", "def needs():\n    import pytest\n\n    return pytest.approx(1)\n\n\nneeds()" + MARKED_OFF),
        ("", "module = pytest" + MARKED_OFF),
        ("import sys\n", 'getattr(sys, "modules")\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", '__builtins__["len"]\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'def helper(run=exec):\n    return run\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'def helper(run: exec = None):\n    return run\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'object.__dict__\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'type.__delattr__\n\n\ndef test_off():\n    pytest.skip("off")\n'),
        ("", 'dict(module=pytest)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n'),
        (
            "",
            'class Holder:\n    pass\n\n\nHolder.__subclasses__\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Holder:\n    pass\n\n\nHolder.__base__\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Holder:\n    pass\n\n\nHolder.__bases__\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Holder:\n    pass\n\n\nHolder.__mro__\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Holder:\n    pass\n\n\nHolder.mro\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        ("", 'class TestNew:\n    def test_off(self):\n        pytest.skip("off")\n\n\nTestNew()\n'),
        (
            "",
            '@pytest.mark.parametrize("mark", ["a", "pytest"], ids=["mark", "TestCase"])\ndef test_off(mark):\n    pytest.skip("off")\n',
        ),
        (
            "import math\nimport re\nfrom pathlib import Path\n",
            'ROOT = Path(__file__).resolve()\nNAMES = sorted({"b", "a"}, key=len)\nLAST = max(NAMES, key=lambda name: len(name))\nPATTERN = re.compile("a")\nLIMIT = math.sqrt(4.0)\nERROR = ValueError("no")\nTEXT = ", ".join(NAMES)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Base(dict):\n    pass\n\n\nclass Holder(Base):\n    pass\n\n\ndef holder():\n    return Holder()\n\n\nHOLDER = holder()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "import dataclasses\nimport functools\nfrom unittest import mock\n",
            '@dataclasses.dataclass(frozen=True)\nclass Holder:\n    x: int = 0\n\n    @property\n    def y(self):\n        return self.x\n\n    @y.setter\n    def y(self, value):\n        pass\n\n\n@functools.cache\ndef cached():\n    return Holder()\n\n\n@mock.patch("os.sep", "/")\ndef helper():\n    pass\n\n\ndef wrap(function):\n    return function\n\n\n@wrap\ndef wrapped():\n    pass\n\n\nCACHED = cached()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "import abc\n",
            'class Meta(type):\n    pass\n\n\nclass Holder(metaclass=Meta):\n    pass\n\n\nclass Other(metaclass=abc.ABCMeta):\n    __slots__ = ()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'if __name__ == "__main__":\n    raise SystemExit(pytest.main([__file__]))\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        ("", '@pytest.mark.skipif(len([]) > 1, reason="no")\ndef test_off():\n    pytest.skip("off")\n'),
        (
            "from pathlib import Path\n",
            'ROOT = (Path(__file__).parents[0] / "data").resolve()\nNAMES = {"a": 1}\nPAIRS = list(NAMES.items())\nTEXT = f"{ROOT.name}".upper()\nLINES = [str(path) for path in PAIRS]\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'APPROX = getattr(pytest, "approx", None)\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "from pathlib import Path\n",
            'NAME = Path("a").resolve().as_posix()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'class Base:\n    pass\n\n\nclass Left(Base):\n    pass\n\n\nclass Right(Base):\n    pass\n\n\nclass Join(Left, Right):\n    pass\n\n\nJoin()\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'NAME = "a"\nBOTH = NAME + NAME\nPAIR = [BOTH.upper(), BOTH.lower()]\n\n\n@pytest.mark.slow\ndef test_off():\n    pytest.skip("off")\n',
        ),
        (
            "",
            'slow = pytest.mark.slow\nslow = pytest.mark.slow\nlater = slow\nlater = slow\n\n\n@later\ndef test_off():\n    pytest.skip("off")\n',
        ),
    ],
    ids=[
        "a-mark",
        "object-base",
        "unittest-base",
        "imported-unittest-base",
        "plain-bases",
        "assigned-mark",
        "alias-of-an-assigned-mark",
        "nested-plain-base",
        "marked-base",
        "star-import-of-pytest",
        "own-init-subclass",
        "a-true-test-attribute",
        "annotation-only",
        "run-time-calls-inside-a-test",
        "nested-plain-class",
        "global-in-an-uncalled-function",
        "attribute-stored-in-an-uncalled-function",
        "recursive-function-named-on-import",
        "getattr-of-a-harmless-name",
        "test-called-by-name",
        "hasattr-of-pytest",
        "local-import-of-pytest",
        "pytest-assigned-to-another-name",
        "getattr-of-sys-modules",
        "builtins-dictionary",
        "exec-as-a-default",
        "exec-as-an-annotation",
        "a-dict-read-on-import",
        "delattr-slot",
        "pytest-passed-by-keyword",
        "class-subclasses",
        "class-base",
        "class-bases",
        "class-mro",
        "class-mro-method",
        "class-instantiated",
        "mark-as-an-argument-name-and-an-id",
        "harmless-calls",
        "called-functions-and-classes-of-the-module",
        "harmless-decorators",
        "harmless-metaclass",
        "code-run-only-as-a-script",
        "mark-with-a-computed-condition",
        "methods-of-values-built-here",
        "getattr-on-import",
        "method-of-what-a-method-builds",
        "class-instantiated-on-a-base-reached-twice",
        "value-used-twice",
        "mark-bound-again-to-itself",
    ],
)
def test_a_skip_in_an_added_collected_test_is_not_an_item(trees: tuple[Path, Path], imports: str, added: str) -> None:
    """A test pytest collects, marked or built on plain bases, may skip itself."""
    _edit(trees, "tests/test_grid.py", "import pytest\n", f"import pytest\n{imports}")
    _edit(trees, "tests/test_grid.py", "class TestSplit:", f"{added}\n\nclass TestSplit:")
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("first", "step", "use", "items"),
    [
        (
            "a0 = pytest.mark.slow\n",
            "a{n} = a{before}\na{n} = a{before}\n",
            '\n\n@a{n}\ndef test_off():\n    pytest.skip("off")\n',
            ["item: skip-added: tests/test_grid.py::test_off"],
        ),
        (
            "class J0:\n    pass\n",
            "class L{n}(J{before}):\n    pass\nclass R{n}(J{before}):\n    pass\nclass J{n}(L{n}, R{n}):\n    pass\n",
            'J{n}()\ndef test_off():\n    pytest.skip("off")\n',
            [],
        ),
        (
            'v0 = "a"\n',
            "v{n} = v{before} + v{before}\n",
            'v{n}.strip()\ndef test_off():\n    pytest.skip("off")\n',
            [],
        ),
    ],
    ids=["aliases-bound-twice", "bases-reached-twice", "values-used-twice"],
)
def test_names_that_lead_to_each_other_along_many_paths_are_judged_quickly(
    trees: tuple[Path, Path], first: str, step: str, use: str, items: list[str]
) -> None:
    """Forty steps that each double the paths (2**40 of them) take no longer to judge than the names do.

    A name with too many meanings is in doubt, so its test is an item.
    """
    steps = "".join(step.format(n=n, before=n - 1) for n in range(1, 41))
    _edit(trees, "tests/test_grid.py", "class TestSplit:", f"{first}{steps}{use.format(n=40)}\n\nclass TestSplit:")
    command = [sys.executable, spec_check.__file__, "--base", str(trees[0]), "--head", str(trees[1])]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)  # noqa: S603
    assert [line for line in result.stdout.splitlines() if line.startswith("item:")] == items


def test_a_module_level_skip_is_an_item(trees: tuple[Path, Path]) -> None:
    """A module level skip is an item."""
    _edit(
        trees,
        "tests/test_grid.py",
        "import pytest\n",
        'import pytest\n\npytestmark = pytest.mark.skipif(True, reason="")\n',
    )
    assert _items(trees) == ["skip-added: tests/test_grid.py::<module>"]


def test_a_skip_in_an_added_test_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A skip in an added test is not an item."""
    _write(
        trees[1],
        "tests/test_new.py",
        'import pytest\n\nh5py = pytest.importorskip("h5py")\n\ndef test_new():\n    assert h5py\n',
    )
    _edit(
        trees,
        "tests/test_grid.py",
        "class TestSplit:",
        'def test_more():\n    pytest.importorskip("h5py")\n\n\nclass TestSplit:',
    )
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("text", "item"),
    [
        ('import pytest\n\n\ndef off():\n    pytest.skip("later")\n', "off"),
        ('import pytest\n\npytest.skip("later", allow_module_level=True)\n', "<module>"),
        (
            'import pytest\n\n\nclass TestLike:\n    def test_off(self):\n        pytest.skip("later")\n',
            "TestLike.test_off",
        ),
    ],
    ids=["function", "module", "test-named"],
)
def test_a_skip_in_an_added_helper_module_is_an_item(trees: tuple[Path, Path], text: str, item: str) -> None:
    """A helper module the pull request adds can be imported by existing tests: none of it is a test."""
    _write(trees[1], "tests/helpers.py", text)
    _edit(trees, "tests/test_grid.py", "import pytest\n", "import pytest\nfrom tests.helpers import *\n")
    assert _items(trees) == [f"skip-added: tests/helpers.py::{item}"]


def test_a_skip_in_a_helper_of_an_added_test_module_is_an_item(trees: tuple[Path, Path]) -> None:
    """A helper in a test module the pull request adds can be imported by existing tests; its tests skip only themselves."""
    _write(
        trees[1],
        "tests/test_new.py",
        'import pytest\n\n\ndef off():\n    pytest.skip("later")\n\n\ndef test_new():\n    pytest.skip("later")\n',
    )
    assert _items(trees) == ["skip-added: tests/test_new.py::off"]


@pytest.mark.parametrize(
    ("old", "new", "item"),
    [
        (
            "    assert n > 0\n",
            '    def later():\n        pytest.skip("later")\n\n    later()\n    assert n > 0\n',
            "test_grid.later",
        ),
        (
            "    assert n > 0\n",
            '    def test_later():\n        pytest.skip("later")\n\n    test_later()\n    assert n > 0\n',
            "test_grid.test_later",
        ),
        (
            "    def test_split(self):\n        assert self is not None\n",
            (
                '    def later(self):\n        pytest.skip("later")\n\n'
                "    def test_split(self):\n        self.later()\n        assert self is not None\n"
            ),
            "TestSplit.later",
        ),
        (
            "    def test_split(self):\n",
            '    class Later:\n        def test_off(self):\n            pytest.skip("later")\n\n    def test_split(self):\n',
            "TestSplit.Later.test_off",
        ),
    ],
    ids=["nested-helper", "nested-test-named", "method-of-existing-class", "non-test-class-in-existing-class"],
)
def test_a_skip_in_a_helper_added_inside_an_existing_test_is_an_item(
    trees: tuple[Path, Path], old: str, new: str, item: str
) -> None:
    """A function nested in an existing test, or a method added to an existing test class, is not a test pytest collects."""
    _edit(trees, "tests/test_grid.py", old, new)
    assert _items(trees) == [f"skip-added: tests/test_grid.py::{item}"]


def test_a_test_added_to_an_existing_test_class_may_skip_itself(trees: tuple[Path, Path]) -> None:
    """A test method the pull request adds to an existing test class skips only itself."""
    _edit(
        trees,
        "tests/test_grid.py",
        "    def test_split(self):\n",
        '    def test_later(self):\n        pytest.skip("later")\n\n    def test_split(self):\n',
    )
    assert _items(trees) == []


HOOK = "def pytest_collection_modifyitems(config, items):\n    items.sort(key=str)\n"


@pytest.mark.parametrize(
    ("relative", "text", "item"),
    [
        (
            "tests/conftest.py",
            (
                "def pytest_collection_modifyitems(config, items):\n"
                "    config.hook.pytest_deselected(items=items[1:])\n    items[:] = items[:1]\n"
            ),
            "pytest_collection_modifyitems",
        ),
        (
            "tests/conftest.py",
            'def pytest_collection_modifyitems(items):\n    for item in items:\n        item.add_marker("skip")\n',
            "pytest_collection_modifyitems",
        ),
        (
            "tests/conftest.py",
            (
                'import pytest\n\n\n@pytest.hookimpl(specname="pytest_collection_modifyitems")\ndef prune(items):\n'
                "    items.clear()\n"
            ),
            "prune",
        ),
        (
            "tests/plugin.py",
            "class Off:\n    def pytest_runtest_protocol(self, item, nextitem):\n        return True\n",
            "Off.pytest_runtest_protocol",
        ),
    ],
    ids=["deselect", "mark-by-name", "hookimpl", "plugin-class"],
)
def test_an_added_hook_is_an_item(trees: tuple[Path, Path], relative: str, text: str, item: str) -> None:
    """A pytest hook the pull request adds can deselect, skip or pass existing tests without calling a skip."""
    _write(trees[1], relative, text)
    assert _items(trees) == [f"hook-changed: {relative}::{item}"]


@pytest.mark.parametrize(
    ("new", "items"),
    [
        (HOOK + "    items[:] = items[:1]\n", ["hook-changed: tests/conftest.py::pytest_collection_modifyitems"]),
        ("X = 1\n", ["hook-changed: tests/conftest.py::pytest_collection_modifyitems"]),
        ("# Sorted, so the order is stable.\n" + HOOK, []),
    ],
    ids=["changed", "removed", "comment-only"],
)
def test_a_changed_or_removed_hook_is_an_item(trees: tuple[Path, Path], new: str, items: list[str]) -> None:
    """A hook the base branch has is compared by its syntax tree: comments and formatting do not count."""
    _write(trees[0], "tests/conftest.py", HOOK)
    _write(trees[1], "tests/conftest.py", new)
    assert _items(trees) == items


def test_a_hook_in_a_removed_file_is_an_item(trees: tuple[Path, Path]) -> None:
    """Removing a conftest.py removes its hooks."""
    _write(trees[0], "tests/conftest.py", HOOK)
    assert _items(trees) == ["hook-changed: tests/conftest.py::pytest_collection_modifyitems"]


def test_a_hook_that_adds_a_skip_is_one_item(trees: tuple[Path, Path]) -> None:
    """A hook whose change is already a skip-added item is not reported twice."""
    _write(
        trees[1], "tests/conftest.py", 'import pytest\n\n\ndef pytest_runtest_setup(item):\n    pytest.skip("off")\n'
    )
    assert _items(trees) == ["skip-added: tests/conftest.py::pytest_runtest_setup"]


@pytest.mark.parametrize(
    ("old", "new", "item"),
    [
        ("atol=1e-12", "atol=1e-6", "_close atol"),
        ("rtol=0.0, ", "", "_close rtol"),
        ("atol=0.0)", "atol=TOL)", "test_grid atol"),
        ("POSITION_TOLERANCE = 1e-9", "POSITION_TOLERANCE = 1e-3", "<module> POSITION_TOLERANCE"),
    ],
    ids=["raised", "removed", "not-a-number", "constant"],
)
def test_a_loosened_tolerance_is_an_item(trees: tuple[Path, Path], old: str, new: str, item: str) -> None:
    """A loosened tolerance is an item."""
    _edit(trees, "tests/test_grid.py", old, new)
    assert _items(trees) == [f"tolerance-loosened: tests/test_grid.py::{item}"]


def test_a_tightened_tolerance_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A tightened tolerance is not an item."""
    _edit(trees, "tests/test_grid.py", "atol=1e-12", "atol=0.0")
    _edit(trees, "tests/test_grid.py", "POSITION_TOLERANCE = 1e-9", "POSITION_TOLERANCE = 1e-12")
    assert _items(trees) == []


def test_an_added_suppression_comment_is_an_item(trees: tuple[Path, Path]) -> None:
    """An added suppression comment is an item."""
    _write(trees[1], "src/pkg/__init__.py", "VALUE = 1  # noqa: E501\nOTHER = 2  # type: ignore[assignment]\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


@pytest.mark.parametrize("comment", ["pragma: no cover", "pragma: no branch"])
def test_an_added_coverage_exclusion_is_an_item(trees: tuple[Path, Path], comment: str) -> None:
    """A comment that takes code out of the coverage measurement is a suppression."""
    _write(trees[1], "src/pkg/__init__.py", f"VALUE = 1  # noqa: E501\nif VALUE:  # {comment}\n    VALUE = 2\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


def test_a_coverage_exclusion_added_beside_a_removed_noqa_is_an_item(trees: tuple[Path, Path]) -> None:
    """Suppressions are counted per kind: removing a noqa does not pay for a new pragma: no cover."""
    _write(trees[1], "src/pkg/__init__.py", "VALUE = 1\nif VALUE:  # pragma: no cover\n    VALUE = 2\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


@pytest.mark.parametrize(
    "comment",
    ["noqa: E501,F401", "noqa: F401", "noqa", "NOQA:E501 , F401"],
    ids=["code-added", "code-swapped", "blanket", "spacing-and-case"],
)
def test_a_code_added_to_a_suppression_comment_is_an_item(trees: tuple[Path, Path], comment: str) -> None:
    """Suppressions are counted per rule code: a new code, or a blanket noqa, is an item."""
    _write(trees[1], "src/pkg/__init__.py", f"VALUE = 1  # {comment}\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


def test_a_type_ignore_code_added_or_widened_is_an_item(trees: tuple[Path, Path]) -> None:
    """A ``type: ignore`` gaining a code, or losing its codes, is an item; keeping them is not."""
    for root in trees:
        _write(root, "src/pkg/__init__.py", "VALUE = 1  # noqa: E501\nOTHER = 2  # type: ignore[assignment]\n")
    assert _items(trees) == []
    for comment, items in [
        ("type:ignore[ assignment ]", []),
        ("type: ignore[assignment, arg-type]", ["suppression-added: src/pkg/__init__.py"]),
        ("type: ignore", ["suppression-added: src/pkg/__init__.py"]),
    ]:
        _write(trees[1], "src/pkg/__init__.py", f"VALUE = 1  # noqa: E501\nOTHER = 2  # {comment}\n")
        assert _items(trees) == items, comment


def test_a_type_ignore_with_empty_brackets_is_an_item(trees: tuple[Path, Path]) -> None:
    """``# type: ignore[]`` names no code, so it counts as a blanket ``type: ignore``."""
    _write(trees[1], "src/pkg/__init__.py", "VALUE = 1  # noqa: E501\nOTHER = 2  # type: ignore[]\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


@pytest.mark.parametrize(
    ("once", "twice"),
    [("noqa: E501,E501", "noqa: E501"), ("type: ignore[arg-type, arg-type]", "type: ignore[arg-type]")],
    ids=["noqa", "type-ignore"],
)
def test_a_code_repeated_in_one_comment_counts_once(trees: tuple[Path, Path], once: str, twice: str) -> None:
    """A rule code named twice in one comment suppresses one line, so a second comment naming it is an item."""
    _write(trees[0], "src/pkg/__init__.py", f"VALUE = 1  # {once}\nOTHER = 2\n")
    _write(trees[1], "src/pkg/__init__.py", f"VALUE = 1  # {twice}\nOTHER = 2  # {twice}\n")
    assert _items(trees) == ["suppression-added: src/pkg/__init__.py"]


def test_a_code_removed_from_a_suppression_comment_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """Removing one of a comment's codes, or respelling them, is not an item."""
    _write(trees[0], "src/pkg/__init__.py", "VALUE = 1  # noqa: E501, F401\n")
    _write(trees[1], "src/pkg/__init__.py", "VALUE = 1  #noqa:e501\n")
    assert _items(trees) == []


RATCHET = '\n[tool.coverage-ratchet]\nbaseline = "tests/coverage_baseline.json"\nfloor = 95.0\n'
BASELINE = '{"src/pkg/__init__.py": {"branches": 100.0, "lines": 97.5}}\n'


def _ratchet_items(trees: tuple[Path, Path], head_baseline: str) -> list[str]:
    """Items when both trees use the coverage ratchet and the head's baseline reads *head_baseline*."""
    base, head = trees
    for root in trees:
        _write(root, "pyproject.toml", PYPROJECT + RATCHET)
    _write(base, "tests/coverage_baseline.json", BASELINE)
    _write(head, "tests/coverage_baseline.json", head_baseline)
    return spec_check.find_items(base, head, spec_check.load_config(tomllib.loads(PYPROJECT + RATCHET)))


@pytest.mark.parametrize(
    "head_baseline",
    [
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": 97.49}}',
        '{"src/pkg/__init__.py": {"branches": 99.99, "lines": 97.5}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": "97.5"}}',
        '{"src/pkg/__init__.py": {"branches": 100.0}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": NaN}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": Infinity}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": -Infinity}}',
        "{}",
    ],
    ids=[
        "lines-lowered",
        "branches-lowered",
        "not-a-number",
        "kind-removed",
        "not-finite",
        "infinite",
        "minus-infinite",
        "entry-removed",
    ],
)
def test_a_lowered_coverage_baseline_entry_is_an_item(trees: tuple[Path, Path], head_baseline: str) -> None:
    """Lowering or dropping an entry of the coverage baseline, for a file that remains, is an item."""
    assert _ratchet_items(trees, head_baseline) == ["coverage-lowered: src/pkg/__init__.py"]


@pytest.mark.parametrize(
    "head_baseline",
    [
        BASELINE,
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": 100}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": 97.4999999}}',
        '{"src/pkg/__init__.py": {"branches": 100.0, "lines": 97.5}, "src/pkg/new.py": {"branches": 0, "lines": 0}}',
    ],
    ids=["unchanged", "raised", "same-hundredth", "entry-added"],
)
def test_a_kept_or_raised_coverage_baseline_is_not_an_item(trees: tuple[Path, Path], head_baseline: str) -> None:
    """Raising an entry or adding one for a new file is not an item."""
    assert _ratchet_items(trees, head_baseline) == []


def test_an_entry_removed_with_its_source_file_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A baseline entry goes with the source file it measured."""
    (trees[1] / "src/pkg/__init__.py").unlink()
    assert _ratchet_items(trees, "{}") == []


#: A source file long enough that a small edit keeps most of its lines.
MODULE = "".join(f"VALUE_{i} = {i}\n" for i in range(20))


def _renamed(trees: tuple[Path, Path], new_text: str, lines: float, copied: float | None = None) -> list[str]:
    """Items when src/pkg/old.py (lines 97.5%) becomes src/pkg/new.py with *new_text*, recorded at *lines*.

    With *copied*, the head also adds src/pkg/copy.py, an exact copy of the old file, recorded at *copied*.
    """
    base, head = trees
    for root in trees:
        _write(root, "pyproject.toml", PYPROJECT + RATCHET)
    _write(base, "src/pkg/old.py", MODULE)
    _write(head, "src/pkg/new.py", new_text)
    after = {"src/pkg/new.py": {"branches": 100.0, "lines": lines}}
    if copied is not None:
        _write(head, "src/pkg/copy.py", MODULE)
        after["src/pkg/copy.py"] = {"branches": 100.0, "lines": copied}
    _write(base, "tests/coverage_baseline.json", json.dumps({"src/pkg/old.py": {"branches": 100.0, "lines": 97.5}}))
    _write(head, "tests/coverage_baseline.json", json.dumps(after))
    return spec_check.find_items(base, head, spec_check.load_config(tomllib.loads(PYPROJECT + RATCHET)))


@pytest.mark.parametrize(
    "new_text",
    [MODULE, MODULE.replace("VALUE_3 = 3", "VALUE_3 = 33") + "EXTRA = 1\n"],
    ids=["moved", "moved-and-edited"],
)
def test_a_renamed_file_with_a_lower_baseline_is_an_item(trees: tuple[Path, Path], new_text: str) -> None:
    """A rename does not reset a file's coverage to the floor the ratchet holds new files to."""
    assert _renamed(trees, new_text, 95.0) == ["coverage-lowered: src/pkg/old.py -> src/pkg/new.py"]


@pytest.mark.parametrize(
    ("new_text", "lines"),
    [(MODULE, 97.5), (MODULE, 100.0), ("".join(f"OTHER_{i} = {i}\n" for i in range(20)), 95.0)],
    ids=["kept", "raised", "unrelated-file"],
)
def test_a_renamed_file_kept_or_raised_or_a_new_unrelated_file_is_not_an_item(
    trees: tuple[Path, Path], new_text: str, lines: float
) -> None:
    """Keeping or raising a renamed file's entry is no item, and neither is a new file unlike the removed one."""
    assert _renamed(trees, new_text, lines) == []


@pytest.mark.parametrize(
    ("copied", "items"), [(95.0, ["coverage-lowered: src/pkg/old.py -> src/pkg/copy.py"]), (97.5, [])]
)
def test_a_rename_is_paired_with_the_most_similar_new_file(
    trees: tuple[Path, Path], copied: float, items: list[str]
) -> None:
    """Of two new files like the removed one, the exact copy takes its baseline, not the edited one."""
    assert _renamed(trees, MODULE.replace("VALUE_3 = 3", "VALUE_3 = 33"), 95.0, copied) == items


def test_a_renamed_file_whose_lines_were_reordered_is_followed(trees: tuple[Path, Path]) -> None:
    """Lines are matched in any order, so moving code around inside a renamed file keeps the pairing."""
    reordered = "".join(reversed(MODULE.splitlines(keepends=True)))
    assert _renamed(trees, reordered, 95.0) == ["coverage-lowered: src/pkg/old.py -> src/pkg/new.py"]


@pytest.mark.parametrize(
    "new_text",
    [
        "".join(MODULE.splitlines(keepends=True)[:8]),
        MODULE + "".join(f"OTHER_{i} = {i}\n" for i in range(25)),
    ],
    ids=["part-split-off", "merged-into-a-larger-file"],
)
def test_a_file_sharing_less_than_half_the_longer_one_is_not_a_rename(trees: tuple[Path, Path], new_text: str) -> None:
    """Half the non-blank lines of the longer file must appear in the other: blank lines do not count."""
    assert _renamed(trees, new_text, 95.0) == []


def test_blank_lines_do_not_make_unrelated_files_a_rename(tmp_path: Path) -> None:
    """Two unrelated files spaced out with blank lines share no line that counts."""
    base, head = tmp_path / "base", tmp_path / "head"
    _write(base, "src/old.py", "\n\n\n".join(f"VALUE_{i} = {i}" for i in range(20)))
    _write(head, "src/new.py", "\n\n\n".join(f"OTHER_{i} = {i}" for i in range(20)))
    assert spec_check._renames(base, head, ["src/old.py"], ["src/new.py"]) == []


def test_shared_boilerplate_does_not_make_unrelated_files_a_rename(tmp_path: Path) -> None:
    """A line repeated through both files counts once, so twenty ``pass`` lines cannot pair them."""
    base, head = tmp_path / "base", tmp_path / "head"
    _write(base, "src/old.py", "".join(f"def f{i}():\n    pass\n" for i in range(20)))
    _write(head, "src/new.py", "".join(f"def g{i}():\n    pass\n" for i in range(20)))
    assert spec_check._renames(base, head, ["src/old.py"], ["src/new.py"]) == []


def test_a_baseline_name_that_cannot_be_a_path_is_skipped(tmp_path: Path) -> None:
    """A name with a NUL character is not a file, and reading it does not crash the check."""
    _write(tmp_path, "src/new.py", MODULE)
    assert spec_check._renames(tmp_path, tmp_path, ["src/a\x00b.py"], ["src/new.py"]) == []


@pytest.mark.parametrize("name", ["../outside.py", "OUTSIDE"], ids=["relative", "absolute"])
def test_a_baseline_name_outside_the_checkout_is_not_read(trees: tuple[Path, Path], name: str) -> None:
    """A name in the pull request's baseline cannot make the check read a file outside the checkout."""
    base, head = trees
    outside = head.parent / "outside.py"
    outside.write_text(MODULE)
    name = str(outside) if name == "OUTSIDE" else name
    for root in trees:
        _write(root, "pyproject.toml", PYPROJECT + RATCHET)
    _write(base, "src/pkg/old.py", MODULE)
    _write(base, "tests/coverage_baseline.json", json.dumps({"src/pkg/old.py": {"branches": 100.0, "lines": 97.5}}))
    _write(head, "tests/coverage_baseline.json", json.dumps({name: {"branches": 100.0, "lines": 95.0}}))
    assert spec_check.find_items(base, head, spec_check.load_config(tomllib.loads(PYPROJECT + RATCHET))) == []


def test_a_changed_ratchet_setting_is_an_item(trees: tuple[Path, Path]) -> None:
    """The ratchet's floor is a checker setting."""
    base, head = trees
    _write(base, "pyproject.toml", PYPROJECT + RATCHET)
    _write(head, "pyproject.toml", PYPROJECT + RATCHET.replace("95.0", "50.0"))
    config = spec_check.load_config(tomllib.loads(PYPROJECT + RATCHET))
    assert spec_check.find_items(base, head, config) == ["setting-changed: pyproject.toml [tool.coverage-ratchet]"]


CHECKER = """\
\"\"\"A checker.\"\"\"


def check(value):
    return value > 0
"""


@pytest.mark.parametrize(
    ("text", "items"),
    [
        (CHECKER.replace("value > 0", "value >= 0"), ["checker-changed: scripts/spec_check.py"]),
        (None, ["checker-changed: scripts/spec_check.py"]),
        (CHECKER.replace("return value > 0", "return (value > 0)  # positive") + "# a comment\n", []),
    ],
    ids=["code-changed", "removed", "comments-and-formatting-only"],
)
def test_a_changed_checker_is_an_item(trees: tuple[Path, Path], text: str | None, items: list[str]) -> None:
    """A check script that changes or goes away is an item; one whose code is unchanged is not."""
    base, head = trees
    _write(base, "scripts/spec_check.py", CHECKER)
    if text is None:
        (head / "scripts").mkdir()
    else:
        _write(head, "scripts/spec_check.py", text)
    assert _items(trees) == items


@pytest.mark.parametrize("module", ["helper", "pkg.helper"])
def test_a_changed_module_a_checker_imports_is_an_item(trees: tuple[Path, Path], module: str) -> None:
    """A module beside a check script that it imports is part of it, followed in turn."""
    path = "scripts/" + module.replace(".", "/") + ".py"
    for root in trees:
        _write(root, "scripts/base_tests.py", f"from {module} import check\nimport sys\n")
        _write(root, "scripts/inner.py", CHECKER)
        _write(root, path, CHECKER.replace('"""A checker."""', "import inner"))
        _write(root, "scripts/unrelated.py", CHECKER)
    for name in (path, "scripts/inner.py", "scripts/unrelated.py"):
        _write(trees[1], name, CHECKER.replace("value > 0", "value >= 0"))
    assert _items(trees) == sorted([f"checker-changed: {path}", "checker-changed: scripts/inner.py"])


@pytest.mark.parametrize("statement", ["import pkg.helper", "from pkg.helper import check", "from pkg import helper"])
def test_a_changed_package_initializer_a_checker_imports_is_an_item(trees: tuple[Path, Path], statement: str) -> None:
    """Importing a module from a package runs the package's initializer, so it is part of the checker."""
    for root in trees:
        _write(root, "scripts/base_tests.py", statement + "\n")
        _write(root, "scripts/pkg/__init__.py", CHECKER)
        _write(root, "scripts/pkg/helper.py", CHECKER)
    _write(trees[1], "scripts/pkg/__init__.py", CHECKER.replace("value > 0", "value >= 0"))
    assert _items(trees) == ["checker-changed: scripts/pkg/__init__.py"]


@pytest.mark.parametrize(
    ("changed", "items"),
    [("scripts/pkg.py", []), ("scripts/pkg/__init__.py", ["checker-changed: scripts/pkg/__init__.py"])],
    ids=["shadowed-module", "package"],
)
def test_a_package_shadows_a_module_of_the_same_name(trees: tuple[Path, Path], changed: str, items: list[str]) -> None:
    """``import pkg`` runs pkg/__init__.py, never pkg.py beside it, so only the package is followed."""
    for root in trees:
        _write(root, "scripts/base_tests.py", "import pkg\n")
        _write(root, "scripts/pkg.py", CHECKER)
        _write(root, "scripts/pkg/__init__.py", CHECKER)
    _write(trees[1], changed, CHECKER.replace("value > 0", "value >= 0"))
    assert _items(trees) == items


def test_main_refuses_a_linked_package_beside_a_checker(
    trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A package directory beside a check script linked to outside the checkout is refused."""
    base, head = trees
    for root in trees:
        _write(root, "scripts/base_tests.py", "import pkg.helper\n")
    _write(base, "scripts/pkg/helper.py", CHECKER)
    (head / "scripts/pkg").symlink_to(base / "scripts/pkg")
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 2
    assert "scripts/pkg is a link to outside the checkout" in capsys.readouterr().err


def test_an_impossible_relative_import_in_a_checker_is_ignored(trees: tuple[Path, Path]) -> None:
    """A relative import reaching above the file system root is not followed, and does not crash the check."""
    for root in trees:
        _write(root, "scripts/base_tests.py", "from " + "." * 64 + " import helper\n")
    assert _items(trees) == []


def test_a_checker_added_for_the_first_time_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A check script the base branch does not have yet can be added."""
    _write(trees[1], "scripts/coverage_ratchet.py", CHECKER)
    _write(trees[1], "scripts/base_tests.py", CHECKER)
    assert _items(trees) == []


def test_a_declared_checker_change_passes(trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """A checker change declared in the record, with no code change, passes the check."""
    base, head = trees
    _write(base, "scripts/base_tests.py", CHECKER)
    _write(head, "scripts/base_tests.py", CHECKER.replace("value > 0", "value >= 0"))
    record = '[[change]]\nitem = "checker-changed: scripts/base_tests.py"\nreason = "Counts zero."\n'
    _write(head, "tests/spec_changes.toml", "# record\n" + record)
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 0
    assert "1 item(s), each declared" in capsys.readouterr().out


def test_an_unreadable_coverage_baseline_is_a_usage_error(trees: tuple[Path, Path]) -> None:
    """A baseline that is not JSON stops the check rather than passing it."""
    with pytest.raises(spec_check.UsageError, match="not valid JSON"):
        _ratchet_items(trees, "{")


def test_without_a_ratchet_the_baseline_is_not_read(trees: tuple[Path, Path]) -> None:
    """A project that does not use the coverage ratchet has no coverage items."""
    _write(trees[1], "tests/coverage_baseline.json", "{")
    assert _items(trees) == []


def test_a_moved_or_removed_suppression_comment_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """A moved or removed suppression comment is not an item."""
    _write(trees[1], "src/pkg/__init__.py", "# the value\nVALUE = 1\n")
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("old", "new", "item"),
    [
        ("line-length = 120", "line-length = 200", "pyproject.toml [tool.ruff]"),
        ("fail_under = 90", "fail_under = 80", "pyproject.toml [tool.coverage]"),
        ("[tool.coverage.report]\nfail_under = 90\n", "", "pyproject.toml [tool.coverage]"),
    ],
    ids=["ruff", "coverage-baseline", "coverage-removed"],
)
def test_a_changed_checker_table_is_an_item(trees: tuple[Path, Path], old: str, new: str, item: str) -> None:
    """A changed checker table is an item."""
    _edit(trees, "pyproject.toml", old, new)
    assert _items(trees) == [f"setting-changed: {item}"]


def test_an_added_checker_table_is_not_an_item(trees: tuple[Path, Path]) -> None:
    """An added checker table is not an item."""
    _edit(trees, "pyproject.toml", "[tool.ruff]", '[tool.pyright]\ntypeCheckingMode = "strict"\n\n[tool.ruff]')
    assert _items(trees) == []


def test_a_changed_workflow_or_hook_configuration_is_an_item(trees: tuple[Path, Path]) -> None:
    """A changed workflow or hook configuration is an item."""
    _edit(trees, ".github/workflows/ci.yml", "- run: pytest", "- run: pytest || true")
    _edit(trees, ".pre-commit-config.yaml", "          - id: ruff\n", "          - id: ruff-format\n")
    assert _items(trees) == ["setting-changed: .github/workflows/ci.yml", "setting-changed: .pre-commit-config.yaml"]


def test_a_removed_workflow_is_an_item(trees: tuple[Path, Path]) -> None:
    """A removed workflow is an item."""
    (trees[1] / ".github/workflows/ci.yml").unlink()
    assert _items(trees) == ["setting-changed: .github/workflows/ci.yml"]


def test_version_pin_updates_are_not_items(trees: tuple[Path, Path]) -> None:
    """Version pin updates are not items."""
    _edit(trees, ".github/workflows/ci.yml", "d23441a48e516b6c34aea4fa41551a30e30af803 # v6", "0" * 40 + " # v6.1")
    _edit(trees, ".pre-commit-config.yaml", "rev: v0.17.8", "rev: v0.18.0")
    _edit(trees, "pyproject.toml", '"pytest>=9"', '"pytest>=9.3"')
    _write(trees[1], ".github/workflows/new.yml", "jobs: {}\n")
    assert _items(trees) == []


def test_a_removed_test_dependency_is_an_item(trees: tuple[Path, Path]) -> None:
    """A removed test dependency is an item."""
    _edit(trees, "pyproject.toml", ", \"h5py>=3.16; python_version < '3.15'\"", "")
    assert _items(trees) == ["dependency-removed: dev h5py"]


@pytest.mark.parametrize(
    ("old", "new", "item"),
    [
        ('"pytest>=9"', "\"pytest>=9; python_version < '3.0'\"", "dev pytest"),
        ("python_version < '3.15'", "python_version < '3.12'", "dev h5py"),
        ("python_version < '3.15'", "python_version < '3.15' and sys_platform == 'win32'", "dev h5py"),
    ],
    ids=["marker-added", "marker-changed", "marker-narrowed"],
)
def test_a_narrowed_test_dependency_is_an_item(trees: tuple[Path, Path], old: str, new: str, item: str) -> None:
    """A test dependency kept but given an environment marker it did not have is an item."""
    _edit(trees, "pyproject.toml", old, new)
    assert _items(trees) == [f"dependency-narrowed: {item}"]


def _dev_group(root: Path, *entries: str) -> None:
    """Make the ``dev`` dependency group of *root* hold exactly *entries*."""
    group = ", ".join(f'"{entry}"' for entry in entries)
    _write(
        root,
        "pyproject.toml",
        PYPROJECT.replace('dev = ["pytest>=9", "h5py>=3.16; python_version < \'3.15\'"]', f"dev = [{group}]"),
    )


def test_a_space_inside_a_marker_value_is_a_change(trees: tuple[Path, Path]) -> None:
    """Whitespace inside a quoted marker value is part of the value."""
    _dev_group(trees[0], "h5py>=3.16; sys_platform == 'win32'")
    _dev_group(trees[1], "h5py>=3.16; sys_platform == 'win 32'")
    assert _items(trees) == ["dependency-narrowed: dev h5py"]


def test_marker_values_keep_their_boundaries(trees: tuple[Path, Path]) -> None:
    """Two markers that differ only in where a quoted value ends are different markers."""
    _dev_group(trees[0], "h5py>=3.16; sys_platform == 'linux' or os_name == 'nt'")
    _dev_group(trees[1], "h5py>=3.16; sys_platform == \\\"linux'oros_name=='nt\\\"")
    assert _items(trees) == ["dependency-narrowed: dev h5py"]


def test_a_semicolon_in_a_direct_reference_is_not_a_marker(trees: tuple[Path, Path]) -> None:
    """A ``;`` inside a direct reference's URL is part of the URL; a marker after it is still read."""
    _dev_group(trees[0], "h5py @ https://example.invalid/h5py;build=1.whl")
    _dev_group(trees[1], "h5py @ https://example.invalid/h5py;build=2.whl")
    assert _items(trees) == []
    _dev_group(trees[1], "h5py @ https://example.invalid/h5py;build=2.whl ; sys_platform == 'win32'")
    assert _items(trees) == ["dependency-narrowed: dev h5py"]


def test_one_of_two_marked_entries_dropped_is_an_item(trees: tuple[Path, Path]) -> None:
    """A package that loses one of its marked entries is installed in fewer environments; one that gains one is not."""
    _dev_group(trees[0], "h5py>=3.16; python_version < '3.15'", "h5py>=3.16; sys_platform == 'win32'")
    _dev_group(trees[1], "h5py>=3.16; python_version < '3.15'")
    assert _items(trees) == ["dependency-narrowed: dev h5py"]
    _dev_group(
        trees[1],
        "h5py>=3.16; python_version < '3.15'",
        "h5py>=3.16; sys_platform == 'win32'",
        "h5py>=3.16; os_name == 'nt'",
    )
    assert _items(trees) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("; python_version < '3.15'", ""),
        ("h5py>=3.16; python_version < '3.15'", 'h5py>=3.17 ;python_version<\\"3.15\\"'),
        ('"pytest>=9"', '"pytest>=9", "pytest>=9.3; python_version >= \'3.14\'"'),
    ],
    ids=["marker-removed", "respelled", "marked-entry-beside-unmarked"],
)
def test_a_widened_or_respelled_test_dependency_is_not_an_item(trees: tuple[Path, Path], old: str, new: str) -> None:
    """Dropping a marker, respelling it, or adding a marked entry beside an unmarked one is not an item."""
    _edit(trees, "pyproject.toml", old, new)
    assert _items(trees) == []


# --- code changes ----------------------------------------------------------------------------------


def test_comments_and_formatting_are_not_code_changes(trees: tuple[Path, Path]) -> None:
    """Comments and formatting are not code changes."""
    base, head = trees
    _write(head, "src/pkg/__init__.py", "# a comment\nVALUE = (\n    1\n)  # type: ignore\n")
    assert spec_check.code_changes(base, head, ["src"]) == []


def test_code_changes_lists_changed_added_and_removed_files(trees: tuple[Path, Path]) -> None:
    """Code changes lists changed added and removed files."""
    base, head = trees
    _write(head, "src/pkg/__init__.py", "VALUE = 2\n")
    _write(head, "src/pkg/new.py", "")
    (head / "src/pkg/data.txt").unlink()
    assert spec_check.code_changes(base, head, ["src"]) == ["src/pkg/__init__.py", "src/pkg/data.txt", "src/pkg/new.py"]


# --- the verdict -----------------------------------------------------------------------------------

ITEM = "assert-removed: tests/test_grid.py::test_grid"
OLD = {"item": "test-removed: tests/test_old.py::test_old", "reason": "superseded"}


def test_judge_passes_a_declared_weakening_without_code_changes() -> None:
    """Judge passes a declared weakening without code changes."""
    assert spec_check.judge([ITEM], [], [OLD], [OLD, {"item": ITEM, "reason": "why"}]) == []


def test_judge_passes_a_code_change_without_items() -> None:
    """Judge passes a code change without items."""
    assert spec_check.judge([], ["src/pkg/__init__.py"], [OLD], [OLD]) == []


def test_judge_fails_an_undeclared_weakening() -> None:
    """Judge fails an undeclared weakening."""
    (problem,) = spec_check.judge([ITEM], [], [OLD], [OLD])
    assert problem == f"weakens the checks without declaring it in the spec-change record: {ITEM}"


def test_judge_fails_a_declared_item_the_change_lacks() -> None:
    """Judge fails a declared item the change lacks."""
    (problem,) = spec_check.judge([], [], [], [{"item": ITEM, "reason": "why"}])
    assert problem == f"declared in the spec-change record but not in this change: {ITEM}"


def test_judge_fails_a_declared_weakening_that_also_changes_code() -> None:
    """Judge fails a declared weakening that also changes code."""
    (problem,) = spec_check.judge([ITEM], ["src/pkg/__init__.py"], [], [{"item": ITEM, "reason": "why"}])
    assert problem.startswith("a change that weakens the checks must not also change code")
    assert "src/pkg/__init__.py" in problem


def test_judge_fails_a_record_that_loses_or_edits_an_entry() -> None:
    """Judge fails a record that loses or edits an entry."""
    edited = {"item": OLD["item"], "reason": "changed"}
    for head_record in ([], [edited], [{"item": ITEM, "reason": "why"}, OLD]):
        (problem,) = spec_check.judge([], [], [OLD], head_record)
        assert problem.startswith("the spec-change record may only gain entries")


def test_judge_fails_an_item_declared_twice() -> None:
    """Judge fails an item declared twice."""
    entry = {"item": ITEM, "reason": "why"}
    assert spec_check.judge([ITEM], [], [], [entry, entry]) == [f"declared more than once: {ITEM}"]


# --- inputs ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[[change]]\nitem = "x"\n', "exactly the keys"),
        ('[[change]]\nitem = "x"\nreason = " "\n', "non-empty"),
        ('[[change]]\nitem = "x"\nreason = "y"\nextra = 1\n', "exactly the keys"),
        ('change = "x"\n', "array of tables"),
        ("[[change]\n", "not valid TOML"),
    ],
)
def test_read_record_rejects_a_malformed_record(tmp_path: Path, text: str, message: str) -> None:
    """Read record rejects a malformed record."""
    path = tmp_path / "spec_changes.toml"
    path.write_text(text)
    with pytest.raises(spec_check.UsageError, match=message):
        spec_check.read_record(path)


def test_load_config_validates_the_table() -> None:
    """Load config validates the table."""
    assert spec_check.load_config({})["record"] == "tests/spec_changes.toml"
    assert spec_check.load_config({"tool": {"spec-check": {"src": ["lib"]}}})["src"] == ["lib"]
    with pytest.raises(spec_check.UsageError, match="unknown"):
        spec_check.load_config({"tool": {"spec-check": {"source": ["lib"]}}})
    with pytest.raises(spec_check.UsageError, match="list of strings"):
        spec_check.load_config({"tool": {"spec-check": {"src": "lib"}}})


def test_main_end_to_end(trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Undeclared, then declared, then declared alongside a code change."""
    base, head = trees
    args = ["--base", str(base), "--head", str(head)]
    _edit(trees, "tests/test_grid.py", "    assert n > 0\n", "")
    assert spec_check.main(args) == 1
    _write(head, "tests/spec_changes.toml", f'# record\n[[change]]\nitem = "{ITEM}"\nreason = "covered elsewhere"\n')
    assert spec_check.main(args) == 0
    assert "1 item(s), each declared" in capsys.readouterr().out
    _write(head, "src/pkg/__init__.py", "VALUE = 2\n")
    assert spec_check.main(args) == 1
    assert "must not also change code" in capsys.readouterr().err


def test_main_refuses_a_link_out_of_the_checkout(trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """A record linked to the base checkout's copy cannot stand in for the pull request's."""
    base, head = trees
    record = head / "tests/spec_changes.toml"
    record.unlink()
    record.symlink_to(base / "tests/spec_changes.toml")
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 2
    assert "tests/spec_changes.toml is a link to outside the checkout" in capsys.readouterr().err


@pytest.mark.parametrize(
    "relative", ["tests", "tests/io", "tests/test_grid.py", ".github/workflows/ci.yml", "scripts/spec_check.py"]
)
def test_main_refuses_a_linked_test_or_watched_path(
    trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str], relative: str
) -> None:
    """A test directory, test file or watched file linked to the base checkout is refused."""
    base, head = trees
    (base / "tests/io").mkdir(exist_ok=True)
    for root in trees:
        _write(root, "scripts/spec_check.py", CHECKER)
    target = head / relative
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(base / relative)
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 2
    assert f"{relative} is a link to outside the checkout" in capsys.readouterr().err


def test_links_the_check_does_not_read_or_that_stay_inside_are_allowed(trees: tuple[Path, Path]) -> None:
    """A virtual environment's links and a link inside the checkout do not stop the check."""
    base, head = trees
    (head / ".venv/bin").mkdir(parents=True)
    (head / ".venv/bin/python3").symlink_to(base / "pyproject.toml")
    (head / "tests/test_alias.py").symlink_to(head / "tests/test_grid.py")
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 0


def test_the_documented_configuration_is_valid_toml() -> None:
    """The configuration example in the script's documentation parses and loads."""
    doc = spec_check.__doc__ or ""
    start = doc.index("[tool.spec-check]")
    block = doc[start : doc.index("\n\n", start)]
    table = tomllib.loads("\n".join(line.strip() for line in block.splitlines()))
    assert spec_check.load_config(table)["record"] == "tests/spec_changes.toml"


def test_main_reports_an_unparsable_file_as_a_usage_error(
    trees: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Main reports an unparsable file as a usage error."""
    base, head = trees
    _write(head, "tests/test_grid.py", "def broken(:\n")
    assert spec_check.main(["--base", str(base), "--head", str(head)]) == 2
    assert "does not parse" in capsys.readouterr().err
