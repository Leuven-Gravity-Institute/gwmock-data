"""Check that a pull request declares every way it weakens the checks, and changes no code with them.

Tests and check settings pin down behaviour. A pull request can loosen that pin: delete a test or an
assertion, skip a test, widen a tolerance, add a suppression comment, relax a checker setting or drop
a test dependency. This script compares the base branch with the code under test and lists each such
change as an item, for example ``assert-removed: tests/test_grid.py::test_split``. The check passes
only if

* every item is declared in the spec-change record (``tests/spec_changes.toml``) by an entry the pull
  request adds, with the reason for it;
* every entry the pull request adds names an item the pull request contains;
* a pull request with any item changes no code: the Python files under the source directories parse
  to the same syntax tree on both sides (comments and formatting may differ), and no other file there
  changes;
* the record only gains entries: those already on the base branch stay as they are.

Items, by kind:

``test-removed: <file>::<test>``
    A test function present on the base branch is gone (deleted, renamed or moved).
``assert-removed: <file>::<function>``
    A function under the test directories has fewer assertions: ``assert`` statements, calls to
    functions whose name starts with ``assert``, and ``pytest.raises``/``pytest.warns``. Names are
    followed through the file's imports, so ``from pytest import raises`` counts too, and through
    aliases such as ``catch = pytest.raises``, by Python's scope rules. A ``raises`` that the scope
    the call reads it from also binds another way (``raises = contextlib.nullcontext``, ``def
    raises``, an argument, a relative import, ``globals()["raises"] = ...``) does not count, so
    rebinding it to something that asserts nothing is an item. Replacing ``pytest.raises`` itself at
    run time is raises-replaced, below, and does not change what is counted here. Not followed, so
    a ``raises`` rebound through them still counts: a star import from a module other than pytest
    or unittest, ``exec`` and ``builtins``. An assertion that holds whatever the code does is not
    counted, so replacing one with it is an item:
    ``assert True`` or another true constant, a tuple, list, set or dict display with an element
    that is not unpacked (``assert (x, "message")``; ``assert [*values]`` still counts),
    ``not`` of a false constant, ``or`` with such an operand, the same name or constant on both
    sides (``assert x is x``; ``x == x`` too, which a test of NaN would also be; an attribute or
    subscript read twice still counts), a truth helper given such a value (``assertTrue(True)``),
    and an equality helper (``assertEqual``, ``assert_allclose``, ``assert_frame_equal``, ...)
    given equal constants or the same name twice (``assert_allclose(a, a)``), positionally or by
    keyword, unless ``equal_nan`` is anything but ``True``. Helpers are judged only as unittest's
    (called on ``self``) or numpy's or pandas' (as imported, and not bound otherwise where the call
    reads the name, by Python's scopes; a comprehension's variable counts as its function's);
    ``assertIs`` only by identity. Other ``assert*`` calls, such as a mock's
    ``assert_called_with(1)``, always count.
``raises-replaced: <file>``
    A test file under the test directories has a place that may replace ``pytest.raises`` or
    ``pytest.warns`` at run time, which reaches every test that runs after it, and is new or has
    its code changed (not only its formatting or comments), or a module under the test directories
    that it imports (directly or through others, relative imports and their packages included), or
    a ``conftest.py`` pytest loads for it (in its directory or any above, up to the repository
    root), is new, changed or removed: what a replacement puts in place, and when it runs, may be
    set in any of them. A module is matched by its file name (a package by its directory), which
    can only report more. The places are found by their shape, whatever object they reach the
    helper through: an assignment to or ``del`` of any attribute named ``raises`` or ``warns``
    (``pytest.raises = ...``, ``pt.raises``, ``sys.modules["pytest"].raises``), and ``"pytest"``,
    ``"raises"``, ``"warns"``, ``"pytest.raises"`` or ``"pytest.warns"`` written as a call's
    argument, by keyword or not (``setattr``, ``monkeypatch.setattr``, ``mock.patch``,
    ``importlib.import_module``, ``getattr``, under any name; not as the ``match=`` of ``raises``
    or ``warns``) or as a keyword's name (``pytest.__dict__.update(raises=...)``), as a dict key
    (``patch.dict(sys.modules, {"pytest": ...})``) or as the key of an assigned or deleted
    subscript (``sys.modules["pytest"] = ...``). Being read by shape, it is also reported for code
    that replaces nothing, such as ``getattr(pytest, "raises")``, a keyword argument
    ``check(raises=True)`` or test data ``{"pytest": 1}``; declare it then. Not seen: a name built
    at run time (``"rai" + "ses"``), held in a variable (``setattr(pytest, name, ...)``) or passed
    by unpacking (``setattr(pytest, *spec)``), a module loaded other than by an import statement or
    as a ``conftest.py``, a value read from a file that is not Python, and a replacement made, or a
    value taken, outside the test directories: a module under the source directories is not
    followed, since an item must be declared in a pull request that changes no code.
``cases-removed: <file>::<test>``
    A ``pytest.mark.parametrize`` list of a test (positional or ``argvalues=``) has fewer cases.
``skip-added: <file>::<function>``
    A function under the test directories (or the module itself, ``<module>``) has more skips:
    ``skip``, ``skipif``, ``xfail`` or ``importorskip`` from pytest or unittest, as a marker or a
    call, under whatever name it was imported or assigned as (``from pytest import skip as off``,
    ``import pytest as pt``, ``from pytest import *``, ``off = pytest.skip``). Names are followed
    without regard to scope or order, so reusing such a name for something else can report a skip
    that is not one; it cannot hide one. A skip in a test or test class the pull request adds to a
    test module (one pytest collects tests from: ``test_*`` functions and ``Test*`` classes, by
    pytest's default names, in ``test_*.py`` or ``*_test.py``) is not an item, nor one at module
    level of a test module it adds. Anything else it adds can skip existing tests and is an item: a
    fixture, helper or hook, a function nested in another, a method added to an existing test
    class, and anything in a ``conftest.py`` or helper module it adds, module level included. A
    unittest ``TestCase`` with another name is therefore taken for a helper. So is anything pytest
    may not collect despite its name: a function or class with a decorator that is not certainly a
    ``pytest.mark`` one (a ``test_*`` fixture, even ``autouse``), one the module or the class
    around it binds again or changes after its definition (``test_x = pytest.fixture(test_x)``,
    ``TestA.__init__ = f``), and a class that binds ``__init__``, ``__new__`` or a ``__test__``
    other than ``True`` in its body (by ``def`` or by assignment), passes a metaclass, or has a
    base that may do any of these or binds ``__init_subclass__``. A new class inside a new test
    class is judged too. A name is judged by what the module binds it to at its top level: an
    import, an assignment such as ``needs = pytest.mark.skipif(...)``, or a class; a name bound
    more than once is judged by every binding, and so is one that code run on import declares
    ``global``. That code is the module's top level, class bodies,
    decorators, defaults and annotations, and every function or class of the module whose name it
    reads (``helper()``, ``Helper().go()``), and so on, but not the body of
    ``if __name__ == "__main__":``. Nothing is taken as collected in a module with a star import
    from anything but pytest or unittest, nor in one where that code does anything not known to be
    harmless, since other code can find pytest or the module by itself and change it, however it is
    called (``operator.methodcaller("__setat" + "tr__", name, f)(pkgutil.resolve_name(__name__))``).
    So it may call only functions of the module, its classes whose bases are harmless too, marks,
    exceptions and the functions and methods in _HARMLESS, _HARMLESS_MODULES and _HARMLESS_METHODS
    (most built-ins that change nothing, ``Path``, ``re.compile``, ``math``, NumPy's constructors),
    decorate only with marks, functions of the module and _HARMLESS_DECORATORS, and may not use
    ``with``, an augmented assignment, a class keyword other than a plain ``metaclass``, store or
    delete an attribute or an item, or bind a special method other than by ``def``. A mark given one
    argument alone that is not a written constant is not harmless: ``pytest.mark.slow(f)`` is ``f``.
    A base must be
    ``object``, a unittest ``TestCase`` or a class of the module that passes the same test. So a
    test on an imported mixin, with a non-mark decorator (``hypothesis.given``,
    ``unittest.mock.patch``) or a mark imported from another module, a test defined twice or bound
    again by a loop, or a unittest ``TestCase`` with its own ``__init__``, is taken for a helper,
    although pytest collects it, and so is every test of a module that builds an object of another
    package on import (``SERIES = TimeSeries(...)``): build it in a fixture or the test, or declare
    the item. Not seen: what other modules, plugins or ``conftest.py`` files do when they are only
    imported or used as a base, an attribute or an operand. An existing helper that gives the test
    module an autouse fixture when it is imported is one. A skip in a helper the pull request adds
    or changes is itself an item.
``hook-changed: <file>::<function>``
    A pytest hook under the test directories (a function or method named ``pytest_*``, or marked
    with ``hookimpl``) was added, removed or changed, compared by syntax tree: a hook can deselect,
    skip or mark existing tests, or rewrite their outcome, without calling a skip. One already
    reported as ``skip-added`` is not reported again. Hooks loaded from outside the test directories
    (a plugin named in ``pytest_plugins`` or by an installed package) are not seen.
``tolerance-loosened: <file>::<function> <name>``
    A tolerance in a test function was raised, removed (falling back to the default) or changed to
    something that is not a number: an ``atol``, ``rtol``, ``abs`` or ``rel`` argument, or a name
    such as ``ATOL`` or ``POSITION_TOLERANCE`` assigned a number. Each is compared with the value
    passed to the same call on the base branch. Changed calls are then paired across the two
    sides, most similar text first and each call at most once (a tie goes to the call that comes
    first), so an edited call is not always paired with its own former version. Lowering one is
    not an item, and one that disappears with a removed assertion is part of that
    ``assert-removed`` item. An edited call paired with a removed one is compared with the removed
    call's tolerance, so raising its own up to that value is covered by the ``assert-removed``
    item rather than reported separately (CONTRIBUTING.md has an example). A call that passed no
    such argument and gains one (kept, or edited and paired the same way with calls to the same
    function first, then with calls to any of the functions below) is compared with the default it
    fell back to: ``rtol`` and ``atol`` of numpy's ``allclose``, ``isclose`` and
    ``testing.assert_allclose``, ``rel`` and ``abs`` of ``pytest.approx``. For any other function
    the default is not known, so any value it gains is an item. ``**mapping`` arguments may pass
    any tolerance: adding, changing or replacing them is an item, and so is dropping them from one
    of the functions above. A mapping (``{...}``, a dict comprehension or ``dict(...)``) that may
    reach a call as ``**mapping`` is followed like a call to a function whose default is not known:
    a tolerance key it gains, raises or drops is an item, and so is a key it computes. It may reach
    one when written there, bound to a name the same function passes as ``**name`` (at module
    level, a name the module passes so, or a test file imports from it, by name or ``*``, and passes
    so), or returned by a function, lambda or fixture any test file passes as ``**name`` or
    ``**name()`` (or imports under another name and passes so). Mappings bound to different names
    are compared separately. The keys of other mappings are data and are not followed, though a
    tolerance keyword passed to ``dict(...)`` is compared like any call's. A tolerance passed by
    position, a mapping bound to an attribute or by unpacking, or one changed in place
    (``opts["rtol"] = ...``, ``opts.update(...)``), is not followed. An import is matched to a
    module by its file name, so two modules of the same name in different directories are not told
    apart: that can only report a mapping that is not passed, never hide one.
``suppression-added: <file>``
    A source file has more ``# type: ignore``, ``# pyright: ignore``, ``# noqa`` or
    ``# pragma: no cover`` / ``no branch`` suppressions of any one kind and rule code (one removed
    does not pay for another added). A code added to an existing comment (``# noqa: E501`` to
    ``# noqa: E501,F401``) is an item, and so is a comment that names no code, since it suppresses
    every rule; narrowing such a comment to named codes is therefore reported too.
``coverage-lowered: <file>``
    An entry of the coverage baseline named by ``[tool.coverage-ratchet]`` (see
    ``scripts/coverage_ratchet.py``) was lowered, or removed while its source file remains. A value
    that is not a finite number counts as lowered unless it is unchanged.
``coverage-lowered: <old file> -> <new file>``
    A source file was renamed or moved, and the new file's baseline entry is lower than the old
    file's. The ratchet holds a file the base branch's baseline does not have only to the floor, so
    a rename would otherwise lower it unnoticed. A removed file and an added one count as a rename
    when at least half the distinct non-blank lines of the one with more of them appear in the
    other, in any order (git's rename threshold), each paired at most once, most similar first. A
    line repeated in both, such as ``pass``, counts once. A file split into several, none of them
    half the old one, or merged into one more than twice its size, is not followed. Only files
    inside the checkouts are read.
``checker-changed: <file>``
    A check script named by ``checkers`` (this script, the coverage ratchet, ...), or a module
    beside it that it imports (followed in turn, with the packages it is in; a package shadows a
    module of the same name), changed or was removed. Only ``import`` statements are followed, not
    ``importlib`` or ``exec``. Python files are compared by syntax tree, so comments and formatting do not count; a
    script the base branch does not have yet can be added. A pull request is always judged by the
    base branch's copy of this script, so the item is what keeps a change to it from altering the
    checks of later pull requests unannounced.
``setting-changed: pyproject.toml [<table>]``
    A checker table present on the base branch (pytest, coverage, ruff, ...) changed or was removed.
``setting-changed: <file>``
    A watched configuration file, such as the pre-commit configuration or a workflow, changed or was
    removed. Version pins (``rev:`` lines, the commit an action is pinned to) are ignored.
``dependency-removed: <group> <package>``
    A dependency group or optional extra lost a package, which can make the tests that need it skip.
``dependency-narrowed: <group> <package>``
    A package of a dependency group or optional extra may be installed in fewer environments: none of
    its entries is unmarked, and the environment markers (``; python_version < '3.13'``) of its
    entries on the base branch are not all kept. Removing a marker, or adding an entry, is not an item.
    Markers are compared as written inside their quoted values, ignoring spacing and quotes outside them.

The script reads its settings from the base branch's ``pyproject.toml``, so a pull request cannot
change how it is judged:

.. code-block:: toml

    [tool.spec-check]
    src = ["src"]  # code: a pull request with items must not change it
    tests = ["tests"]  # tests scanned for removed tests, assertions, skips, tolerances
    record = "tests/spec_changes.toml"  # the spec-change record
    settings = ["tool.pytest", "tool.coverage", "tool.ruff"]  # checker tables in pyproject.toml
    files = [".pre-commit-config.yaml", ".github/workflows/*.yml"]  # watched configuration files
    checkers = ["scripts/spec_check.py"]  # check scripts, compared by syntax tree
    dependencies = ["dependency-groups", "project.optional-dependencies"]

The record is a TOML file with one ``[[change]]`` table per declared item:

.. code-block:: toml

    [[change]]
    item = "assert-removed: tests/test_grid.py::test_split"
    reason = "The split no longer rounds; the new behaviour is pinned by test_split_floor."

Usage::

    python scripts/spec_check.py --base <base checkout> --head <checkout under test>

It reads files only: nothing from either checkout is imported or run. A symbolic link in the
checkout under test that points outside it is refused, so a file there cannot stand in for the
base branch's copy.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import difflib
import io
import json
import math
import os
import re
import symtable
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

DEFAULT_CONFIG: dict[str, object] = {
    "src": ["src"],
    "tests": ["tests"],
    "record": "tests/spec_changes.toml",
    "settings": [
        "tool.pytest",
        "tool.coverage",
        "tool.coverage-ratchet",
        "tool.ruff",
        "tool.pyright",
        "tool.mypy",
        "tool.base-tests",
        "tool.spec-check",
    ],
    "files": [".pre-commit-config.yaml", ".github/workflows/*.yml", ".github/workflows/*.yaml"],
    "checkers": ["scripts/spec_check.py", "scripts/base_tests.py", "scripts/coverage_ratchet.py"],
    "dependencies": ["dependency-groups", "project.optional-dependencies"],
}

_LIST_KEYS = ("src", "tests", "settings", "files", "checkers", "dependencies")

#: Names of pytest/unittest attributes that skip or expect failure.
_SKIPS = frozenset({"skip", "skipif", "xfail", "importorskip", "skipIf", "skipUnless", "expectedFailure"})

#: Modules whose skips and assertion helpers are followed through imports.
_ROOTS = frozenset({"pytest", "unittest"})

#: The names a star import of one of those modules is taken to bind.
_STAR_NAMES = _SKIPS | {"raises", "warns", "mark"}

#: Keyword arguments that set a tolerance.
_TOLERANCE_KEYWORDS = frozenset({"atol", "rtol", "abs", "rel"})

#: The tolerance a call falls back to when it does not pass one, per function (as imported). A
#: tolerance passed to any other function, or one these do not take, is compared with no default,
#: so adding it counts as loosening.
_TOLERANCE_DEFAULTS: dict[tuple[str, ...], dict[str, float]] = {
    ("numpy", "allclose"): {"rtol": 1e-5, "atol": 1e-8},
    ("numpy", "isclose"): {"rtol": 1e-5, "atol": 1e-8},
    ("numpy", "testing", "assert_allclose"): {"rtol": 1e-7, "atol": 0.0},
    # approx(x, abs=a) drops the relative tolerance, so abs is compared with its own default only.
    ("pytest", "approx"): {"rel": 1e-6, "abs": 1e-12},
}

#: Assigned names that hold a tolerance.
_TOLERANCE_NAME = re.compile(r"(?i)^(a|r)?tol(erance)?$|_(a|r)?tol(erance)?$")

#: Suppression comments, with the rule codes they name, if any.
_SUPPRESSION = re.compile(
    r"(?P<kind>(?:type|pyright):\s*ignore)(?:\[(?P<rules>[^\]]*)\])?"
    r"|(?P<noqa>noqa)(?::\s*(?P<codes>[a-z]+[0-9]+(?:[\s,]+[a-z]+[0-9]+)*))?"
    r"|pragma:\s*no\s*(?:cover|branch)",
    re.IGNORECASE,
)

#: Version pins that tools update on their own; they do not change what a check does.
_PINS = (
    (re.compile(r"^(\s*-?\s*rev:\s*).*$", re.MULTILINE), r"\1<pin>"),
    (re.compile(r"(uses:\s*[^@\s]+@)[0-9a-f]{40}(\s*#.*)?$", re.MULTILINE), r"\1<pin>"),
)


class UsageError(Exception):
    """A problem with the inputs rather than with the change being judged."""


# --- configuration -------------------------------------------------------------------------------


def read_toml(path: Path) -> dict:
    """Return the parsed TOML file at *path* (empty if there is none)."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"{path.name} is not valid TOML: {exc}") from exc


def load_config(pyproject: dict) -> dict:
    """Merge the ``[tool.spec-check]`` table over the defaults, rejecting unknown keys."""
    table = pyproject.get("tool", {}).get("spec-check", {})
    unknown = set(table) - set(DEFAULT_CONFIG)
    if unknown:
        raise UsageError(f"unknown [tool.spec-check] keys: {sorted(unknown)}")
    config = dict(DEFAULT_CONFIG)
    for key, value in table.items():
        if key in _LIST_KEYS:
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise UsageError(f"[tool.spec-check] {key} must be a list of strings")
        elif not isinstance(value, str):
            raise UsageError(f"[tool.spec-check] {key} must be a string")
        config[key] = value
    config["coverage-baseline"] = coverage_baseline(pyproject)
    return config


def _lookup(document: dict, dotted: str) -> object:
    node: object = document
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


# --- reading the trees ---------------------------------------------------------------------------


def _python_files(root: Path, directories: list[str]) -> dict[str, Path]:
    files = {}
    for name in directories:
        for path in sorted((root / name).rglob("*.py")):
            if "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = path
    return files


def _parse(path: Path, label: str) -> ast.Module:
    try:
        return ast.parse(path.read_bytes(), filename=label)
    except SyntaxError as exc:
        raise UsageError(f"{label} does not parse: {exc.msg} (line {exc.lineno})") from exc


class _Function:
    """What a function under the test directories pins down."""

    def __init__(self) -> None:
        self.asserts = 0
        self.cases = 0
        self.skips = 0
        #: Per tolerance name, ``(where, value)`` in source order. ``where`` identifies the call the
        #: tolerance is passed to (the call without its tolerance arguments), so a tolerance is
        #: compared with its own earlier value rather than with another call's.
        self.tolerances: dict[str, list[tuple[str, object]]] = {}
        #: Every call, in the same form, so a call that keeps its place but drops a tolerance is
        #: told apart from one that was removed.
        self.calls: Counter[str] = Counter()
        #: Per tolerance keyword, the calls (in the same form) that do not name it, each with how it
        #: is set instead: ``""`` when it is not (the function's default applies), else the
        #: ``**mapping`` arguments that may pass it. A call that gains or changes one is compared
        #: with that.
        self.implicit: dict[str, Counter[tuple[str, str]]] = {}
        #: The default, per ``(call, keyword)``: None where the function's default is not known.
        self.defaults: dict[tuple[str, str], float | None] = {}
        #: Per call, what it may be paired with when edited: ``"tolerance"`` for a function with
        #: known defaults (so a renamed or aliased one still pairs), else the function as written.
        self.callees: dict[str, str] = {}
        #: Per call, the function as written, so an edited call pairs with its own function first.
        self.written: dict[str, str] = {}
        #: ``"class"`` or ``"function"`` (the module itself counts as a function).
        self.kind = "function"
        #: Whether it is a pytest hook: named ``pytest_*`` or marked with ``hookimpl``.
        self.hook = False
        #: Whether pytest still collects it by its name: every decorator is certainly a
        #: ``pytest.mark`` one, and a class passes no keyword (a metaclass) to its definition.
        #: See _collected.
        self.marked_only = True
        #: Whether nothing may change it after its definition: the module (at its top) or the class
        #: around it binds its name only by that definition, and code run on import changes
        #: nothing (see _top_level_names).
        self.settled = True
        #: For a class, each base as what it may stand for (see _top_level_meanings), and the names
        #: its body binds. See _plain_class.
        self.bases: list[list[list[str] | None]] = []
        self.binds: list[str] = []
        #: Its syntax tree, without positions, so a changed hook is told from an unchanged one.
        self.tree = ""

    def record(
        self,
        where: str,
        written: str,
        named: dict[str, ast.expr],
        spread: list[ast.expr],
        defaults: dict[str, float] | None,
    ) -> None:
        """Record the tolerances one call to *written*, in the form *where*, sets (or one mapping does).

        *named* are the ones it names; any other it may set through *spread* (``**mapping``
        arguments, which stand for the value as written) or leaves at the default. A known function
        (with *defaults*) is followed only for the tolerances it takes, since passing another fails.
        With *defaults* None (a ``dict(...)`` that never reaches a call), only what it names is.
        """
        self.calls[where] += 1
        for key, value in named.items():
            self.tolerances.setdefault(key, []).append((where, _number(value)))
        if defaults is None:
            return
        mappings = ", ".join("**" + ast.unparse(value) for value in spread)
        self.callees[where] = "tolerance" if defaults else written
        self.written[where] = written
        for key in (defaults.keys() or _TOLERANCE_KEYWORDS) - named.keys():
            self.implicit.setdefault(key, Counter())[where, mappings] += 1
            self.defaults[where, key] = defaults.get(key)


#: Positional index of the argument values in ``pytest.mark.parametrize(names, values)``.
_PARAMETRIZE_VALUES = 1


def _dotted(node: ast.AST) -> list[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def _number(node: ast.AST) -> object:
    """A literal number as a float, or the expression's source form when it is not one."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return ast.unparse(node)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return ast.unparse(node)
    return float(value)


def _import_bindings(node: ast.AST) -> list[tuple[str, list[str]]]:
    """The ``(name, dotted name)`` pairs an import statement binds (none for any other node)."""
    if isinstance(node, ast.Import):
        return [(alias.asname, alias.name.split(".")) for alias in node.names if alias.asname]
    if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
        return []
    pairs = []
    for alias in node.names:
        if alias.name != "*":
            pairs.append((alias.asname or alias.name, [*node.module.split("."), alias.name]))
        elif node.module in _ROOTS:
            pairs += [(name, [node.module, name]) for name in sorted(_STAR_NAMES)]
    return pairs


def _expanded(names: dict[str, list[list[str]]], parts: list[str]) -> list[list[str]]:
    """Every dotted name *parts* may stand for: as written, and with each bound prefix replaced.

    A prefix is bound when *names* has it, as a plain name (``pt``) or a dotted one (``holder.off``).
    """
    found = [parts]
    for end in range(len(parts), 0, -1):
        found += ([*bound, *parts[end:]] for bound in names.get(".".join(parts[:end]), []))
    return found


def _alias_pairs(target: ast.AST, value: ast.AST) -> list[tuple[str, ast.AST]]:
    """The names and attributes *target* binds, each with the expression it is bound to.

    Unpacking a tuple or list display pairs targets and values by position, nested displays and a
    starred target included (the starred target, a list, is bound to nothing). Unpacking anything
    else binds every target to the whole value, so a name unpacked from it is never missed.
    """
    if isinstance(target, ast.Name | ast.Attribute):
        parts = _dotted(target)
        return [(".".join(parts), value)] if parts else []
    if not isinstance(target, ast.Tuple | ast.List):
        return []
    elements = target.elts
    stars = [i for i, element in enumerate(elements) if isinstance(element, ast.Starred)]
    if isinstance(value, ast.Tuple | ast.List) and not any(isinstance(v, ast.Starred) for v in value.elts):
        values = value.elts
        if not stars and len(values) == len(elements):
            return [
                pair for element, item in zip(elements, values, strict=True) for pair in _alias_pairs(element, item)
            ]
        if len(stars) == 1 and len(values) >= len(elements) - 1:
            star, after = stars[0], len(elements) - stars[0] - 1
            pairs = [p for e, v in zip(elements[:star], values[:star], strict=True) for p in _alias_pairs(e, v)]
            if after:
                pairs += [
                    p for e, v in zip(elements[-after:], values[-after:], strict=True) for p in _alias_pairs(e, v)
                ]
            return pairs
    return [pair for element in elements for pair in _alias_pairs(element, value)]


def _iterated(node: ast.AST) -> list[ast.AST]:
    """What a ``for`` or comprehension target may be bound to by iterating over *node*.

    Each element of a tuple, list or set display, or *node* itself when it is not one.
    """
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return [element.value if isinstance(element, ast.Starred) else element for element in node.elts]
    return [node]


def _alias_bindings(tree: ast.Module) -> list[tuple[str, list[str]]]:
    """Every name or attribute the module binds to a dotted name, with that dotted name.

    The bindings are ``=`` (chained, annotated or unpacking), ``:=``, a ``for`` or comprehension
    target (to each element of a display it iterates over) and a ``with`` target. A ``with`` target
    is bound to the context expression and, as that may hand back what it was given
    (``contextlib.nullcontext(pytest.skip)``), to each argument of a call there.
    """
    pairs: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            pairs += (pair for target in node.targets for pair in _alias_pairs(target, node.value))
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
            pairs += _alias_pairs(node.target, node.value)
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            pairs += (pair for item in _iterated(node.iter) for pair in _alias_pairs(node.target, item))
        elif isinstance(node, ast.With | ast.AsyncWith):
            for item in node.items:
                if item.optional_vars is None:
                    continue
                context = item.context_expr
                values = [context, *(context.args if isinstance(context, ast.Call) else [])]
                values += (k.value for k in (context.keywords if isinstance(context, ast.Call) else []))
                pairs += (pair for value in values for pair in _alias_pairs(item.optional_vars, value))
    return [(name, parts) for name, value in pairs if (parts := _dotted(value))]


def _imported_names(tree: ast.Module) -> dict[str, list[list[str]]]:
    """The names a module's imports bind, each with every dotted name it is bound to.

    ``from pytest import skip as off`` binds ``off`` to ``pytest.skip``; ``import pytest as pt`` binds
    ``pt`` to ``pytest``; ``from pytest import *`` binds each of pytest's skip, ``raises``, ``warns``
    and ``mark`` names to itself. Every other binding of a name or attribute to a dotted name (see
    _alias_bindings), such as ``off = pytest.skip``, ``s: Any = off``, ``a = b = off``,
    ``keep, off = print, pytest.skip``, ``holder.off = pytest.skip`` or ``pt = pytest``, binds it
    like an import, followed through any chain of such aliases. A name keeps every meaning any of
    these gives it, in any order and anywhere in the module, so a later binding of the same name
    cannot hide an earlier one.
    """
    names: dict[str, list[list[str]]] = {}

    def bind(name: str, value: list[str]) -> None:
        if value not in names.setdefault(name, []):
            names[name].append(value)

    for node in ast.walk(tree):
        for name, value in _import_bindings(node):
            bind(name, value)
    aliases = _alias_bindings(tree)
    # Repeat until nothing new is bound, so an alias of an alias is found whatever the order. A
    # meaning is kept as its root and last name only (or the root alone, for the module itself),
    # so the passes end: there are finitely many.
    changed = True
    while changed:
        changed = False
        for name, parts in aliases:
            for value in _expanded(names, parts):
                meaning = [value[0], value[-1]] if len(value) > 1 else value[:1]
                wanted = len(value) == 1 or value[-1] in _STAR_NAMES
                if value[0] in _ROOTS and wanted and meaning not in names.get(name, []):
                    bind(name, meaning)
                    changed = True
    return names


#: What a name is bound to at the top of a module: see _top_level_names.
_TopBinding = tuple[str, list[str]] | None

#: Per name the module binds at its top level, each thing it is bound to (see _top_level_names),
#: and whether any name may be bound otherwise (see _top_level_names).
_TopNames = tuple[dict[str, list[_TopBinding]], bool]


def _top_import(node: ast.Import | ast.ImportFrom) -> list[tuple[str, _TopBinding]]:
    """The names an import binds, each with what (see _top_level_names).

    ``*`` stands for any name, bound by a star import of another module than pytest or unittest.
    """
    if isinstance(node, ast.Import):
        pairs: list[tuple[str, _TopBinding]] = []
        for alias in node.names:
            first = alias.name.split(".")[0]
            pairs.append(
                (alias.asname, ("import", alias.name.split("."))) if alias.asname else (first, ("import", [first]))
            )
        return pairs
    absolute = node.module is not None and not node.level
    pairs = []
    for alias in node.names:
        if alias.name != "*":
            pairs.append(
                (
                    alias.asname or alias.name,
                    ("import", [*str(node.module).split("."), alias.name]) if absolute else None,
                )
            )
        elif absolute and node.module in _ROOTS:
            pairs += [(name, ("import", [str(node.module), name])) for name in sorted(_STAR_NAMES)]
        else:
            pairs.append(("*", None))
    return pairs


#: What defines a function or class.
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _top_level_names(tree: ast.Module) -> _TopNames:
    """Every way the module binds each name at its top level, for judging decorators and bases.

    Each binding is ``("import", dotted name)`` for an import, ``("alias", dotted name)`` for an
    assignment of a dotted name, ``("result", dotted name)`` for one of a call to it
    (``needs = pytest.mark.skipif(...)``), ``("class", [name])`` for a class definition, and None
    for anything else: a ``def``, another value, a target bound by a loop, ``with``, ``except`` or
    ``match``, a relative import, and a name code run on import (see _run_on_import) declares
    ``global``. Function and class bodies bind nothing else here. A star import of pytest or
    unittest binds their skip, ``raises``, ``warns`` and ``mark`` names. The second value says any
    name may be bound otherwise: by a star import of another module, or by code run on import that
    may change something (see _harmless).
    """
    names: dict[str, list[_TopBinding]] = {}
    top: set[int] = set()  # the nodes whose names are bound here
    values: dict[str, ast.expr] = {}

    def bind(name: str, value: _TopBinding) -> None:
        names.setdefault(name, []).append(value)  # each binding, so a name bound twice the same way shows

    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        top.add(id(node))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bind(node.name, ("class", [node.name]) if isinstance(node, ast.ClassDef) else None)
            pending += node.decorator_list  # a ``:=`` there binds at the top level
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for name, binding in _top_import(node):
                bind(name, binding)
        elif isinstance(node, ast.AnnAssign) and node.value is None:
            top.add(id(node.target))
            pending.append(node.annotation)  # binds nothing
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            called = isinstance(node.value, ast.Call)
            dotted = _plain_dotted(node.value.func if called else node.value)
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    top.add(id(target))
                    values[target.id] = node.value
                    bind(target.id, ("result" if called else "alias", dotted) if dotted else None)
                else:
                    pending.append(target)
            pending.append(node.value)
        elif not isinstance(node, ast.Lambda):
            name, _ = _plain_binding(node)
            if name:
                bind(name, None)
            pending += ast.iter_child_nodes(node)
    run = _run_on_import(tree)
    for declared in _declared_global(run):
        bind(declared, None)
    unknown_star = bool(names.pop("*", None))
    decorators = {id(decorator) for node in run for decorator in getattr(node, "decorator_list", [])}
    scope = _ImportScope(tree, names, _inner_names(run, top, names), decorators, values, {})
    unknown = unknown_star or not all(_harmless(node, scope) for node in run)
    return names, unknown


def _run_on_import(tree: ast.Module) -> list[ast.AST]:
    """The nodes of code that may run when the module is imported, and so before pytest collects it.

    That is the module's own code and its classes' bodies (lambdas included), each function's
    decorators, defaults and annotations, and the whole of every function or class of the module
    (at any depth, matched by name) whose name that code reads as a name or an attribute
    (``helper()``, ``H().go()``, ``obj.go()``), and so on. A function body run only later, by a
    test, cannot change what pytest collects, and the body of ``if __name__ == "__main__":`` runs
    only as a script, unless the module binds ``__name__`` (which _harmless_binding doubts).
    """
    defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            defs.setdefault(node.name, []).append(node)
    pending: list[ast.AST] = list(tree.body)
    # The functions whose bodies run: a special one (``__getattr__``) without being named.
    special = [node for node in tree.body if re.fullmatch("__.*__", getattr(node, "name", None) or "")]
    whole: set[int] = {id(inner) for node in special for inner in ast.walk(node)}
    found: list[ast.AST] = []
    while pending:
        node = pending.pop()
        found.append(node)
        read = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        for entered in defs.pop(read, []):  # each once, so the walk ends however they name each other
            whole |= {id(inner) for inner in ast.walk(entered)}
            pending += entered.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and id(node) not in whole:
            pending += _children_except(node, list(node.body))
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            pending += node.orelse  # the body runs only as a script
        else:
            pending += ast.iter_child_nodes(node)
    return found


def _declared_global(run: list[ast.AST]) -> list[str]:
    """The names code run on import (*run*) declares ``global``."""
    return [name for node in run if isinstance(node, ast.Global) for name in node.names]


#: What code run on import may call: it changes nothing the module can reach, and calls nothing it is
#: given but a ``key`` (see _harmless_call). Anything else may, however it is told what to change.
_HARMLESS = frozenset(
    [
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "chr",
        "complex",
        "dict",
        "dict.fromkeys",
        "divmod",
        "enumerate",
        "float",
        "frozenset",
        "getattr",
        "hasattr",
        "int",
        "isinstance",
        "issubclass",
        "len",
        "list",
        "max",
        "min",
        "object",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "pytest.approx",
        "pytest.importorskip",
        "pytest.param",
        "pytest.skip",
        "numpy.arange",
        "numpy.array",
        "numpy.asarray",
        "numpy.cos",
        "numpy.dtype",
        "numpy.empty",
        "numpy.exp",
        "numpy.eye",
        "numpy.finfo",
        "numpy.float32",
        "numpy.float64",
        "numpy.full",
        "numpy.geomspace",
        "numpy.int32",
        "numpy.int64",
        "numpy.linspace",
        "numpy.log",
        "numpy.log10",
        "numpy.logspace",
        "numpy.ones",
        "numpy.random.default_rng",
        "numpy.sin",
        "numpy.sqrt",
        "numpy.zeros",
        "datetime.date",
        "datetime.datetime",
        "datetime.timedelta",
        "decimal.Decimal",
        "fractions.Fraction",
        "importlib.util.find_spec",
        "itertools.product",
        "os.environ.get",
        "os.getenv",
        "pathlib.Path",
        "re.compile",
        "shutil.which",
    ]
)

#: Modules of which every function is harmless in the same way.
_HARMLESS_MODULES = frozenset({"math"})

#: Methods that are harmless in the same way, on a value built here: see _plain_value.
_HARMLESS_METHODS = frozenset(
    [
        "as_posix",
        "astype",
        "encode",
        "endswith",
        "exists",
        "format",
        "get",
        "is_dir",
        "is_file",
        "items",
        "join",
        "joinpath",
        "keys",
        "lower",
        "normal",
        "read_text",
        "replace",
        "reshape",
        "resolve",
        "split",
        "startswith",
        "strip",
        "tolist",
        "uniform",
        "upper",
        "values",
        "with_suffix",
    ]
)

#: Those of _HARMLESS that may return what they are given, or a module.
_HANDING_BACK = frozenset({"getattr", "max", "min", "sum", "pytest.importorskip", "pytest.param"})

#: Decorators that, on a function or class of the module, change nothing else.
_HARMLESS_DECORATORS = frozenset(
    [
        "classmethod",
        "property",
        "staticmethod",
        "abc.abstractmethod",
        "contextlib.contextmanager",
        "dataclasses.dataclass",
        "functools.cache",
        "functools.lru_cache",
        "pytest.fixture",
        "pytest.hookimpl",
        "typing.overload",
        "unittest.expectedFailure",
        "unittest.skip",
        "unittest.skipIf",
        "unittest.skipUnless",
        "unittest.mock.patch",
        "unittest.mock.patch.dict",
        "unittest.mock.patch.object",
    ]
)

#: Special names that no operator calls.
_HARMLESS_SPECIAL = frozenset({"__all__", "__doc__", "__hash__", "__slots__", "__test__", "__version__"})

#: Bases outside the module whose constructor is harmless.
_HARMLESS_BASES = frozenset({"abc.ABC", "typing.NamedTuple", "unittest.TestCase"})


class _ImportScope(NamedTuple):
    """What judging the names in code run on import takes."""

    module: ast.Module
    #: What the module binds at its top level: see _top_level_names.
    names: dict[str, list[_TopBinding]]
    #: The names that code may bind to something else below the top level: see _inner_names.
    inner: set[str]
    #: The ids of the calls that are decorators.
    decorators: set[int]
    #: Per name the top level assigns, a value it assigns to it.
    values: dict[str, ast.expr]
    #: Per class used as a base and per assigned name, whether it was found harmless or a plain value.
    #: Each is judged once: names can lead to one another along exponentially many paths.
    judged: dict[str, bool]

    def called(self, node: ast.AST) -> list[str] | None:
        """The one thing a dotted *node* certainly stands for where it is called or decorates, or None."""
        parts = _plain_dotted(node)
        if not parts or parts[0] in self.inner:
            return None
        meanings = _top_level_meanings(parts, self.names, results=False)
        return meanings[0] if len(meanings) == 1 else None

    def definition(self, name: str) -> ast.AST | None:
        """The function or class *name* that the top level of the module binds once, or None.

        One that a decorator may replace is None too: see replaced.
        """
        if name in self.inner or len(self.names.get(name, [])) != 1:
            return None
        node = next((node for node in self.module.body if isinstance(node, _DEFINITIONS) and node.name == name), None)
        return None if node is None or self.replaced(node) else node

    def replaced(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
        """Whether a decorator of the definition *node* may put something in its place, or run more when it is called.

        One of the module may do the first, and ``unittest.mock.patch(..., new_callable=f)`` the second.
        """
        parts = [_dotted(part.func if isinstance(part, ast.Call) else part) for part in node.decorator_list]
        meanings = [meaning for dotted in parts for meaning in _top_level_meanings(dotted, self.names)]
        return any(meaning is None or meaning[0] in ("<class>", "unittest") for meaning in meanings)


def _inner_names(run: list[ast.AST], top: set[int], names: dict[str, list[_TopBinding]]) -> set[str]:
    """The names code run on import (*run*) binds below the top level (*top*): arguments and local names.

    An import that binds a name as the top level does (*names*) leaves its meaning, and is left out.
    """
    inner: set[str] = set()
    for node in run:
        if isinstance(node, ast.arg):
            inner.add(node.arg)
        elif id(node) in top:
            continue
        elif isinstance(node, ast.Import | ast.ImportFrom):
            inner |= {name for name, binding in _top_import(node) if names.get(name) != [binding]}
        else:
            name, _ = _plain_binding(node)
            inner |= {name} if name else set()
            inner |= {node.name} if isinstance(node, _DEFINITIONS) else set()
    return inner


def _harmless(node: ast.AST, scope: _ImportScope) -> bool:
    """Whether *node*, in code run on import, certainly changes no name or object of the module or of pytest.

    Such a change takes a call, a decorator, a ``with``, an augmented assignment, a class keyword, a
    store or ``del`` of an attribute or an item, or a special method an operator calls. So all of
    these are in doubt but the calls, decorators and metaclasses known to be harmless and special
    methods written by ``def``, whatever they are given: what other code can find and change does
    not show in how it is called.
    """
    if isinstance(node, ast.With | ast.AsyncWith | ast.AugAssign):
        return False
    if isinstance(node, ast.Attribute | ast.Subscript):
        return isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Call):
        return id(node) in scope.decorators or _harmless_call(node, scope)  # a decorator is judged below
    if not _harmless_binding(node, scope):
        return False
    if isinstance(node, ast.ClassDef) and not all(_harmless_metaclass(keyword, scope) for keyword in node.keywords):
        return False
    return all(_harmless_decorator(decorator, scope) for decorator in getattr(node, "decorator_list", []))


def _harmless_binding(node: ast.AST, scope: _ImportScope) -> bool:
    """Whether *node* binds no special name (``__pos__``), or does by a ``def`` that nothing may replace.

    Python calls what such a name is bound to without a call being written.
    """
    if isinstance(node, ast.Import | ast.ImportFrom):
        bound = [name for name, _ in _top_import(node)]
    elif isinstance(node, _DEFINITIONS):
        kept = not isinstance(node, ast.ClassDef) and not scope.replaced(node)
        bound = [] if kept else [node.name]
    else:
        bound = [_plain_binding(node)[0] or ""]
    return all(name in _HARMLESS_SPECIAL or not re.fullmatch("__.*__", name) for name in bound)


def _harmless_metaclass(keyword: ast.keyword, scope: _ImportScope) -> bool:
    """Whether a class *keyword* only names ``type``, ``abc.ABCMeta`` or a class built on these as metaclass."""
    plain = (["type"], ["abc", "ABCMeta"])
    meaning = scope.called(keyword.value) or []
    own = scope.definition(".".join(meaning[1:])) if meaning[:1] == ["<class>"] else None
    built = isinstance(own, ast.ClassDef) and all(scope.called(base) in plain for base in own.bases)
    return keyword.arg == "metaclass" and (meaning in plain or built)


def _harmless_decorator(decorator: ast.expr, scope: _ImportScope) -> bool:
    """Whether *decorator* is one of _HARMLESS_DECORATORS, a mark, or a function or class of the module."""
    if isinstance(decorator, ast.Call):
        meaning = scope.called(decorator.func)
        return _is_marking(decorator, meaning) or ".".join(meaning or []) in _HARMLESS_DECORATORS
    if isinstance(decorator, ast.Name) and _harmless_definition(scope.definition(decorator.id), scope):
        return True
    parts = _plain_dotted(decorator)
    if parts and parts[0] in scope.inner:
        return parts[1:] in (["setter"], ["getter"], ["deleter"])  # of a property in the class around it
    meanings = _top_level_meanings(parts, scope.names)  # ``needs = pytest.mark.skipif(...)`` too
    return all(
        meaning is not None and (meaning[:2] == ["pytest", "mark"] or ".".join(meaning) in _HARMLESS_DECORATORS)
        for meaning in meanings
    )


def _is_marking(node: ast.Call, meaning: list[str] | None) -> bool:
    """Whether the call *node* to *meaning* makes a mark, and does not hand back what it is given.

    ``pytest.mark.slow(f)`` marks and returns ``f`` where it gets one positional argument alone, so
    that argument must be a written constant (``usefixtures("db")``).
    """
    if not meaning or meaning[:2] != ["pytest", "mark"]:
        return False
    several = len(node.args) > 1 and not any(isinstance(argument, ast.Starred) for argument in node.args)
    named = any(keyword.arg for keyword in node.keywords)
    return several or named or all(isinstance(argument, ast.Constant | ast.JoinedStr) for argument in node.args)


def _harmless_call(node: ast.Call, scope: _ImportScope) -> bool:
    """Whether the call *node* is to something that certainly changes nothing (see _harmless).

    That is a function of the module (what its body does is judged by itself), a class of the module
    whose constructor is (see _harmless_definition), a mark, an exception, or one of _HARMLESS or
    _HARMLESS_METHODS. A result that is called is in doubt, since it may be anything.
    """
    func = node.func
    if isinstance(func, ast.Name) and scope.definition(func.id):
        return _harmless_definition(scope.definition(func.id), scope)
    meaning = scope.called(func)
    if not _harmless_name(meaning) and isinstance(func, ast.Attribute) and func.attr in _HARMLESS_METHODS:
        return _plain_value(func.value, scope)
    keys = [keyword.value for keyword in node.keywords if keyword.arg in ("key", None)]
    if not all(isinstance(key, ast.Lambda) or _harmless_name(scope.called(key)) for key in keys):
        return False
    return _is_marking(node, meaning) or _harmless_name(meaning)


def _plain_value(node: ast.AST, scope: _ImportScope) -> bool:
    """Whether *node* is certainly a value built here (a string, a path, an array), whose methods are its type's.

    That is a constant or a display, what a call to one of _HARMLESS or _HARMLESS_METHODS builds,
    an operation on or an attribute of these (``Path(__file__).parents[1] / "data"``), or a name the
    top level binds once, to one. What is taken out of a container may be anything (_HANDING_BACK).
    """
    if isinstance(node, ast.Name):
        kept = node.id in scope.values and node.id not in scope.inner and len(scope.names[node.id]) == 1
        if kept and node.id not in scope.judged:
            scope.judged[node.id] = False  # while it is judged, so a value of itself is in doubt
            scope.judged[node.id] = _plain_value(scope.values[node.id], scope)
        return kept and scope.judged[node.id]
    if isinstance(node, ast.BinOp):
        return _plain_value(node.left, scope) and _plain_value(node.right, scope)
    if isinstance(node, ast.Subscript):
        return isinstance(node.value, ast.Attribute) and _plain_value(node.value, scope)
    if isinstance(node, ast.Attribute):
        return not node.attr.startswith("_") and _plain_value(node.value, scope)
    if isinstance(node, ast.Call):
        meaning = scope.called(node.func)
        built = _harmless_name(meaning) or (isinstance(node.func, ast.Attribute) and _harmless_call(node, scope))
        return built and _dotted(node.func)[-1:] != ["get"] and ".".join(meaning or []) not in _HANDING_BACK
    return isinstance(
        node,
        ast.Constant
        | ast.JoinedStr
        | ast.Dict
        | ast.List
        | ast.Set
        | ast.Tuple
        | ast.DictComp
        | ast.ListComp
        | ast.SetComp,
    )


def _harmless_name(meaning: list[str] | None) -> bool:
    """Whether *meaning* is one of _HARMLESS, of _HARMLESS_MODULES, or a built-in exception."""
    if not meaning:
        return False
    exception = getattr(builtins, meaning[0], None) if len(meaning) == 1 else None
    return (
        ".".join(meaning) in _HARMLESS
        or (meaning[0] in _HARMLESS_MODULES and not any(part.startswith("_") for part in meaning))
        or (isinstance(exception, type) and issubclass(exception, BaseException))
    )


def _harmless_definition(node: ast.AST | None, scope: _ImportScope) -> bool:
    """Whether calling *node*, a function or class of the module, runs only code judged by itself.

    A class also runs the constructors of its bases, which must each be harmless in the same way.
    """
    if not isinstance(node, ast.ClassDef):
        return node is not None
    for base in node.bases:
        meaning = scope.called(base)
        if meaning and meaning[0] == "<class>":
            name = ".".join(meaning[1:])  # one nested in another class is not looked up, and so in doubt
            if name not in scope.judged:
                scope.judged[name] = False  # while it is judged, so one built on itself is in doubt
                scope.judged[name] = _harmless_definition(scope.definition(name), scope)
            if not scope.judged[name]:
                return False
        elif not _harmless_name(meaning) and ".".join(meaning or []) not in _HARMLESS_BASES:
            return False
    return True


def _plain_dotted(node: ast.AST) -> list[str]:
    """The parts of *node* where it is a name, or attributes of one, and nothing for ``f().x`` or ``x[0].y``."""
    root = node
    while isinstance(root, ast.Attribute):
        root = root.value
    return _dotted(node) if isinstance(root, ast.Name) else []


#: How many meanings of one name are followed: aliases bound twice at each step double them.
_MOST_MEANINGS = 64


def _top_level_meanings(
    parts: list[str], names: dict[str, list[_TopBinding]], *, results: bool = True
) -> list[list[str] | None]:
    """Each dotted name that *parts*, read at the top level of the module, may stand for.

    A name the module binds (*names*, from _top_level_names) stands for each thing it is bound to
    (an alias followed in turn, a class as ``["<class>", name, ...]``), one it does not bind for
    itself as written, and None stands for something not known: a name not dotted, one bound
    otherwise, an alias of itself, or one with more than _MOST_MEANINGS. A name bound to the result
    of a call stands for what was called, or, without *results*, for something not known. A module
    where any name may be bound otherwise is not judged by this: nothing in it is taken as certainly
    collected (see _collected).
    """
    meanings: list[list[str] | None] = []
    pending = [(parts, frozenset[str]())]  # a dotted name, and the aliases followed to it
    while pending:
        if len(meanings) + len(pending) > _MOST_MEANINGS:
            return [None]
        followed, seen = pending.pop()
        if not followed or followed[0] in seen:
            meanings.append(None)
            continue
        first, rest = followed[0], followed[1:]
        if first not in names:
            meanings.append(followed)
            continue
        for binding in names[first]:
            if binding is None or (binding[0] == "result" and not results):
                pending.append(([], seen))
            elif binding[0] in ("alias", "result"):
                pending.append(([*binding[1], *rest], seen | {first}))
            else:
                meanings.append([*(["<class>"] if binding[0] == "class" else []), *binding[1], *rest])
    return meanings


#: Names whose binding in a class body may stop pytest collecting it, or a class built on it.
_UNCOLLECTED_BY = frozenset({"__init__", "__new__", "__test__", "__init_subclass__"})


def _body_names(body: list[ast.stmt]) -> list[str]:
    """The names a class body binds itself, once per binding: by ``def``, ``class``, import or any assignment.

    ``__test__ = True`` binds nothing here, since it leaves the class collected.
    """
    names: list[str] = []
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if (
            isinstance(node, ast.Assign)
            and [_dotted(target) for target in node.targets] == [["__test__"]]
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names += [name for name, _ in _top_import(node)]
        elif not isinstance(node, ast.Lambda):
            name, _ = _plain_binding(node)
            if name:
                names.append(name)
            pending += ast.iter_child_nodes(node)
    return names


def _module_bindings(tree: ast.Module) -> set[str]:
    """The names a module binds at its top level other than by importing them.

    That is the ``def`` and ``class`` names, and every name stored, deleted, caught or matched outside
    the bodies of its functions, classes and lambdas (their defaults and decorators included, as they
    run at the top level). A comprehension's own variables are not counted, its ``:=`` targets are.
    ``x = x`` keeps what ``x`` was and binds nothing.
    """
    bound = set()
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            if not isinstance(node, ast.Lambda):
                bound.add(node.name)
                pending += node.decorator_list
            if isinstance(node, ast.ClassDef):
                pending += [*node.bases, *node.keywords]
            else:
                pending += [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
            continue
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            bound |= {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
            and node.targets[0].id == node.value.id
        ):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        pending += ast.iter_child_nodes(node)
    return bound


def _symbol_table(source: bytes, label: str) -> symtable.SymbolTable | None:
    """The module's symbol table, or ``None`` when Python cannot build it."""
    try:
        return symtable.symtable(source.decode(), label, "exec")
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None


#: The pytest helpers a ``with`` block asserts through: the call is an assertion.
_RAISING = (["pytest", "raises"], ["pytest", "warns"])


def _raising(meanings: list[list[str]]) -> bool:
    """Whether every one of *meanings* is ``pytest.raises`` or ``pytest.warns``."""
    return bool(meanings) and all(meaning[-2:] in _RAISING for meaning in meanings)


#: Where a name is bound: ``("import", dotted name, ())``; ``("alias", dotted name, scopes)`` for
#: ``name = a.b`` (``a`` read in those scopes, innermost last); ``("other", [], ())`` for any other
#: binding, whose value is not followed.
_Site = tuple[str, list[str], tuple[ast.AST, ...]]

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, *_COMPREHENSIONS)


#: The scope _declared gives a ``nonlocal`` name: the nearest function around that binds it.
_NONLOCAL = -1


def _declared(body: list[ast.stmt], chain: tuple[ast.AST, ...]) -> dict[str, int]:
    """The names *body* declares ``global`` or ``nonlocal``, each with the scope that binds it.

    *body* is that of the innermost scope of *chain*; a scope is given by its index in *chain*, or
    is _NONLOCAL for a ``nonlocal`` name, which _Bindings places once the whole module is read.
    """
    found: dict[str, int] = {}
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.Global):
            found |= dict.fromkeys(node.names, 0)
        elif isinstance(node, ast.Nonlocal):
            found |= dict.fromkeys(node.names, _NONLOCAL)
        pending += ast.iter_child_nodes(node)
    return found


def _import_sites(node: ast.Import | ast.ImportFrom) -> list[tuple[str, _Site]]:
    """The names an import binds, each with its site (see _Site).

    A star import binds only the names _import_bindings knows it to: none from a module other than
    pytest or unittest.
    """
    if isinstance(node, ast.ImportFrom) and node.level:
        # A relative import binds names whose value cannot be followed from here.
        return [(alias.asname or alias.name, ("other", [], ())) for alias in node.names if alias.name != "*"]
    sites: list[tuple[str, _Site]] = [(name, ("import", meaning, ())) for name, meaning in _import_bindings(node)]
    if isinstance(node, ast.Import):
        roots = [alias.name.split(".")[0] for alias in node.names if not alias.asname]
        sites += [(root, ("import", [root], ())) for root in roots]
    return sites


def _plain_binding(node: ast.AST) -> tuple[str | None, bool]:
    """The name *node* binds, if it is a binding not handled by _Bindings itself.

    That is any but a definition, an import or an assignment of a dotted name; with it, whether the
    name is bound in the module rather than in the scope *node* is in.
    """
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
        return node.id, False
    if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
        return node.name, False
    if isinstance(node, ast.MatchMapping):
        return node.rest, False
    if type(node).__name__ == "TypeAlias":
        return node.name.id, False  # type: ignore[attr-defined]
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store | ast.Del)
        and isinstance(node.value, ast.Call)
        and _dotted(node.value.func) in (["globals"], ["vars"])
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value, True  # ``globals()["raises"] = ...``
    return None, False


class _Bindings:
    """Every binding of every name in a module, by the ``id`` of the scope that binds it.

    A scope is the module, a function, a class, a lambda or a comprehension; ``global`` and
    ``nonlocal`` are followed. *chain* is the scopes a node is in, innermost last, and *declared*
    the names its innermost scope declares ``global`` or ``nonlocal`` (see _declared).
    """

    def __init__(self, tree: ast.Module) -> None:
        self.sites: dict[int, dict[str, list[_Site]]] = {}
        # The names each function or class body declares ``global`` or ``nonlocal`` (see _declared).
        self.declares: dict[int, dict[str, int]] = {}
        # Bindings of ``nonlocal`` names, placed once every other binding is known.
        self._nonlocal: list[tuple[tuple[ast.AST, ...], str, _Site]] = []
        module = (tree,)
        declared = _declared(tree.body, module)
        for statement in tree.body:
            self._visit(statement, module, declared)
        # Outermost first, so a ``nonlocal`` of a ``nonlocal`` finds the binding it names.
        for chain, name, site in sorted(self._nonlocal, key=lambda entry: len(entry[0])):
            functions = [scope for scope in chain[1:-1] if not isinstance(scope, ast.ClassDef)]
            binding = [scope for scope in functions if name in self.sites.get(id(scope), {})]
            scope = (binding or functions or [chain[-1]])[-1]
            self._add(scope, name, site)

    def _add(self, scope: ast.AST, name: str, site: _Site) -> None:
        sites = self.sites.setdefault(id(scope), {}).setdefault(name, [])
        if site not in sites:  # the same alias twice adds nothing, and would double every lookup
            sites.append(site)

    def _bind(self, chain: tuple[ast.AST, ...], declared: dict[str, int], name: str, site: _Site) -> None:
        if declared.get(name) == _NONLOCAL:
            self._nonlocal.append((chain, name, site))
            return
        self._add(chain[declared[name]] if name in declared else chain[-1], name, site)

    def _other(self, chain: tuple[ast.AST, ...], declared: dict[str, int], name: str) -> None:
        self._bind(chain, declared, name, ("other", [], ()))

    def _visit(self, node: ast.AST, chain: tuple[ast.AST, ...], declared: dict[str, int]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            self._scope(node, chain, declared)
        elif isinstance(node, _COMPREHENSIONS):
            self._comprehension(node, chain, declared)
        elif isinstance(node, ast.NamedExpr):
            # ``:=`` in a comprehension binds in the nearest scope around it that is not one.
            depth = len(chain)
            while depth > 1 and isinstance(chain[depth - 1], _COMPREHENSIONS):
                depth -= 1
            around = declared if depth == len(chain) else self.declares.get(id(chain[depth - 1]), {})
            self._other(chain[:depth], around, node.target.id)
            self._visit(node.value, chain, declared)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for name, site in _import_sites(node):
                self._bind(chain, declared, name, site)
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None and _dotted(node.value):
            self._alias(node, _dotted(node.value), chain, declared)
        else:
            name, in_module = _plain_binding(node)
            if name:
                self._other(chain[:1] if in_module else chain, {} if in_module else declared, name)
            for child in ast.iter_child_nodes(node):
                self._visit(child, chain, declared)

    def _alias(
        self, node: ast.Assign | ast.AnnAssign, value: list[str], chain: tuple[ast.AST, ...], declared: dict[str, int]
    ) -> None:
        """``name = a.b``: each name target is an alias of *value*, read in the scopes of *chain*."""
        if isinstance(node, ast.AnnAssign):
            self._visit(node.annotation, chain, declared)
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                self._bind(chain, declared, target.id, ("alias", value, chain))
            else:
                self._visit(target, chain, declared)

    def _scope(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda,
        chain: tuple[ast.AST, ...],
        declared: dict[str, int],
    ) -> None:
        # Decorators, defaults and bases run in the scope around; the body in its own.
        outside: list[ast.AST] = [*getattr(node, "decorator_list", [])]
        if isinstance(node, ast.ClassDef):
            outside += [*node.bases, *node.keywords]
        else:
            outside += [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
        for child in outside:
            self._visit(child, chain, declared)
        if not isinstance(node, ast.Lambda):
            self._other(chain, declared, node.name)
        inner = (*chain, node)
        body = node.body if isinstance(node.body, list) else [node.body]
        inside = _declared(body, inner)
        self.declares[id(node)] = inside
        if not isinstance(node, ast.ClassDef):
            # Only this function's own arguments: a lambda in a default binds its own.
            arguments = node.args
            own = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
            for arg in own:
                if arg is not None:
                    self._other(inner, inside, arg.arg)
        for child in body:
            self._visit(child, inner, inside)

    def _comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        chain: tuple[ast.AST, ...],
        declared: dict[str, int],
    ) -> None:
        # The first iterable runs in the scope around; the rest in the comprehension's own.
        self._visit(node.generators[0].iter, chain, declared)
        inner = (*chain, node)
        for index, generator in enumerate(node.generators):
            # Only the names the target stores: ``for pytest.state in ...`` reads pytest.
            self._visit(generator.target, inner, {})
            for child in [*([generator.iter] if index else []), *generator.ifs]:
                self._visit(child, inner, {})
        for child in [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]:
            self._visit(child, inner, {})


def _meanings_in(
    name: str,
    chain: tuple[ast.AST, ...],
    bindings: _Bindings,
    seen: frozenset[tuple[int, str]] = frozenset(),
) -> list[list[str]] | None:
    """Every dotted name that *name*, read in the innermost scope of *chain*, may stand for.

    The name is looked up as Python does: in the nearest scope around the read that binds it, where
    a class body is seen only from inside itself. Every binding in that scope counts, wherever it
    is and whether or not it runs; an import gives its dotted name, and an alias (``name = a.b``)
    is followed to what ``a`` stands for where it is read. None when any other binding is there:
    what that binds is not known. A name bound nowhere stands for itself. A scope that declares the
    name ``global`` reads it from the module, whatever the scopes between bind.
    """
    sites = bindings.sites
    last = len(chain) - 1
    owner = None
    for index, scope in reversed(list(enumerate(chain))):
        if index != 0 and bindings.declares.get(id(scope), {}).get(name) == 0:
            owner = chain[0] if name in sites.get(id(chain[0]), {}) else None
            break
        if (index in (0, last) or not isinstance(scope, ast.ClassDef)) and name in sites.get(id(scope), {}):
            owner = scope
            break
    if owner is None:
        return [[name]]
    key = (id(owner), name)
    if key in seen:
        return []  # ``name = name``, directly or through other aliases, adds no meaning of its own.
    meanings: list[list[str]] = []
    for kind, parts, where in sites[id(owner)][name]:
        if kind == "other":
            return None
        if kind == "import":
            meanings.append(parts)
            continue
        found = _meanings_in(parts[0], where, bindings, seen | {key})
        if found is None:
            return None
        meanings += [[*meaning, *parts[1:]] for meaning in found]
    return meanings


#: The names a replacement of pytest.raises or pytest.warns gives as text (see replacement_sites).
_REPLACED_TEXT = frozenset({"pytest", "raises", "warns", "pytest.raises", "pytest.warns"})


def replacement_sites(tree: ast.Module) -> int:
    """How many places in *tree* may replace ``pytest.raises`` or ``pytest.warns`` at run time.

    Read by their shape, not their meaning, so no way of reaching the object escapes: an assignment
    to or ``del`` of any attribute named ``raises`` or ``warns`` (``pytest.raises = ...``,
    ``pt.raises``, ``sys.modules["pytest"].raises``, ``importlib.import_module("pytest").raises``);
    and ``"pytest"``, ``"raises"``, ``"warns"``, ``"pytest.raises"`` or ``"pytest.warns"`` written
    as a call's argument (``setattr``, ``monkeypatch.setattr``, ``mock.patch``, ``patch.object``,
    ``import_module``, under any name and passed by keyword or not) or as the name of a keyword
    (``vars(pytest).update(raises=...)``), as a dict key
    (``patch.dict(sys.modules, {"pytest": ...})``) or as the key of an assigned or deleted
    subscript (``sys.modules["pytest"] = ...``). A call to ``getattr`` or ``hasattr`` is a site
    too: another module may have replaced the builtin. Only the ``match=`` of a call to ``raises``
    or ``warns`` is not.
    """

    def text(node: ast.AST | None) -> bool:
        return isinstance(node, ast.Constant) and node.value in _REPLACED_TEXT

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store | ast.Del):
            count += node.attr in ("raises", "warns")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            count += text(node.slice)
        elif isinstance(node, ast.Call):
            pattern = _dotted(node.func)[-1:] in (["raises"], ["warns"])
            keywords = [k for k in node.keywords if not (pattern and k.arg == "match")]
            count += sum(map(text, [*node.args, *(k.value for k in keywords)]))
            count += sum(k.arg in _REPLACED_TEXT for k in keywords)  # update(raises=...)
        elif isinstance(node, ast.Dict):
            count += sum(map(text, node.keys))
    return count


def _assigned_as_global(table: symtable.SymbolTable) -> set[str]:
    """The names a function in *table* declares ``global`` and binds."""
    names = {s.get_name() for s in table.get_symbols() if s.is_declared_global() and s.is_assigned()}
    for child in table.get_children():
        names |= _assigned_as_global(child)
    return names


_NO_VALUE = object()


def _literal(node: ast.AST) -> object:
    """The value of a constant expression, or ``_NO_VALUE`` when it is not one."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NO_VALUE


def _without_calls(node: ast.AST) -> bool:
    return not any(
        isinstance(n, ast.Call | ast.Await | ast.Yield | ast.YieldFrom | ast.NamedExpr) for n in ast.walk(node)
    )


def _same(a: ast.AST, b: ast.AST) -> bool:
    """Whether two expressions are the same name or constant, so they evaluate to the same object.

    An attribute or subscript read twice may give two different values (a property, a custom
    ``__getitem__``), so it is never the same.
    """
    plain = all(isinstance(n, ast.Name | ast.Constant | ast.expr_context) for n in ast.walk(a))
    return plain and ast.dump(a) == ast.dump(b)


def _always(node: ast.AST, *, true: bool) -> bool:
    """Whether *node* is true (or false) whatever the code under test does."""
    if isinstance(node, ast.Tuple | ast.List | ast.Set | ast.Dict):
        # An unpacked part (``*values``, ``**values``) may be empty, so only the others make it true.
        parts = node.keys if isinstance(node, ast.Dict) else node.elts
        if true:
            return any(part is not None and not isinstance(part, ast.Starred) for part in parts)
        return not parts
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _always(node.operand, true=not true)
    if isinstance(node, ast.BoolOp):
        combine = any if isinstance(node.op, ast.Or) == true else all
        return combine(_always(value, true=true) for value in node.values)
    if (
        true
        and isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq | ast.Is | ast.LtE | ast.GtE)
    ):
        return _same(node.left, node.comparators[0])
    value = _literal(node)
    return value is not _NO_VALUE and bool(value) == true


#: unittest's helpers (called on ``self``) and numpy's and pandas' helpers that check one value's
#: truth, with the truth they require.
_TRUTH_ASSERTS = {"assertTrue": True, "assert_": True, "assertFalse": False}

#: The same for helpers that compare their first two arguments for (near) equality or order.
_EQUALITY_ASSERTS = frozenset(
    {
        "assertEqual",
        "assertEquals",
        "assertIs",
        "assertAlmostEqual",
        "assertLessEqual",
        "assertGreaterEqual",
        "assertCountEqual",
        "assertSequenceEqual",
        "assertListEqual",
        "assertTupleEqual",
        "assertSetEqual",
        "assertDictEqual",
        "assertMultiLineEqual",
        "assert_equal",
        "assert_array_equal",
        "assert_allclose",
        "assert_almost_equal",
        "assert_array_almost_equal",
        "assert_approx_equal",
        "assert_array_almost_equal_nulp",
        "assert_frame_equal",
        "assert_series_equal",
        "assert_index_equal",
    }
)

#: The names these helpers give their first and second argument.
_FIRST_ARGUMENT = ("expr", "expr1", "first", "actual", "x", "a", "seq1", "list1", "tuple1", "set1", "d1", "left", "val")
_SECOND_ARGUMENT = ("expr2", "second", "desired", "y", "b", "seq2", "list2", "tuple2", "set2", "d2", "right")


def _argument(node: ast.Call, position: int, names: tuple[str, ...]) -> ast.expr | None:
    """The argument at *position*, given positionally or by one of *names*."""
    if position < len(node.args):
        return node.args[position]
    return next((keyword.value for keyword in node.keywords if keyword.arg in names), None)


def _vacuous_call(name: list[str], node: ast.Call) -> bool:
    """Whether a truth or equality helper called as *name* cannot fail.

    Only those helpers are judged, and only as unittest's (``self.assertEqual``) or numpy's or
    pandas' (as imported): other ``assert*`` calls, such as a mock's ``assert_called_with(1)``,
    compare their arguments with something else.
    """
    helper = name[-1]
    if name[:-1] != ["self"] and name[0] not in ("numpy", "pandas"):
        return False
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
        return False
    first = _argument(node, 0, _FIRST_ARGUMENT)
    if helper in _TRUTH_ASSERTS:
        return first is not None and _always(first, true=_TRUTH_ASSERTS[helper])
    second = _argument(node, 1, _SECOND_ARGUMENT)
    if helper not in _EQUALITY_ASSERTS or first is None or second is None:
        return False
    # equal_nan=False makes the same array fail against itself when it holds a NaN.
    if any(keyword.arg == "equal_nan" and _literal(keyword.value) is not True for keyword in node.keywords):
        return False
    values = _literal(first), _literal(second)
    if helper == "assertIs":
        equal = values[0] is values[1] and type(values[0]) in (type(None), bool)
    else:
        equal = _NO_VALUE not in values and values[0] == values[1]
    return equal or _same(first, second)


def _builds_dict(node: ast.Call) -> bool:
    return isinstance(node.func, ast.Name) and node.func.id == "dict"


def spread_names(tree: ast.AST) -> set[str]:
    """The names *tree* passes as ``**name`` or ``**name(...)``, to a call or into a mapping."""
    names: set[str] = set()
    for node in ast.walk(tree):
        values: list[ast.expr] = []
        if isinstance(node, ast.Call):
            values = [k.value for k in node.keywords if k.arg is None]
        elif isinstance(node, ast.Dict):
            values = [v for k, v in zip(node.keys, node.values, strict=True) if k is None]
        for value in values:
            target = value.func if isinstance(value, ast.Call) else value
            if isinstance(target, ast.Name):
                names.add(target.id)
    return names


def imported_spread_names(tree: ast.AST) -> set[tuple[str, str]]:
    """What *tree* imports from another module and passes as ``**name``: (module, name as named there).

    The module is the last part of its dotted name, as its file is named; a star import stands for
    every name *tree* passes so.
    """
    spread = spread_names(tree)
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            module = node.module.rpartition(".")[2]
            for alias in node.names:
                if alias.name == "*":
                    found |= {(module, name) for name in spread}
                elif (alias.asname or alias.name) in spread:
                    found.add((module, alias.name))
    return found


def _passed_mappings(tree: ast.Module, called: set[str], imported: set[str]) -> dict[int, str]:
    """The mappings in *tree* that may reach a call as ``**mapping``: their ids, each with its name.

    A mapping is a ``{...}`` literal, a dict comprehension or a ``dict(...)`` call. It may reach a
    call when it is written there as ``**mapping``; when a function binds it to a name that function
    passes as ``**name``; when the module binds it to a name the module passes so, or that a test file
    imports from this module (by name or ``*``) and passes so (*imported*); or when a function, or a lambda bound to a name, returns or
    yields it whose name any test file passes as ``**name`` or ``**name()`` (*called*: a fixture is
    passed by its name). A name bound in one function and passed in another is not followed.

    The name is the one it is bound to or returned from (empty where it is written at the call), so
    that two mappings bound to different names are never taken for each other.
    """
    found: list[tuple[str, ast.expr | None]] = []

    def visit(node: ast.AST, passed: set[str]) -> None:
        if isinstance(node, ast.Call):
            found.extend(("", k.value) for k in node.keywords if k.arg is None)
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            label = ", ".join(sorted(names))
            if names & passed:
                found.append((label, node.value))
            if isinstance(node.value, ast.Lambda) and names & called:
                found.append((label, node.value.body))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            if not isinstance(node, ast.Lambda) and node.name in called:
                found.extend((node.name, n.value) for n in ast.walk(node) if isinstance(n, ast.Return | ast.Yield))
            passed = spread_names(node)
        for child in ast.iter_child_nodes(node):
            visit(child, passed)

    visit(tree, imported | spread_names(tree))
    return {
        id(value): label
        for label, value in found
        if isinstance(value, ast.Dict | ast.DictComp) or (isinstance(value, ast.Call) and _builds_dict(value))
    }


class _Raising:
    """Which calls in a test module are ``pytest.raises`` or ``pytest.warns``, by the names they read.

    Replacing the objects themselves at run time is reported apart, as raises-replaced (see
    replacement_sites), so it is not guessed at here.
    """

    def __init__(self, module: ast.Module) -> None:
        self.module = module
        self._bindings = _Bindings(module)

    def called(self, func: ast.AST, scopes: tuple[ast.AST, ...]) -> bool:
        """Whether a call of *func*, read in *scopes* (innermost last), is one of them.

        Every binding of the name it starts with, in the scope that binds it where the call reads
        it, must lead there through imports and aliases: ``raises = contextlib.nullcontext``, a
        ``def raises``, an argument or a relative import makes ``with raises(...)`` assert nothing.
        """
        parts = _dotted(func)
        if not parts:
            return False
        meanings = _meanings_in(parts[0], scopes, self._bindings)
        return meanings is not None and _raising([[*meaning, *parts[1:]] for meaning in meanings])


def _children_except(node: ast.AST, visited: list[ast.AST]) -> list[ast.AST]:
    """The nodes generic_visit would visit under *node*, but none of *visited* or what is under it."""
    skip = {id(child) for child in visited}
    pending, found = list(ast.iter_child_nodes(node)), []
    while pending:
        child = pending.pop(0)
        if id(child) in skip:
            continue
        if any(id(inner) in skip for inner in ast.walk(child)):
            # Only a comprehension's or a lambda's ``arguments`` node holds one: neither has a visitor.
            pending[:0] = ast.iter_child_nodes(child)
            continue
        found.append(child)
    return found


class _TestScan(ast.NodeVisitor):
    """Collect, per function, its assertions, parametrize cases, skips and tolerances."""

    def __init__(
        self,
        imported: dict[str, list[list[str]]] | None = None,
        bound: set[str] | None = None,
        table: symtable.SymbolTable | None = None,
        mappings: dict[int, str] | None = None,
        *,
        raising: _Raising | None = None,
    ) -> None:
        self.functions: dict[str, _Function] = {"<module>": _Function()}
        # The ids of the mappings (``{...}``, comprehensions, ``dict(...)``) that may reach a call
        # as ``**mapping``, each with the name it is bound to: see _passed_mappings.
        self._mappings = mappings or {}
        self._stack: list[str] = []
        self._imported = imported or {}
        # The names the module binds other than by import, and Python's own scopes from the module's
        # symbol table, innermost last (None where it has none to match the code).
        self._bound = (bound or set()) | (_assigned_as_global(table) if table else set())
        self._tables: list[symtable.SymbolTable | None] = [table]
        self._used: set[int] = set()
        # Which calls are pytest.raises or pytest.warns, and the scopes the visit is in, outermost first.
        self._raising = raising or _Raising(ast.Module(body=[], type_ignores=[]))
        self._scopes: list[ast.AST] = [self._raising.module]
        # What each name the module binds at its top level may stand for: see _top_level_names.
        self._top_names = _top_level_names(self._raising.module)
        self._global = set(_declared_global(_run_on_import(self._raising.module)))

    def _resolve(self, node: ast.AST) -> list[list[str]]:
        """Every dotted name *node* may stand for.

        That is the name as written, and with each leading part the module binds (a name, or an
        attribute such as ``holder.off``) replaced by each thing it is bound to. Scopes and order are not followed: a name read anywhere in the module may stand for anything
        any binding in it gave the name, even where a function, class or comprehension binds the same
        name to something else. That can only report a skip that is not one (to be declared), never
        hide one that is.
        """
        parts = _dotted(node)
        if not parts:
            return []
        return _expanded(self._imported, parts)

    def _top_level(self, node: ast.AST) -> list[list[str] | None]:
        """What *node*, read at the top of the module, may stand for: see _top_level_meanings."""
        return _top_level_meanings(_plain_dotted(node), self._top_names[0])

    def _is_mark(self, decorator: ast.expr) -> bool:
        """Whether *decorator* is certainly a ``pytest.mark`` one, which leaves a test collected."""
        meanings = self._top_level(decorator.func if isinstance(decorator, ast.Call) else decorator)
        return all(meaning is not None and meaning[:2] == ["pytest", "mark"] for meaning in meanings)

    def _judged(self, func: ast.AST, names: list[list[str]]) -> list[list[str]]:
        """The meanings of a called name that may judge it unable to fail.

        A name bound other than by import where the call reads it (by Python's scopes) may not be the
        imported helper there, so only its name as written is judged then.
        """
        parts = _dotted(func)
        return names[:1] if parts and self._shadowed(parts[0]) else names

    def _shadowed(self, name: str) -> bool:
        """Whether *name*, read here, may be something other than what the module imported."""
        table = self._tables[-1]
        if table is None:
            return True
        if table.get_type() != "module":
            try:
                symbol = table.lookup(name)
            except KeyError:
                return True
            if not symbol.is_global():
                # Local, an argument, a class attribute read in its body, or bound by an enclosing function.
                return True
            table = self._tables[0]
            if table is None:
                return True
        try:
            symbol = table.lookup(name)
        except KeyError:
            return name in self._bound
        # An imported name also bound otherwise is told apart by the module's own bindings.
        return name in self._bound or (symbol.is_assigned() and not symbol.is_imported())

    def _scope(self, node: ast.AST, name: str) -> None:
        """Visit *node* in the symbol table Python gives it (the enclosing one for an inlined comprehension).

        Python 3.15 names an anonymous scope ``<lambda>`` where earlier versions name it ``lambda``.
        """
        parent = self._tables[-1]
        children = parent.get_children() if parent else []
        table = next(
            (
                c
                for c in children
                if c.get_name() in (name, f"<{name}>")
                and c.get_lineno() == node.lineno
                and c.get_id() not in self._used
            ),
            None,
        )
        if table is not None:
            self._used.add(table.get_id())
            if table.get_type() == "type parameters":
                table = next((c for c in table.get_children() if c.get_name() == name), None)
        elif isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp):
            table = parent
        self._tables.append(table)
        self._scopes.append(node)

    def _key(self) -> str:
        return ".".join(self._stack) or "<module>"

    def _current(self) -> _Function:
        return self.functions.setdefault(self._key(), _Function())

    def _enter(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self._stack.append(node.name)
        self._scope(node, node.name)
        function = self.functions.setdefault(".".join(self._stack), _Function())
        function.tree = ast.dump(node)
        function.marked_only = all(self._is_mark(decorator) for decorator in node.decorator_list)
        names, unknown = self._top_names
        if len(self._stack) == 1:
            function.settled = not unknown and len(names[node.name]) == 1
        else:
            function.settled = self.functions[".".join(self._stack[:-1])].binds.count(node.name) == 1
            function.settled &= not unknown and node.name not in self._global
        if isinstance(node, ast.ClassDef):
            function.kind = "class"
            function.marked_only &= not node.keywords
            function.bases = [self._top_level(base) for base in node.bases]
            function.binds = _body_names(node.body)
        else:
            function.hook = node.name.startswith("pytest_") or any(
                _dotted(decorator.func if isinstance(decorator, ast.Call) else decorator)[-1:] == ["hookimpl"]
                for decorator in node.decorator_list
            )
            for decorator in node.decorator_list:
                call = decorator if isinstance(decorator, ast.Call) else None
                if call and _dotted(call.func)[-1:] == ["parametrize"]:
                    values = next((k.value for k in call.keywords if k.arg == "argvalues"), None)
                    if values is None and len(call.args) > _PARAMETRIZE_VALUES:
                        values = call.args[_PARAMETRIZE_VALUES]
                    if isinstance(values, ast.List | ast.Tuple):
                        function.cases += len(values.elts)
        self.generic_visit(node)
        self._tables.pop()
        self._scopes.pop()
        self._stack.pop()

    def _nested(self, node: ast.Lambda | ast.GeneratorExp | ast.ListComp | ast.SetComp | ast.DictComp) -> None:
        names = {ast.Lambda: "lambda", ast.GeneratorExp: "genexpr", ast.ListComp: "listcomp"}
        # A lambda's defaults and a comprehension's first iterable run in the scope around it.
        if isinstance(node, ast.Lambda):
            outside = [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
        else:
            outside = [node.generators[0].iter]
        for child in outside:
            self.visit(child)
        self._scope(node, names.get(type(node), "setcomp" if isinstance(node, ast.SetComp) else "dictcomp"))
        for child in _children_except(node, outside):
            self.visit(child)
        self._tables.pop()
        self._scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._nested(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._nested(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._nested(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._nested(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        if id(node) in self._mappings:
            self._current().record(self._mapping(node, "{}"), "{}", {}, [node], {})
        self._nested(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        if self._stack and not _always(node.test, true=True):
            self._current().asserts += 1
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # ``pytest.skip`` as written, or an attribute an alias stored a skip to (``holder.off``) read.
        names = self._resolve(node)
        if (node.attr in _SKIPS and any({"pytest", "unittest", "mark"} & set(name) for name in names)) or (
            isinstance(node.ctx, ast.Load) and any(name[-1] in _SKIPS and name[0] in _ROOTS for name in names)
        ):
            self._current().skips += 1
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        names = self._resolve(node) if isinstance(node.ctx, ast.Load) else []
        if any(name[-1] in _SKIPS and name[0] in _ROOTS for name in names):
            self._current().skips += 1

    def _mapping(self, node: ast.expr, form: str) -> str:
        """The form a followed mapping is recorded in: *form*, after the name it is bound to."""
        label = self._mappings.get(id(node), "")
        return f"{label} = {form}" if label else form

    def visit_Call(self, node: ast.Call) -> None:
        # A ``dict(...)`` that reaches a call is followed at module level too, like ``{...}``.
        if self._stack or id(node) in self._mappings:
            function = self._current()
            names = self._resolve(node.func)
            if self._raising.called(node.func, tuple(self._scopes)) or (
                any(name[-1].startswith("assert") for name in names)
                and not any(_vacuous_call(name, node) for name in self._judged(node.func, names))
            ):
                function.asserts += 1
            tolerances = [k for k in node.keywords if k.arg in _TOLERANCE_KEYWORDS]
            bare = ast.Call(node.func, node.args, [k for k in node.keywords if k not in tolerances])
            function.record(
                self._mapping(node, ast.unparse(bare)),
                ast.unparse(node.func),
                {str(k.arg): k.value for k in tolerances},
                [k.value for k in node.keywords if k.arg is None],
                _tolerance_defaults(self._judged(node.func, names))
                if id(node) in self._mappings or not _builds_dict(node)
                else None,
            )
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        # A mapping that reaches a call as ``**mapping`` is followed like a call to a function whose
        # defaults are not known: a tolerance it gains by key is an item. A key it computes may be
        # any tolerance, so it stands for the value as written, like a ``**`` entry.
        if id(node) in self._mappings:
            named: dict[str, ast.expr] = {}
            rest: list[tuple[ast.expr | None, ast.expr]] = []
            spread: list[ast.expr] = []
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in _TOLERANCE_KEYWORDS:
                    named[key.value] = value
                elif key is None or not isinstance(key, ast.Constant):
                    spread.append(value if key is None else ast.Dict([key], [value]))
                else:
                    rest.append((key, value))
            bare = ast.Dict([k for k, _ in rest], [v for _, v in rest])
            self._current().record(self._mapping(node, ast.unparse(bare)), "{}", named, spread, {})
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assigned(node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._assigned([node.target], node.value)
        self.generic_visit(node)

    def _assigned(self, targets: list[ast.expr], value: ast.expr) -> None:
        for target in targets:
            if isinstance(target, ast.Name) and _TOLERANCE_NAME.search(target.id):
                self._current().tolerances.setdefault(target.id, []).append(("", _number(value)))


def scan_tests(path: Path, label: str, spread: tuple[set[str], set[tuple[str, str]]] | None = None) -> _TestScan:
    """Scan one Python file under the test directories.

    *spread*: the names any of them passes as ``**name`` or ``**name()``, and those of them it
    imported, with the module it imported each from (see _passed_mappings).
    """
    tree = _parse(path, label)
    called, imported = spread or (set(), set())
    # A helper imported under another name is returned from under the name it is defined with.
    mine = {name for module, name in imported if module == path.stem}
    mappings = _passed_mappings(tree, called | mine, mine)
    scan = _TestScan(
        _imported_names(tree),
        _module_bindings(tree),
        _symbol_table(path.read_bytes(), label),
        mappings,
        raising=_Raising(tree),
    )
    scan.visit(tree)
    return scan


def _not_looser(base: object, head: object) -> bool:
    """Whether the tolerance *head* is no looser than *base*: the same, or a number no larger."""
    if isinstance(base, float) and isinstance(head, float):
        return head <= base
    return repr(head) == repr(base)


def _settle(base: list[object], head: list[object]) -> tuple[bool, list[object], list[object]]:
    """Compare the tolerances passed to one call: whether one was loosened, and what is unpaired.

    A value kept exactly is unchanged. Of the rest, as many on each side are paired in source
    order; otherwise, since any base value could be the one a head value replaced, each head value
    must be no looser than every base value, and the surplus base values count as removed. A side
    left empty leaves the other side's values unpaired.
    """
    head = list(head)
    rest = []
    for value in base:
        same = next((i for i, h in enumerate(head) if repr(h) == repr(value)), None)
        if same is None:
            rest.append(value)
        else:
            del head[same]
    if not rest or not head:
        return False, rest, head
    if len(rest) == len(head):
        return not all(_not_looser(b, h) for b, h in zip(rest, head, strict=True)), [], []
    loosened = not all(_not_looser(b, h) for h in head for b in rest)
    return loosened, rest[len(head) :], []


def _loosened(
    base: list[tuple[str, object]],
    head: list[tuple[str, object]],
    *,
    removed: bool,
    base_calls: Counter[str] | None = None,
    head_calls: Counter[str] | None = None,
) -> bool:
    """Whether the tolerances *head* of one name are looser than *base*.

    The tolerances passed to the same call (the call without its tolerance arguments) are
    compared first. A call found on one side only was edited, added or removed: each edited call
    is paired with the most similar call left on the other side, and its tolerance compared with
    that call's. A base value left over went with a removed call, which is allowed only when
    *removed* (assertions were removed, and are reported as such); a head value left over belongs
    to an added call. A call still present that has lost the tolerance (more copies of it without
    one than on the base side, counted from *base_calls* and *head_calls*) is a removed tolerance.
    """
    base_calls = base_calls or Counter()
    head_calls = head_calls or Counter()
    unpaired_base: list[tuple[str, object]] = []
    unpaired_head: list[tuple[str, object]] = []
    for call in dict.fromkeys(where for where, _ in (*base, *head)):
        with_base = sum(1 for w, _ in base if w == call)
        with_head = sum(1 for w, _ in head if w == call)
        if call and head_calls[call] - with_head > base_calls[call] - with_base:
            return True
        loosened, left_base, left_head = _settle([v for w, v in base if w == call], [v for w, v in head if w == call])
        if loosened:
            return True
        unpaired_base += [(call, v) for v in left_base]
        unpaired_head += [(call, v) for v in left_head]
    pairs = sorted(
        (
            (-difflib.SequenceMatcher(None, b[0], h[0]).ratio(), i, j)
            for i, b in enumerate(unpaired_base)
            for j, h in enumerate(unpaired_head)
        )
    )
    paired_base: set[int] = set()
    paired_head: set[int] = set()
    for _, i, j in pairs:
        if i in paired_base or j in paired_head:
            continue
        paired_base.add(i)
        paired_head.add(j)
        if not _not_looser(unpaired_base[i][1], unpaired_head[j][1]):
            return True
    return len(paired_base) < len(unpaired_base) and not removed


def _tolerance_defaults(names: list[list[str]]) -> dict[str, float]:
    """The defaults of the tolerances a call to one of *names* falls back to (the strictest, if several)."""
    found = [_TOLERANCE_DEFAULTS[tuple(name)] for name in names if tuple(name) in _TOLERANCE_DEFAULTS]
    keys = set.intersection(*(set(table) for table in found)) if found else set()
    return {key: min(table[key] for table in found) for key in keys}


class _Implicit(str):
    """A tolerance a call does not name: ``""`` for its default, else the ``**mapping`` arguments."""


def _gained(before: _Function, after: _Function, key: str) -> bool:
    """Whether a call that did not name the tolerance *key* now sets a looser one.

    Such a call either fell back to its function's default (from ``defaults``; where that is not
    known, any value counts as looser) or passed ``**mapping`` arguments, which only the same
    mappings match. The base calls set that way that are fewer now are paired with what replaced
    them, most similar first, among calls to the same function (any function with known defaults
    counts as one, so renaming or aliasing it still pairs): a value passed to a call that is new on
    the head side (one :func:`_settle` leaves unpaired), or a call that still does not name it.
    Paired with a call that now relies on its default, a call that passed mappings has lost them,
    which counts as looser where the function's default is known. A value paired with nothing
    belongs to an added call.
    """
    base_implicit, head_implicit = before.implicit.get(key, Counter()), after.implicit.get(key, Counter())
    lacking = [entry for entry, count in (base_implicit - head_implicit).items() for _ in range(count)]
    replacing: list[tuple[str, object]] = [
        (where, _Implicit(spread))
        for (where, spread), count in (head_implicit - base_implicit).items()
        for _ in range(count)
    ]
    head = after.tolerances.get(key, [])
    for call in dict.fromkeys(where for where, _ in head):
        base = [v for w, v in before.tolerances.get(key, []) if w == call]
        _, _, left = _settle(base, [v for w, v in head if w == call])
        replacing += [(call, value) for value in left]
    callees = [before.callees.get(w, w) for w, _ in lacking], [after.callees.get(w, w) for w, _ in replacing]
    written = [before.written.get(w, w) for w, _ in lacking], [after.written.get(w, w) for w, _ in replacing]
    # A call to the same function as written is paired first; another known tolerance function
    # only with what is left, so a renamed call still pairs but a new call to another one does not
    # take the place of an edited call's own new form.
    pairs = sorted(
        (written[0][i] != written[1][j], -difflib.SequenceMatcher(None, b[0], h[0]).ratio(), i, j)
        for i, b in enumerate(lacking)
        for j, h in enumerate(replacing)
        if callees[0][i] == callees[1][j]
    )
    paired_base: set[int] = set()
    paired_head: set[int] = set()
    for _, _, i, j in pairs:
        if i in paired_base or j in paired_head:
            continue
        paired_base.add(i)
        paired_head.add(j)
        (where, spread), value = lacking[i], replacing[j][1]
        default = before.defaults.get((where, key))
        if spread:
            # Mappings are matched only by the same mappings; dropping them falls back to a known
            # default, which may be looser than what they passed.
            if value != spread and not (value == "" and default is None):
                return True
        elif isinstance(value, _Implicit) and not value:
            continue
        elif default is None or not _not_looser(default, value):
            return True
    return False


def _suppressions(comment: str) -> list[str]:
    """The suppressions a comment holds.

    One per rule code it names (``noqa:e501``, ``type:ignore[arg-type]``), each once however often
    the comment repeats it, or the bare kind when it names none (``noqa``, ``pragma:nocover``).
    """
    found = []
    for match in _SUPPRESSION.finditer(comment):
        kind = re.sub(r"\s+", "", (match["kind"] or match["noqa"] or match[0]).lower())
        rules = dict.fromkeys(rule.strip().lower() for rule in (match["rules"] or "").split(",") if rule.strip())
        codes = dict.fromkeys(code.lower() for code in re.split(r"[\s,]+", match["codes"] or "") if code)
        if rules:
            found += [f"{kind}[{rule}]" for rule in rules]
        elif codes:
            found += [f"{kind}:{code}" for code in codes]
        else:
            found.append(kind)
    return found


def suppression_count(path: Path) -> Counter[str]:
    """The suppressions in a Python file's comments, counted per kind and rule code (see :func:`_suppressions`)."""
    tokens = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8", errors="replace")).readline)
    counts: Counter[str] = Counter()
    try:
        for token in tokens:
            if token.type == tokenize.COMMENT:
                counts.update(_suppressions(token.string))
    except (tokenize.TokenError, SyntaxError):
        return Counter()
    return counts


def _normalise(text: str) -> str:
    for pattern, replacement in _PINS:
        text = pattern.sub(replacement, text)
    return text


def _marker(requirement: str) -> str:
    """The environment marker of a requirement ("" for none), in a form that ignores spelling.

    The marker follows the first ``;``, or for a direct reference (``name @ url``) the first ``;``
    after the URL, which ends at whitespace. It is kept as its tokens separated by single spaces, with
    each quoted value written out as a JSON string: spacing and quote style do not count, while a
    quoted value, and where it ends, does.
    """
    name, at, rest = requirement.partition("@")
    if at and ";" not in name:
        after = [*re.split(r"\s+", rest.strip(), maxsplit=1), ""][1]
        marker = after[1:] if after.startswith(";") else ""
    else:
        marker = requirement.partition(";")[2]
    tokens = re.findall(r"""'[^']*'|"[^"]*"|[\w.]+|[<>=!~]+|\S""", marker)
    return " ".join(json.dumps(token[1:-1]) if token[0] in "'\"" else token for token in tokens)


def _package(requirement: object) -> str | None:
    if not isinstance(requirement, str):
        return None  # an include-group table
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return re.sub(r"[-_.]+", "-", match.group(1)).lower() if match else None


# --- finding items -------------------------------------------------------------------------------


def _compare_function(where: str, before: _Function, after: _Function | None) -> set[str]:
    if after is None:
        if where.rsplit("::", 1)[-1].rsplit(".", 1)[-1].startswith("test"):
            return {f"test-removed: {where}"}
        return {f"assert-removed: {where}"} if before.asserts else set()
    items = set()
    if after.asserts < before.asserts:
        items.add(f"assert-removed: {where}")
    if after.cases < before.cases:
        items.add(f"cases-removed: {where}")
    if after.skips > before.skips:
        items.add(f"skip-added: {where}")
    for key in sorted(before.tolerances.keys() | after.tolerances.keys() | after.implicit.keys()):
        values = before.tolerances.get(key, [])
        # A tolerance that went with a removed assertion is part of that item; the ones that
        # remain must still not be looser.
        if _loosened(
            values,
            after.tolerances.get(key, []),
            removed=after.asserts < before.asserts,
            base_calls=before.calls,
            head_calls=after.calls,
        ) or _gained(before, after, key):
            items.add(f"tolerance-loosened: {where} {key}")
    return items


def _is_test_module(label: str) -> bool:
    """Whether pytest collects tests from the file (its default ``test_*.py`` and ``*_test.py``)."""
    name = Path(label).name
    return name.startswith("test_") or name.endswith("_test.py")


def _collected(name: str, functions: dict[str, _Function]) -> bool:
    """Whether pytest certainly collects *name* as a test or test class.

    That is a ``test*`` function or a ``Test*`` class at the top of the module, or inside ``Test*``
    classes; a function nested in a function is never collected. Each must have no decorator but
    ones that are certainly ``pytest.mark`` ones (a fixture is not collected, whatever its name),
    nothing may rebind or change it after its definition (``test_x = pytest.fixture(test_x)``,
    ``TestA.__init__ = f``, a module that may rebind names at run time), and each class must pass
    _plain_class: pytest skips a class with a constructor of its own or inherited, or a false
    ``__test__``.
    """
    parts = name.split(".")
    for depth, part in enumerate(parts, 1):
        key = ".".join(parts[:depth])
        function = functions[key]
        if not function.marked_only or not function.settled:
            return False
        if function.kind == "class":
            if not part.startswith("Test") or not _plain_class(key, functions, set(), as_base=False):
                return False
        elif not part.startswith("test") or depth < len(parts):
            return False
    return True


def _plain_class(key: str, functions: dict[str, _Function], seen: set[str], *, as_base: bool) -> bool:
    """Whether pytest certainly collects the class *key* as far as its body and bases go.

    pytest does not collect a ``Test*`` class whose ``__init__`` or ``__new__`` is not
    ``object``'s, defined in it or inherited, or whose ``__test__`` is false. So the class may bind
    none of these by ``def`` or by assignment (but for ``__test__ = True``), and a base (*as_base*)
    not ``__init_subclass__`` either, which can set them on the class built on it. Its bases must
    each be ``object``, a unittest ``*TestCase`` (collected
    as unittest's, constructor and all) or a class of the module, defined once, with only
    ``pytest.mark`` decorators, no metaclass and itself plain; any other base may set them.
    """
    if not (_UNCOLLECTED_BY if as_base else _UNCOLLECTED_BY - {"__init_subclass__"}).isdisjoint(functions[key].binds):
        return False
    seen.add(key)
    for meanings in functions[key].bases:
        if meanings == [["object"]] or all(
            meaning is not None and meaning[0] == "unittest" and meaning[-1].endswith("TestCase")
            for meaning in meanings
        ):
            continue
        meaning = meanings[0] if len(meanings) == 1 else None
        if meaning is None or meaning[0] != "<class>":
            return False
        base = ".".join(meaning[1:])
        known = functions.get(base)
        if known is None or not known.marked_only:
            return False
        if base not in seen and not _plain_class(base, functions, seen, as_base=True):
            return False
    return True


def _self_skip(name: str, functions: dict[str, _Function], known: dict[str, _Function], label: str) -> bool:
    """Whether an added *name* lies in a test or test class the pull request adds, in a test module.

    The outermost one it adds is judged, and each class it lies in below that. Such a skip reaches
    only the tests it adds. Anything else it adds (a helper, a fixture, a hook,
    a nested function, a method of an existing test class) can be called by existing tests.
    """
    if not _is_test_module(label):
        return False
    parts = name.split(".")
    depth = next(depth for depth in range(1, len(parts) + 1) if ".".join(parts[:depth]) not in known)
    # Down through the classes it lies in, so a nested class pytest does not collect is judged too.
    while depth < len(parts) and all(functions[".".join(parts[:end])].kind == "class" for end in (depth, depth + 1)):
        depth += 1
    return _collected(".".join(parts[:depth]), functions)


def _added_skips(label: str, scan: _TestScan, known: dict[str, _Function]) -> set[str]:
    """Skips in what the pull request adds that can reach existing tests.

    A test or test class it adds may skip itself, and so may a test module it adds at module level.
    Anything else it adds can skip existing tests: a helper, fixture or hook (in a test module, a
    ``conftest.py`` or a helper module), a function nested in an existing one, a method added to an
    existing test class, and a helper module's or ``conftest.py``'s module level.
    """
    items = set()
    for name, function in scan.functions.items():
        if not function.skips or name in known:
            continue
        if name == "<module>" and _is_test_module(label):
            continue  # a test module it adds, skipping its own tests
        if name != "<module>" and _self_skip(name, scan.functions, known, label):
            continue
        items.add(f"skip-added: {label}::{name}")
    return items


def _changed_hooks(label: str, before: dict[str, _Function], after: dict[str, _Function]) -> set[str]:
    """The pytest hooks added, changed or removed: a hook can deselect, skip or pass existing tests.

    A hook that is already a ``skip-added`` item is not reported twice.
    """
    return {
        f"hook-changed: {label}::{name}"
        for name in {*before, *after}
        if any(f.hook for f in (before.get(name), after.get(name)) if f)
        and (name not in before or name not in after or before[name].tree != after[name].tree)
    }


def _imported_modules(tree: ast.Module, label: str) -> set[str]:
    """Every name an import in *tree*, the file *label*, may load a module by.

    That is each part of its path, each name taken, and for a relative import the packages it is
    relative to (``from . import x`` runs the ``__init__.py`` of the file's own directory).
    """
    names = set()
    folders = PurePosixPath(label).parents
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(part for alias in node.names for part in alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
            names.update(folder.name for folder in folders[: min(node.level, len(folders))])
    return names - {""}


def _conftest_files(root: Path, tests: list[str]) -> dict[str, Path]:
    """The ``conftest.py`` files above the test directories that pytest loads for the tests in them."""
    files = {}
    for name in tests:
        for folder in PurePosixPath(name).parents:
            path = root / folder / "conftest.py"
            if path.is_file():
                files[(folder / "conftest.py").as_posix()] = path
    return files


def _replacement_items(base: Path, head: Path, tests: list[str]) -> set[str]:
    """The test files that may replace pytest.raises or pytest.warns and are new or changed.

    A file counts as changed when its code does, or that of a module under the test directories it
    imports, directly or through others, or of a ``conftest.py`` pytest loads for it: what a
    replacement puts in place, and when it runs, may be set in any of them. A module removed counts
    as changed. A module is matched by its file name (a package by its directory), so two of the
    same name are not told apart: that can only report more. Modules under the source directories
    are not followed: an item must be declared in a pull request that changes no code, which a
    change there could never be.
    """
    head_files = _python_files(head, tests) | _conftest_files(head, tests)
    base_files = _python_files(base, tests) | _conftest_files(base, tests)
    trees = {label: _parse(path, label) for label, path in head_files.items()}
    changed = {
        label
        for label, tree in trees.items()
        if label not in base_files or ast.unparse(tree) != ast.unparse(_parse(base_files[label], label))
    } | (set(base_files) - set(head_files))  # a module removed is changed too
    modules: dict[str, set[str]] = {}
    for label in {*head_files, *base_files}:
        path = PurePosixPath(label)
        modules.setdefault(path.parent.name if path.stem == "__init__" else path.stem, set()).add(label)
    items = set()
    for label in _python_files(head, tests):
        if not replacement_sites(trees[label]):
            continue
        # pytest loads the conftest.py of the file's directory and of each one above it.
        folders = PurePosixPath(label).parents
        reached = {label} | {
            other
            for other in {*head_files, *base_files}  # one removed in the head is changed
            if PurePosixPath(other).name == "conftest.py" and PurePosixPath(other).parent in folders
        }
        queue = list(reached)
        while queue:
            current = queue.pop()
            if current not in trees:
                continue  # removed in the head: changed, with nothing more to follow
            for name in _imported_modules(trees[current], current):
                for module in modules.get(name, set()) - reached:
                    reached.add(module)
                    queue.append(module)
        if reached & changed:
            items.add(f"raises-replaced: {label}")
    return items


def _test_items(base: Path, head: Path, directories: list[str]) -> set[str]:
    items: set[str] = set()
    head_tests = _python_files(head, directories)
    base_tests = _python_files(base, directories)
    # The names any test file passes as ``**name``, on either side, and those it imported: a fixture or
    # helper defined in one file may be passed in another.
    trees = [_parse(path, label) for label, path in [*head_tests.items(), *base_tests.items()]]
    spread = (
        {name for tree in trees for name in spread_names(tree)},
        {name for tree in trees for name in imported_spread_names(tree)},
    )
    for label, base_path in base_tests.items():
        base_scan = scan_tests(base_path, label, spread)
        if label not in head_tests:  # the whole file is gone: name what it held
            for name, before in base_scan.functions.items():
                if name != "<module>":
                    items |= _compare_function(f"{label}::{name}", before, None)
            items |= _changed_hooks(label, base_scan.functions, {})
            continue
        head_scan = scan_tests(head_tests[label], label, spread)
        for name, before in base_scan.functions.items():
            items |= _compare_function(f"{label}::{name}", before, head_scan.functions.get(name))
        items |= _added_skips(label, head_scan, base_scan.functions)
        items |= _changed_hooks(label, base_scan.functions, head_scan.functions)
    for label, head_path in head_tests.items():
        if label not in base_tests:
            head_scan = scan_tests(head_path, label, spread)
            items |= _added_skips(label, head_scan, {})
            items |= _changed_hooks(label, {}, head_scan.functions)
    skipped = {item.removeprefix("skip-added: ") for item in items if item.startswith("skip-added: ")}
    return {item for item in items if item.removeprefix("hook-changed: ") not in skipped}


def _suppression_items(base: Path, head: Path, directories: list[str]) -> set[str]:
    items = set()
    for label, head_path in _python_files(head, directories).items():
        base_path = base / label
        before = suppression_count(base_path) if base_path.is_file() else Counter()
        # Per kind and code: a removed noqa does not pay for an added pragma: no cover, nor a
        # removed noqa: E501 for an added noqa: F401.
        if any(count > before[kind] for kind, count in suppression_count(head_path).items()):
            items.add(f"suppression-added: {label}")
    return items


def _setting_items(base: Path, head: Path, config: dict) -> set[str]:
    items = set()
    base_pyproject, head_pyproject = read_toml(base / "pyproject.toml"), read_toml(head / "pyproject.toml")
    for table in config["settings"]:
        before = _lookup(base_pyproject, table)
        if before is not None and _lookup(head_pyproject, table) != before:
            items.add(f"setting-changed: pyproject.toml [{table}]")
    for pattern in config["files"]:
        for base_path in sorted(base.glob(pattern)):
            label = base_path.relative_to(base).as_posix()
            head_path = head / label
            if not head_path.is_file() or _normalise(head_path.read_text()) != _normalise(base_path.read_text()):
                items.add(f"setting-changed: {label}")
    for table in config["dependencies"]:
        before, after = _lookup(base_pyproject, table), _lookup(head_pyproject, table)
        if not isinstance(before, dict):
            continue
        after = after if isinstance(after, dict) else {}
        for group, requirements in before.items():
            markers_before, markers_after = _markers(requirements), _markers(after.get(group) or [])
            for package, markers in markers_before.items():
                if package not in markers_after:
                    items.add(f"dependency-removed: {group} {package}")
                elif "" not in markers_after[package] and not markers_after[package] >= markers:
                    # Installed in fewer environments: no entry without a marker, and a marker
                    # of the base branch's entries that none of its entries keeps.
                    items.add(f"dependency-narrowed: {group} {package}")
    return items


def _differs(base_path: Path, head_path: Path, label: str) -> bool:
    """Whether a file's code differs between the trees; Python files are compared by syntax tree."""
    if not (base_path.is_file() and head_path.is_file()):
        return True
    if label.endswith(".py"):
        return ast.dump(_parse(base_path, label)) != ast.dump(_parse(head_path, label))
    return base_path.read_bytes() != head_path.read_bytes()


def _local_imports(path: Path, top: Path) -> set[Path]:
    """The modules under *top* that *path* imports, with the packages they are in.

    *top* is the directory of the check script being followed: a script run as
    ``python scripts/check.py`` finds the modules there first on its import path. Importing
    ``a.b`` also runs ``a/__init__.py``, so each package's initializer is included. Only
    ``import`` statements are read: ``importlib``, ``__import__``, ``runpy`` or ``exec`` are not
    followed.
    """
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return set()
    stems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            stems += [top.joinpath(*alias.name.split(".")) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(path.parents):
                continue
            package = path.parents[node.level - 1] if node.level else top
            module = package.joinpath(*(node.module or "").split(".")) if node.module else package
            stems += [module, *(module / alias.name for alias in node.names)]
    # A package shadows a module of the same name: ``import a`` runs a/__init__.py, never a.py.
    candidates = {
        stem / "__init__.py" if (stem / "__init__.py").is_file() else stem.with_suffix(".py") for stem in stems
    }
    candidates |= {package / "__init__.py" for stem in stems for package in stem.parents}
    return {p for p in candidates if p.is_file() and p.is_relative_to(top)}


def _checker_items(base: Path, head: Path, patterns: list[str]) -> set[str]:
    """Check scripts of the base branch, and the modules beside them they import, that changed or are gone."""
    seen: set[Path] = set()
    for pattern in patterns:
        for checker in base.glob(pattern):
            pending = [checker]
            while pending:
                path = pending.pop()
                if path not in seen and path.suffix == ".py":
                    pending.extend(_local_imports(path, checker.parent))
                seen.add(path)
    items = set()
    for base_path in seen:
        label = base_path.relative_to(base).as_posix()
        if base_path.is_file() and _differs(base_path, head / label, label):
            items.add(f"checker-changed: {label}")
    return items


def _markers(requirements: object) -> dict[str, set[str]]:
    """Per package of a dependency group, the environment markers of its entries."""
    markers: dict[str, set[str]] = {}
    for requirement in requirements if isinstance(requirements, list) else []:
        package = _package(requirement)
        if package is not None:
            markers.setdefault(package, set()).add(_marker(requirement))
    return markers


def coverage_baseline(pyproject: dict) -> str | None:
    """The coverage baseline the base branch's ``[tool.coverage-ratchet]`` names, if any."""
    path = _lookup(pyproject, "tool.coverage-ratchet.baseline")
    return path if isinstance(path, str) and path else None


def _read_baseline(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise UsageError(f"{path.name} is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(document, dict) or not all(isinstance(entry, dict) for entry in document.values()):
        raise UsageError(f"{path.name} must map each source file to its coverage")
    return document


def _coverage_items(base: Path, head: Path, baseline: str | None) -> set[str]:
    if baseline is None:
        return set()
    before, after = _read_baseline(base / baseline), _read_baseline(head / baseline)
    items = set()
    removed = []
    for name, entry in before.items():
        now = after.get(name)
        if now is None:
            if (head / name).exists():
                items.add(f"coverage-lowered: {name}")
            else:
                removed.append(name)
        elif any(_lowered(value, now.get(kind)) for kind, value in entry.items()):
            items.add(f"coverage-lowered: {name}")
    added = [name for name in after if name not in before and _inside(head, name) is not None]
    for old, new in _renames(base, head, removed, added):
        if any(_lowered(value, after[new].get(kind)) for kind, value in before[old].items()):
            items.add(f"coverage-lowered: {old} -> {new}")
    return items


#: The share of distinct lines a removed file and an added one must have in common to count as a rename.
_RENAME_SIMILARITY = 0.5


def _renames(base: Path, head: Path, removed: list[str], added: list[str]) -> list[tuple[str, str]]:
    """The removed files of *base* paired with the added files of *head* they were renamed to.

    A pair counts when at least half the distinct non-blank lines of the file with more of them
    appear in the other, in any order. A line repeated through both files, such as ``pass``, counts
    once, so shared boilerplate cannot pair two files that share little else. Each file is paired at
    most once, the most similar pairs first (a tie goes to the names that sort first). Only files
    inside their checkout are read: a name in a baseline may not lead out of it.
    """
    old = {name: lines for name in removed if (lines := _lines(base, name)) is not None}
    new = {name: lines for name in added if (lines := _lines(head, name)) is not None}
    scored = []
    for before, a in old.items():
        for after, b in new.items():
            larger = max(len(a), len(b))
            similarity = len(a & b) / larger if larger else 1.0
            if similarity >= _RENAME_SIMILARITY:
                scored.append((-similarity, before, after))
    pairs, used = [], set()
    for _, before, after in sorted(scored):
        if before not in used and after not in used:
            used |= {before, after}
            pairs.append((before, after))
    return pairs


def _inside(root: Path, name: str) -> Path | None:
    """The file *name* in *root*, or None if it is not a file inside *root* (or cannot be a path)."""
    path = root / name
    try:
        return path if path.resolve().is_relative_to(root.resolve()) and path.is_file() else None
    except (OSError, ValueError):
        return None


def _lines(root: Path, name: str) -> frozenset[str] | None:
    """The distinct non-blank lines of the file *name* in *root*, stripped; None if it is not a file inside *root*."""
    path = _inside(root, name)
    if path is None:
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return frozenset(line.strip() for line in text.splitlines() if line.strip())


def _lowered(before: object, after: object) -> bool:
    """Whether a baseline value fell, compared in hundredths of a per cent as the ratchet compares it.

    Anything that is not a finite number on the code-under-test side counts as lowered unless it is
    unchanged.
    """
    numbers = all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        for value in (before, after)
    )
    if not numbers:
        return repr(after) != repr(before)
    return round(float(after) * 100) < round(float(before) * 100)  # type: ignore[arg-type]


def find_items(base: Path, head: Path, config: dict) -> list[str]:
    """Every way the code under test weakens the checks of the base branch, as sorted item strings."""
    items = _test_items(base, head, config["tests"])
    items |= _replacement_items(base, head, config["tests"])
    items |= _suppression_items(base, head, config["src"])
    items |= _setting_items(base, head, config)
    items |= _checker_items(base, head, config["checkers"])
    items |= _coverage_items(base, head, config["coverage-baseline"])
    return sorted(items)


def code_changes(base: Path, head: Path, directories: list[str]) -> list[str]:
    """Files under *directories* whose code differs; Python files are compared by syntax tree."""
    labels: set[str] = set()
    for root in (base, head):
        for name in directories:
            for path in (root / name).rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    labels.add(path.relative_to(root).as_posix())
    return [label for label in sorted(labels) if _differs(base / label, head / label, label)]


# --- the record and the verdict ------------------------------------------------------------------


def read_record(path: Path) -> list[dict[str, str]]:
    """The entries of a spec-change record, validated: each has a non-empty ``item`` and ``reason``."""
    entries = read_toml(path).get("change", [])
    if not isinstance(entries, list):
        raise UsageError(f"{path.name}: 'change' must be an array of tables ([[change]])")
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or set(entry) != {"item", "reason"}:
            raise UsageError(f"{path.name}: change {number} must have exactly the keys 'item' and 'reason'")
        if not all(isinstance(entry[key], str) and entry[key].strip() for key in ("item", "reason")):
            raise UsageError(f"{path.name}: change {number} needs a non-empty item and reason")
    return entries


def judge(items: list[str], changed_code: list[str], base_record: list[dict], head_record: list[dict]) -> list[str]:
    """Problems with a pull request, given its items, its code changes and both records."""
    if head_record[: len(base_record)] != base_record:
        return ["the spec-change record may only gain entries: those on the base branch must stay as they are"]
    declared = [entry["item"] for entry in head_record[len(base_record) :]]
    problems = []
    repeated = sorted(item for item, count in Counter(declared).items() if count > 1)
    if repeated:
        problems.append(f"declared more than once: {', '.join(repeated)}")
    undeclared = sorted(set(items) - set(declared))
    if undeclared:
        problems.append("weakens the checks without declaring it in the spec-change record: " + "; ".join(undeclared))
    absent = sorted(set(declared) - set(items))
    if absent:
        problems.append("declared in the spec-change record but not in this change: " + "; ".join(absent))
    if (items or declared) and changed_code:
        problems.append(
            "a change that weakens the checks must not also change code; split it into two pull requests "
            f"(code changed: {', '.join(changed_code)})"
        )
    return problems


def refuse_outside_links(root: Path, config: dict) -> None:
    """Raise :class:`UsageError` if a path the check reads under *root* is a link to outside it.

    The paths read are the source and test directories, ``pyproject.toml``, the record, the
    watched files and the check scripts with everything in their directories; anything else in the
    checkout (a virtual environment, say) is not looked at.
    """
    top = root.resolve()
    paths = [root / "pyproject.toml", root / config["record"]]
    if config["coverage-baseline"]:
        paths.append(root / config["coverage-baseline"])
    for pattern in config["files"]:
        paths += sorted(root.glob(pattern))
    for pattern in config["checkers"]:
        for checker in sorted(root.glob(pattern)):
            paths.append(checker)
            # Every entry beside it, links to directories included (os.walk lists but does not enter them).
            for parent, names, files in os.walk(checker.parent):
                paths += [Path(parent, entry) for entry in (*names, *files)]
    for name in config["tests"]:
        # The conftest.py files above a test directory, which raises-replaced reads.
        paths += [root / folder / "conftest.py" for folder in PurePosixPath(name).parents]
    for name in (*config["src"], *config["tests"]):
        directory = root / name
        paths.append(directory)
        if directory.is_dir() and not directory.is_symlink():
            for parent, names, files in os.walk(directory):
                paths += [Path(parent, entry) for entry in (*names, *files)]
    for path in paths:
        parts = path.relative_to(root).parts
        for depth in range(1, len(parts) + 1):
            step = root.joinpath(*parts[:depth])
            if step.is_symlink() and not step.resolve().is_relative_to(top):
                raise UsageError(f"{step.relative_to(root).as_posix()} is a link to outside the checkout")


def run(base: Path, head: Path) -> int:
    """Compare *head* with *base* and print the verdict. Returns an exit status."""
    config = load_config(read_toml(base / "pyproject.toml"))
    refuse_outside_links(head, config)
    items = find_items(base, head, config)
    changed = code_changes(base, head, config["src"])
    record = config["record"]
    problems = judge(items, changed, read_record(base / record), read_record(head / record))
    for item in items:
        print(f"item: {item}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"{len(items)} item(s), each declared in {record}" if items else "no weakening of the checks found")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="checkout of the base branch")
    parser.add_argument("--head", type=Path, required=True, help="checkout of the code under test")
    args = parser.parse_args(argv)
    try:
        return run(args.base.resolve(), args.head.resolve())
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
