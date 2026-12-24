"""Report numerical mistakes that a general linter does not know.

Usage: ``python -I scripts/numerical_lint.py DIRECTORY...``, from the directory of ``pyproject.toml``.
Without ``-I`` a file beside this one could replace a module of the standard library.

NUM001: ``allclose`` or ``isclose`` without ``atol``. The default, 1e-8, is larger than any
    gravitational-wave strain, so two unrelated strain arrays compare as close.
NUM002: ``==`` or ``!=`` on a time or a sample position. At GPS times near 1.4e9 s float64 resolves
    about 2.4e-7 s, so two ways to compute the same time can differ in the last bits.
NUM003: a function that raises on ``any`` or ``all`` of an array and never looks at its size. Over no
    elements ``any`` is false and ``all`` is true, so empty input passes ``if any(...): raise``.

A comparison that is right as it stands is listed in ``pyproject.toml``, with the reason:

.. code-block:: toml

    [[tool.numerical-lint.allow]]
    rule = "NUM002"
    where = "src/package/module.py::Class.method"
    code = "self.t0 != other.t0"
    reason = "..."

An entry covers every occurrence of its code in that function. One that matches nothing is only noted: a
pull request that changes this list may not change code, so an entry is added before the code that needs
it and removed after the code is gone. Until then it still applies if the same code comes back.

The rules read names and syntax, not types, and do not follow a value from one statement to the next:

- NUM001 misses a function imported under another name. It knows Python's own ``isclose``, whose absolute
  tolerance is zero by default, only as ``math.isclose``, and reports it under any other name.
- NUM002 knows a time or a position by the last word of its name (``start_time``, ``t0``, ``frac``), so it
  misses one called ``x`` or ``startTime``, a key (``row["t0"]``) and most calls (``max(times)``). It
  takes a position for an index only beside an integer literal, so it reports ``offset == n - 1``.
- NUM003 sees ``np.any(x)`` or ``x.any()`` written in the condition of an ``if`` whose own body raises: not
  one stored in a variable first, one in an ``assert``, or a ``raise`` in an ``else`` or a nested block. It
  also misses Python's own ``any(x)`` and ``all(x)``, which are mostly for other things than arrays, and a
  function imported under its own name (``from numpy import any``) or fetched by ``getattr``. It accepts any
  use of ``size`` or ``len`` in the function, whichever array it is for. It does not work out what a
  condition is for no elements, so of those that raise then it knows only ``if np.all(...)`` and
  ``if not np.any(...)``, and reports the others.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

MESSAGES = {
    "NUM001": "pass atol: the default 1e-8 exceeds any strain (atol=0.0 for a purely relative comparison)",
    "NUM002": "compare times and sample positions with a tolerance from their float64 resolution, not exactly",
    "NUM003": "reject or handle empty input: any() and all() let an array without elements pass",
}

#: Last words of a name that make it a time or a sample position.
_TIMES = {"t0", "time", "times", "epoch", "epochs"}
_POSITIONS = {"offset", "offsets", "position", "positions", "frac", "fraction", "fractions"}
#: Words that only say the unit or the form of what comes before them.
_SUFFIXES = {"value", "values", "gps", "s", "sec", "seconds", "sample", "samples", "array"}
#: Calls that return their first argument, or its magnitude, in another form.
_WRAPPERS = {"float", "float64", "abs", "asarray", "array", "atleast_1d"}
_ATOL_POSITION = 3  # allclose(a, b, rtol, atol)

Function = ast.FunctionDef | ast.AsyncFunctionDef


class Violation(NamedTuple):
    """One place that breaks a rule."""

    path: str
    line: int
    rule: str
    where: str
    code: str


def _last_name(node: ast.AST) -> str:
    """Return the last name of a dotted expression, or an empty string."""
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _kind(node: ast.AST) -> str:
    """Return ``"time"`` or ``"position"`` if the expression is one by its name, else an empty string."""
    if isinstance(node, ast.Subscript | ast.Starred):
        return _kind(node.value)
    if isinstance(node, ast.UnaryOp):
        return _kind(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        kinds = {_kind(node.left), _kind(node.right)}
        return "time" if "time" in kinds else max(kinds)
    if isinstance(node, ast.Call):
        return _kind(node.args[0]) if node.args and _last_name(node.func) in _WRAPPERS else ""
    words = _last_name(node).lower().strip("_").split("_")
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    if isinstance(node, ast.Attribute) and len(words) == 1 and words[0] in _SUFFIXES:  # t0.value
        return _kind(node.value)
    return "time" if words[-1] in _TIMES else "position" if words[-1] in _POSITIONS else ""


def _is_int(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp):  # -1
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


def _compares_exactly(node: ast.AST) -> bool:
    """Whether the node is ``==`` or ``!=`` on a time or a position (an int literal makes it an index)."""
    if not isinstance(node, ast.Compare):
        return False
    operands = [node.left, *node.comparators]
    for operator, left, right in zip(node.ops, operands, operands[1:], strict=False):
        kinds = {_kind(left), _kind(right)}
        if isinstance(operator, ast.Eq | ast.NotEq) and (
            "time" in kinds or ("position" in kinds and not (_is_int(left) or _is_int(right)))
        ):
            return True
    return False


def _lacks_atol(node: ast.AST) -> bool:
    """Whether the node calls ``allclose`` or ``isclose``, other than ``math.isclose``, without ``atol``."""
    return (
        isinstance(node, ast.Call)
        and _last_name(node.func) in {"allclose", "isclose"}
        and ast.unparse(node.func) != "math.isclose"
        and len(node.args) <= _ATOL_POSITION
        and not any(isinstance(argument, ast.Starred) for argument in node.args)
        and not any(keyword.arg in {"atol", None} for keyword in node.keywords)
    )


def _own_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Yield the nodes under *root*, but none inside a function or class defined there."""
    for child in ast.iter_child_nodes(root):
        yield child
        if not isinstance(child, Function | ast.ClassDef):
            yield from _own_nodes(child)


def _passing_empty(test: ast.expr) -> Iterator[ast.AST]:
    """Yield each ``any``/``all`` of an array in a condition; the built-ins are not arrays'.

    Left out is the one that alone makes the condition true for no elements: ``if all(...)``, or
    ``if not any(...)``.
    """
    reductions = [
        node
        for node in ast.walk(test)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"any", "all"}
    ]
    negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
    whole = test.operand if negated else test
    for call in reductions:
        if call is not whole or call.func.attr == ("all" if negated else "any"):
            yield call


def _unguarded(nodes: list[ast.AST]) -> Iterator[ast.AST]:
    """Yield each ``any``/``all`` that decides a ``raise``, unless the function looks at a size."""
    if any(
        (isinstance(node, ast.Attribute) and node.attr == "size")
        or (isinstance(node, ast.Call) and _last_name(node.func) == "len")
        for node in nodes
    ):
        return
    for node in nodes:
        if isinstance(node, ast.If) and any(isinstance(statement, ast.Raise) for statement in node.body):
            yield from _passing_empty(node.test)


def _scopes(root: ast.AST, name: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Yield the module, each class and each function, with its dotted name."""
    yield name or "<module>", root
    for node in _own_nodes(root):
        if isinstance(node, Function | ast.ClassDef):
            yield from _scopes(node, f"{name}.{node.name}".lstrip("."))


def check(path: str, source: str) -> list[Violation]:
    """Return the violations in one file, in the order of their lines."""
    found = []
    for name, scope in _scopes(ast.parse(source, path)):
        nodes = list(_own_nodes(scope))
        hits = [("NUM001", node) for node in nodes if _lacks_atol(node)]
        hits += [("NUM002", node) for node in nodes if _compares_exactly(node)]
        hits += [("NUM003", node) for node in _unguarded(nodes)]
        found += [Violation(path, node.lineno, rule, f"{path}::{name}", ast.unparse(node)) for rule, node in hits]
    return sorted(found)


def main(directories: list[str]) -> int:
    """Check every Python file under the directories and print what is wrong; return the exit status."""
    tool = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8")).get("tool", {})
    problems, allowed = [], set()
    for entry in tool.get("numerical-lint", {}).get("allow", []):
        if set(entry) == {"rule", "where", "code", "reason"} and entry["reason"].strip():
            allowed.add((entry["rule"], entry["where"], entry["code"]))
        else:
            problems.append(f"pyproject.toml: an allow entry needs rule, where, code and a reason, no more: {entry}")
    if not directories:
        problems.append("no directory given: name at least one, such as src")
    files = []
    for directory in directories:
        if not directory:  # Path("") is the working directory
            problems.append("an empty directory name was given: is a variable unset?")
            continue
        found = sorted(Path(directory).rglob("*.py"))
        files += found
        if not found:
            problems.append(f"no Python file under {directory}")
    violations = [hit for file in files for hit in check(file.as_posix(), file.read_text(encoding="utf-8"))]
    for path, line, rule, where, code in violations:
        if (rule, where, code) not in allowed:
            problems.append(f"{path}:{line}: {rule} {MESSAGES[rule]}: {code}")
    for rule, where, code in sorted(allowed - {(found.rule, found.where, found.code) for found in violations}):
        print(f"note: pyproject.toml: this allow entry matches nothing: {rule} {where}: {code}")
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
