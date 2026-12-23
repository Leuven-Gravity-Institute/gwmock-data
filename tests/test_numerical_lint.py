"""Each numerical lint rule fires on the mistake it is for and stays silent on the ways to avoid it."""

from __future__ import annotations

import operator
from pathlib import Path
from types import SimpleNamespace

import pytest
from numerical_lint import check, main

pytestmark = pytest.mark.unit


def _rules(source: str) -> list[str]:
    return [violation.rule for violation in check("module.py", source)]


class TestTolerance:
    """NUM001: allclose and isclose need atol."""

    @pytest.mark.parametrize(
        "source",
        [
            "np.allclose(a, b)",
            "np.isclose(a, b, rtol=1e-6)",
            "np.isclose(a, b, 1e-6)",
            "jnp.allclose(a, b)",
            "isclose(a, b)",
            "def f():\n    from math import isclose\ndef g(a, b):\n    return np.isclose(a, b)",
            "def f(a, b):\n    return [np.allclose(x, y) for x, y in zip(a, b)]",
        ],
    )
    def test_fires(self, source):
        """The default atol is in force."""
        assert _rules(source) == ["NUM001"]

    @pytest.mark.parametrize(
        "source",
        [
            "np.allclose(a, b, atol=0.0)",
            "np.isclose(a, b, 1e-6, 0.0)",
            "np.allclose(a, b, **tolerances)",
            "np.allclose(*arguments)",
            "math.isclose(a, b)",  # its abs_tol is 0 by default
            "np.testing.assert_allclose(a, b)",  # so is its atol
        ],
    )
    def test_is_silent(self, source):
        """The absolute tolerance is given, may be given, or is zero by default."""
        assert _rules(source) == []


class TestExactComparison:
    """NUM002: times and sample positions are not compared exactly."""

    @pytest.mark.parametrize(
        "source",
        [
            "a.t0 == b.t0",
            "a.t0 != b",
            "limit == series.start_time",
            "start_time.value == 0",
            "gps_times[0] == epoch",
            "t0 + n * dt == t1",
            "float(end_time) == x",
            "abs(-frac) == 0.0",
            "offset_samples == expected",
            "0 < n == offset * rate",
            "class A:\n    def f(self):\n        return self._epoch != 1.4e9",
        ],
    )
    def test_fires(self, source):
        """One side is a time or a position by its name."""
        assert _rules(source) == ["NUM002"]

    @pytest.mark.parametrize(
        "source",
        [
            "a.t0 <= b.t0",
            "abs(a.t0 - b.t0) <= tolerance",
            "offset % 2 == 0",
            "offset == 0",  # an index
            "offset == -1",
            "times.size == 0",
            "times.dtype != np.float64",
            "n_samples == other.n_samples",
            "len(times) == 3",
            "runtime == 1",
            "sample_rate == other.sample_rate",
            "t0 is None",
        ],
    )
    def test_is_silent(self, source):
        """The comparison has a tolerance, or is not of a time or a position."""
        assert _rules(source) == []


class TestEmptyInput:
    """NUM003: a validator that reduces over an array says what empty input does."""

    @pytest.mark.parametrize(
        "source",
        [
            "def f(x):\n    if np.any(x < 0):\n        raise ValueError",
            "def f(x):\n    if not np.all(x > 0):\n        raise ValueError",
            "def f(x):\n    if ~np.all(x > 0):\n        raise ValueError",
            "def f(x):\n    if not (ok and np.all(x > 0)):\n        raise ValueError",
            "def f(x):\n    if (x < 0).any() or strict:\n        raise ValueError",
            "def f(x):\n    def g():\n        return x.size\n    if np.any(x < 0):\n        raise ValueError",
        ],
    )
    def test_fires(self, source):
        """The function raises on the reduction and never looks at a size."""
        assert _rules(source) == ["NUM003"]

    @pytest.mark.parametrize(
        "source",
        [
            "def f(x):\n    if x.size == 0 or np.any(x < 0):\n        raise ValueError",
            "def f(x):\n    if not len(x):\n        raise ValueError\n    if np.any(x < 0):\n        raise ValueError",
            "def f(x):\n    if np.any(x < 0):\n        return None",
            "def f(x):\n    if np.all(x < 0):\n        raise ValueError",  # raises on empty input
            "def f(x):\n    if not np.any(x):\n        raise ValueError",
            "def f(x):\n    if any(isinstance(y, str) for y in x):\n        raise TypeError",
        ],
    )
    def test_is_silent(self, source):
        """Empty input is handled or raises, nothing is raised, or the reduction is Python's own."""
        assert _rules(source) == []

    _FORMS = (
        "{}",
        "not {}",
        "bool({})",
        "np.logical_not({})",
        "({}) == False",
        "({}) is False",
        "({}) != True",
        "({}) is True",
        "(flag and {})",
        "(flag or {})",
        "(1 if {} else 0)",
    )

    @pytest.mark.parametrize("outer", _FORMS)
    @pytest.mark.parametrize("inner", _FORMS)
    @pytest.mark.parametrize("reduction", ["np.any(x)", "np.all(x)"])
    def test_a_condition_that_lets_empty_input_pass_is_reported(self, outer, inner, reduction):
        """Whatever surrounds the reduction, if the condition can be false for no elements."""
        condition = outer.format(inner.format(reduction))
        numpy = SimpleNamespace(any=any, all=all, logical_not=operator.not_)
        raises = [eval(condition, {"np": numpy, "x": [], "flag": flag}) for flag in (False, True)]  # noqa: S307
        if not all(raises):
            assert set(_rules(f"def f(x, flag):\n    if {condition}:\n        raise ValueError")) == {"NUM003"}


_ENTRY = """
[[tool.numerical-lint.allow]]
rule = "NUM002"
where = "src/a.py::A.f"
code = "self.t0 == other.t0"
reason = "Equality is exact."
"""


class TestCommand:
    """The command judges a directory with the exceptions of pyproject.toml."""

    @pytest.fixture
    def project(self, tmp_path, monkeypatch) -> Path:
        """A project whose one module compares two times, on its third line."""
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_text(
            "class A:\n    def f(self, other):\n        return self.t0 == other.t0\n"
        )
        (tmp_path / "pyproject.toml").write_text("")
        monkeypatch.chdir(tmp_path)
        return tmp_path

    def test_reports_the_place_the_rule_and_the_fix(self, project, capsys):
        """A violation is one line, and the exit status is 1."""
        assert main(["src"]) == 1
        out = capsys.readouterr().out
        assert out.startswith("src/a.py:3: NUM002 compare times and sample positions with a tolerance")
        assert out.endswith(": self.t0 == other.t0\n")

    def test_an_entry_allows_the_line_it_names(self, project, capsys):
        """An exact entry silences the violation."""
        (project / "pyproject.toml").write_text(_ENTRY)
        assert main(["src"]) == 0
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        ("old", "new"), [("NUM002", "NUM001"), ("A.f", "A.g"), ("src/a.py", "src/b.py"), ("other.t0", "other.t1")]
    )
    def test_an_entry_allows_nothing_else(self, project, capsys, old, new):
        """One that differs in rule, place or code leaves the violation, and is reported itself."""
        (project / "pyproject.toml").write_text(_ENTRY.replace(old, new))
        assert main(["src"]) == 1
        out = capsys.readouterr().out
        assert "src/a.py:3: NUM002" in out
        assert "this allow entry matches nothing" in out

    @pytest.mark.parametrize("reason", ['reason = " "', "", 'reason = "Exact."\nwhy = "?"'])
    def test_an_entry_needs_a_reason_and_no_other_key(self, project, capsys, reason):
        """An incomplete entry is reported and allows nothing."""
        (project / "pyproject.toml").write_text(_ENTRY.replace('reason = "Equality is exact."', reason))
        assert main(["src"]) == 1
        out = capsys.readouterr().out
        assert "an allow entry needs" in out
        assert "src/a.py:3: NUM002" in out

    def test_a_directory_without_python_files_is_an_error(self, project, capsys):
        """A mistyped directory does not pass as clean."""
        assert main(["source"]) == 1
        assert "no Python file" in capsys.readouterr().out
