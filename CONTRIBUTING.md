# Contributing to gwmock-data

🎉 Thank you for your interest in contributing to `gwmock-data`! Your ideas,
fixes, and improvements are welcome and appreciated.

Whether you’re fixing a typo, reporting a bug, suggesting a feature, or
submitting a pull request—this guide will help you get started.

## How to Contribute

<!-- prettier-ignore-start -->

1. Open an Issue

    - Have a question, bug report, or feature suggestion?
    [Open an issue](https://github.com/Leuven-Gravity-Institute/gwmock-data/issues/new/choose)
    and describe your idea clearly.
    - Check for existing issues before opening a new one.

2. Fork and Clone the Repository

    ```shell
    git clone git@github.com:<username>/gwmock-data.git
    cd gwmock-data
    ```

3. Set Up Your Environment

    We recommend using uv to manage virtual environments for installing `gwmock-data`.
    If you don't have uv installed, you can install it with pip. See the project pages for more details:

    - Install via pip: `pip install --upgrade pip && pip install uv`
    - Project pages: [uv on PyPI](https://pypi.org/project/uv/) | [uv on GitHub](https://github.com/astral-sh/uv)
    - Full documentation and usage guide: [uv docs](https://docs.astral.sh/uv/)

    ```shell
    uv sync --extra dev
    ```

4. Set Up Pre-commit Hooks

    We use **pre-commit** to ensure code quality and consistency. After syncing
    dependencies, run:

    ```shell
    uv run pre-commit install
    ```

    This installs hooks so formatting, linting, and other checks run when you
    commit.

    Pull request titles are validated in GitHub Actions (see
    `.github/workflows/semantic_pull_request.yml`) using the same Conventional
    Commit vocabulary described under [Commit Message Guidelines](#commit-message-guidelines).

    !!!important
        The changelog is auto-generated from commits. Use Conventional Commits
        locally so `git-cliff` can classify changes, and match that style in PR
        titles so CI passes.

5. Create a New Branch

    Give it a meaningful name like fix-typo-in-docs or feature-add-summary-option.

6. Make Changes

    - Write clear, concise, and well-documented code.
    - Follow [PEP 8](https://pep8.org/) style conventions.
    - Add or update unit tests when applicable.
    - **Keep changes atomic and focused**: one type of change per commit
      (e.g., do not mix refactoring with feature addition).

7. Run Tests

    Ensure that all tests pass before opening a pull request:

    ```shell
    uv run pytest
    ```

    Types are checked with [pyright](https://microsoft.github.io/pyright/), in CI and by the
    pre-commit hook. It needs PyCBC installed, or the types that come from it go unchecked:

    ```shell
    uv run --extra pycbc pyright
    ```

    The files listed under `strict` in `[tool.pyright]` (`pyproject.toml`) are checked in strict
    mode; add new files to that list.

    Mutation testing checks that the tests actually fail when the code is wrong. It mutates a copy of
    the source under `mutants/` and is much slower than the unit suite, so run it on the code you
    touched rather than the whole package:

    ```shell
    uv run mutmut run                     # whole package
    uv run mutmut results                 # list surviving mutants
    uv run mutmut show <mutant-name>      # diff of one survivor
    uv run mutmut browse                  # interactive results browser

    # `run` also takes mutant-name globs, so a single module can be targeted; names are the
    # dotted module path plus the mutated function, as printed by `mutmut results`.
    uv run mutmut run 'gwmock_data.<module>.*'
    ```

    A surviving mutant is a change to the source that no test noticed. Either add the test that
    catches it, or convince yourself the mutant is equivalent to the original.

    A pull request is also judged by the tests as they are on `main`: the **Base tests** check
    (`scripts/base_tests.py`) runs `main`'s copy of `tests/` against the pull request's code, plus
    any test files the pull request adds, and compares the result with a run of the same tests on
    `main` itself. Every test that passes on `main` must also pass against the pull request; being
    skipped or not running at all counts as a failure. Editing or deleting a test in the pull
    request therefore does not change the tests that judge it, and a `conftest.py` added by the pull
    request is not used. You can run the same check locally, with `main`'s copy of the script and
    the Python version the check uses:

    ```shell
    git clone --quiet --branch main https://github.com/Leuven-Gravity-Institute/gwmock-data.git ../gwmock-data-main
    UV_PYTHON=3.13 uv run --no-project python ../gwmock-data-main/scripts/base_tests.py \
        --base ../gwmock-data-main --head . --work ../base-tests-work
    ```

    The **coverage-ratchet** job of the same check (`scripts/coverage_ratchet.py`) runs the pull
    request's own tests, with `main`'s settings, and compares each source file's line and branch
    coverage with its entry in `tests/coverage_baseline.json`. The coverage must equal the entry:
    a file whose coverage fell fails, and a file whose coverage rose needs its entry raised in the
    same pull request, so that the gain is kept. A new source file needs at least 95% line and
    branch coverage. The tests must pass: a run in which any test fails fails the job, whatever
    its coverage, and `update` will not write a baseline from it. When the job fails, its log
    shows the baseline it measured. To write the baseline for your branch:

    ```shell
    UV_PYTHON=3.13 uv run --no-project python scripts/coverage_ratchet.py update
    ```

    To change behaviour that existing tests pin down, use two pull requests:

    1. A pull request that changes no code under `src/` (comments aside): it loosens or removes the
       assertions that pin the old behaviour, and adds one entry per change, with its reason, to
       the spec-change record (`tests/spec_changes.toml`).
    2. A pull request that changes the code and adds tests for the new behaviour.

    The **Spec changes** check (`scripts/spec_check.py`) enforces the first step. It compares the
    pull request with `main` and lists every way it weakens the checks: a removed or renamed test,
    a removed assertion or parametrized case (or one replaced by an assertion that cannot fail, such
    as `assert True`), an added skip or xfail (in an existing test, or in a helper, fixture or module that
    existing tests can reach), an added, changed or removed pytest hook, a loosened tolerance, an added
    `# noqa`, `# type: ignore`, `# pyright: ignore` or `# pragma: no cover` comment (or a rule code
    added to one), a lowered entry of the coverage baseline (including that of a source file
    renamed or moved, compared with the entry of the file it replaced), a changed checker setting
    (`[tool.pytest]`, `[tool.coverage]`, `[tool.ruff]`, ... in `pyproject.toml`, the pre-commit
    configuration, the workflows; version pins excepted), a changed check script
    (`scripts/spec_check.py`, `scripts/base_tests.py`, `scripts/coverage_ratchet.py`, and the
    modules beside them that their `import` statements load, but not code loaded through
    `importlib`, `__import__`, `runpy` or `exec`; comments and formatting excepted), or a package
    removed from a dependency group or given a narrower environment marker. The check fails if any of these is not declared
    in the record, if the record declares something the pull request does not do, if the pull
    request also changes code, or if it edits or removes an entry already on `main`. An entry names
    the item exactly as the check prints it:

    ```toml
    [[change]]
    item = "assert-removed: tests/test_sampling_grid.py::test_split_index_reconstructs_the_time"
    reason = "The split now floors instead of rounding; test_split_index_floors pins the new rule."
    ```

    A tolerance is compared with the one passed to the same call on `main`. Calls that changed
    are paired up afterwards: each changed call on `main` is scored against each changed call in
    the pull request by how similar their text is, and pairs are taken from the most similar
    down, each call used at most once (a tie goes to the call that comes first). So an edited call
    is not always compared with its own former version. When a pull request removes one assertion
    and rewrites another to look like it, the rewritten call can be paired with the removed one.
    On `main`, in `tests/test_example.py`:

    ```python
    def test_mass_and_spin(model, x, mass, spin):
        assert_allclose(model.mass(x), mass, rtol=1e-2)
        assert_allclose(remnant_spin(x), spin, rtol=1e-8)
    ```

    In the pull request:

    ```python
    def test_mass_and_spin(model, x, mass, spin):
        assert_allclose(model.mass(x)[1], spin, rtol=1e-2)
    ```

    Here the spin comparison went from `rtol=1e-8` to `1e-2`. Its new form resembles the removed
    mass comparison more than its own former version, so the check pairs it with the mass
    comparison, which already had `1e-2`, and reports only
    `assert-removed: tests/test_example.py::test_mass_and_spin`. A raised tolerance is covered
    this way only up to the tolerance of the call it is paired with: at `rtol=1e-1`, the spin
    comparison would also be reported as `tolerance-loosened`. The removed assertion is always
    reported, so the change cannot go unnoticed. The entry's reason should then describe the
    tolerance change as well as the removal (here: "spin is now compared at rtol=1e-2 instead of
    1e-8, because ...").

    A call that passes no tolerance falls back to its function's default, so one that gains a
    tolerance (`np.allclose(x, y)` becoming `np.allclose(x, y, rtol=1e-3)`) is compared with that
    default: `rtol=1e-5` and `atol=1e-8` for numpy's `allclose` and `isclose`, `rtol=1e-7` and
    `atol=0` for `numpy.testing.assert_allclose`, and `rel=1e-6` and `abs=1e-12` for
    `pytest.approx`. Renaming the call among these (`np.allclose(x, y)` becoming
    `np.isclose(x, y, rtol=1e-3).all()`) does not change that. For any other function the check
    does not know the default, so every tolerance it gains is reported. A `**mapping` argument may
    pass any tolerance, so adding, changing or replacing one is reported, and so is dropping one
    from the functions above. A tolerance key added to, raised in or dropped from a mapping that
    reaches a call as `**opts` (bound to a name the same function passes that way, a module-level
    name imported from that module, by name or `*`, and passed that way, or returned by a fixture
    or helper a test passes as `**name` or `**name()`, under its own name or an imported alias) is
    reported too, and so is a computed key. The keys of a mapping that is only data are not
    followed, though a tolerance keyword passed to `dict(...)` is compared like any call's. Declare
    such an item, giving the value it replaces, when it is no looser.

    The check cannot see every route a tolerance takes, so do not rely on it to report these: a
    tolerance passed by position; a mapping bound to an attribute (`self.opts`, `helpers.OPTS`) or
    by unpacking (`opts, other = ...`); a mapping changed in place (`opts["rtol"] = 1e-3`,
    `opts.update(...)`). Two test modules with the same file name in different directories are
    not told apart, which can only report a mapping that is not passed.

    To see the items of your branch before you push, with `main` merged into it:

    ```shell
    UV_PYTHON=3.13 uv run --no-project python ../gwmock-data-main/scripts/spec_check.py \
        --base ../gwmock-data-main --head .
    ```

8. Open a Pull Request

    Clearly describe the motivation and scope of your change. Link it to the relevant issue if applicable.
    The pull request titles should match the [Conventional Commits spec](https://www.conventionalcommits.org/).

<!-- prettier-ignore-end -->

## Commit Message Guidelines

**Why this matters:** Our changelog is automatically generated from commit
messages using git-cliff. Commit messages must follow the Conventional Commits
format and adhere to strict rules.

### Rules

<!-- prettier-ignore-start -->

1. **One type of change per commit**

    - Do not mix different types of changes (e.g., bug fixes, features, refactoring) in a single commit.
    - Example: if you refactor code AND add a feature, make two separate commits.

2. **Descriptive and meaningful messages**

    - Describe _what_ changed and _why_, not just _what_ was edited.
    - Avoid vague messages like "fix bug" or "update code";
      instead use "fix: prevent signal saturation in noise simulation" or "feat: add support for multi-detector frame merging".

3. **Follow Conventional Commits format**

    - All commit messages must follow the [Conventional Commits](https://www.conventionalcommits.org/) standard.
    - Format: `<type>(<scope>): <subject>`
    - Allowed types:
        - build: Changes that affect the build system or external dependencies
        - ci: Changes to our CI configuration files and scripts
        - docs: Documentation only changes
        - feat: A new feature
        - fix: A bug fix
        - perf: A code change that improves performance
        - refactor: A code change that neither fixes a bug nor adds a feature
        - style: Changes that do not affect the meaning of the code (white-space, formatting, missing semi-colons, etc.)
        - test: Adding missing tests or correcting existing tests
    - Example:

        ```text
        feat(signal): add BBH waveform generation for aligned-spin systems

        This commit introduces support for aligned-spin binary black hole
        waveforms using PyCBC, enabling more realistic simulations.
        ```

    - PR titles are checked automatically in the **Lint PR** workflow.

<!-- prettier-ignore-end -->

### Examples

✅ **Good commits:**

```text
feat(parser): add support for YAML configuration files
fix(logger): prevent crash on empty log messages
docs(readme): update installation instructions for clarity
refactor(utils): simplify data processing pipeline
```

❌ **Bad commits:**

```text
fixed stuff
wip: many changes
update code
more fixes (no type/scope)
```

## 💡 Tips

- Be kind and constructive in your communication.
- Keep PRs focused and atomic—smaller changes are easier to review.
- Document new features and update existing docs if needed.
- Tag your PR with relevant labels if you can.

## Licensing

By contributing, you agree that your contributions will be licensed under the
project’s 3-Clause BSD License.

---

Thanks again for being part of the `gwmock-data` community!

---
