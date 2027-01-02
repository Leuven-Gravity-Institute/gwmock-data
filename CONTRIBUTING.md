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
    pre-commit hook:

    ```shell
    python -I scripts/type_check.py
    ```

    CI runs it on Linux with Python 3.13, for every pull request. It needs PyCBC installed, or the
    types that come from it go unchecked, so the script gives it an environment of its own with
    Python 3.13, whichever Python you use. On Windows, where PyCBC cannot be installed, the script
    and the hook skip the check and say so. If PyCBC does not install on your machine for another
    reason, skip the hook with `SKIP=pyright git commit ...` and leave the check to CI.

    The files listed under `strict` in `[tool.pyright]` (`pyproject.toml`) are checked in strict
    mode; add new files to that list.

    A pre-commit hook also looks in `src` for three numerical mistakes that Ruff does not know:
    `allclose` or `isclose` without `atol`, `==` or `!=` on a time or a sample position, and a
    validator that raises on `any` or `all` of an array and never looks at its size:

    ```shell
    python -I scripts/numerical_lint.py src
    ```

    If a line it reports is right as it stands, add it to `[[tool.numerical-lint.allow]]`
    (`pyproject.toml`) with the reason. That relaxes a check, so it goes in a pull request of its own
    (see below), before the one with the code. When such a line moves or changes, add the new entry
    first, then change the code, then remove the old entry; the script notes entries that match
    nothing.

    Explanations go in docstrings or in `docs/`, where readers find them and where they describe what
    the code does. Code comments go out of date unnoticed, so please avoid new ones. CI and a
    pre-commit hook report each comment that a change adds to or edits in a Python file, with
    [uncomment](https://github.com/Goldziher/uncomment) and the settings in `.uncomment.toml`:

    ```shell
    git fetch https://github.com/Leuven-Gravity-Institute/gwmock-data.git main
    git ls-files -z '*.py' | xargs -0 uv run uncomment --check --changed-lines --base FETCH_HEAD
    ```

    The first line fetches the project's own `main`, because the `main` of your fork can be older.

    Comments on lines that you do not touch are not reported, and neither are instructions to tools,
    such as `# noqa`, or `#:` lines, which document an attribute. Type comments such as
    `# type: list[int]` are reported: write an annotation instead. A comment that you move is reported
    when Git shows its line as changed: if you move code together with its comment, turn the comment
    into a docstring or remove it where you can. Before you keep a comment, try a clearer name, a
    smaller function or a docstring. If the code still cannot be understood without it, mark it with
    `~keep`:

    ```python
    frames = frames[::-1]  # ~keep The library returns them newest first, against its own documentation.
    ```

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

    A pull request is also judged by [suiteguard](https://github.com/isaac-cf-wong/suiteguard),
    with the rules and the tests as they are on `main` (`.github/workflows/suiteguard.yml`; settings
    under `[tool.suiteguard]` in `pyproject.toml`). It has three checks:

    - **suiteguard (base-tests)** runs `main`'s copy of `tests/` against the pull request's code,
      plus any test files the pull request adds. Every test that passes on `main` must also pass
      against the pull request; being skipped or not running at all counts as a failure. Editing or
      deleting a test in the pull request therefore does not change the tests that judge it, and a
      `conftest.py` added by the pull request is not used.
    - **suiteguard (coverage)** runs the pull request's own tests and compares each source file's
      line and branch coverage with its entry in `tests/coverage_baseline.json`. The coverage must
      equal the entry: a file whose coverage fell fails, and a file whose coverage rose needs its
      entry raised in the same pull request, so that the gain is kept. A new source file needs at
      least 95% line and branch coverage. A run in which any test fails fails the check. When it
      fails, its log shows the baseline it measured.
    - **suiteguard (spec)** compares the pull request with `main` and lists every way it weakens the
      checks: a removed test or assertion, an added skip, a loosened tolerance, a changed checker
      setting, and so on. Each must be declared in the spec-change record (`tests/spec_changes.toml`),
      in a pull request that changes no code.

    To change behaviour that existing tests pin down, use two pull requests:

    1. A pull request that changes no code under `src/` (comments aside): it loosens or removes the
       assertions that pin the old behaviour, and adds one entry per change, with its reason, to
       the spec-change record.
    2. A pull request that changes the code and adds tests for the new behaviour.

    An entry names the item exactly as the check prints it, and entries already on `main` are never
    edited or removed:

    ```toml
    [[change]]
    item = "assert-removed: tests/test_sampling_grid.py::test_split_index_reconstructs_the_time"
    reason = "The split now floors instead of rounding; test_split_index_floors pins the new rule."
    ```

    The reference of the [spec check](https://isaac-cf-wong.com/suiteguard/api/spec_check/) describes
    every kind of item, how changed calls and their tolerances are compared, and what the check
    cannot see.

    You can run the checks locally, with `main` merged into your branch. These commands put a copy of
    `main` and their results in a new temporary directory:

    ```shell
    work=$(mktemp -d)
    git clone --quiet --branch main https://github.com/Leuven-Gravity-Institute/gwmock-data.git "$work/main"
    uvx suiteguard@0.4.0 spec --base "$work/main" --head .
    UV_PYTHON=3.13 uvx suiteguard@0.4.0 base-tests --base "$work/main" --head . --work "$work/base-tests"
    UV_PYTHON=3.13 uvx suiteguard@0.4.0 coverage check --base "$work/main" --head . --work "$work/coverage"
    ```

    To write the coverage baseline for your branch:

    ```shell
    UV_PYTHON=3.13 uvx suiteguard@0.4.0 coverage update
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
