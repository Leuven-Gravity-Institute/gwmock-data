"""Check the types in ``src`` with pyright; the pyright commit hook runs this.

Pyright needs PyCBC installed, or the types that come from it go unchecked, and PyCBC has no wheel for
every Python the package supports. So the check has an environment of its own, on the oldest of them,
whatever Python the project's environment has. On Windows PyCBC cannot be installed at all, because
lalsuite, which it needs, has no wheel there: the check is skipped, and CI does it.
"""

from __future__ import annotations

import subprocess
import sys

COMMAND = ("uv", "run", "--isolated", "--python", "3.13", "--extra", "pycbc", "pyright")


def main() -> int:
    """Run the check and return its exit code, or 0 where it cannot run."""
    if sys.platform == "win32":
        print("Type check SKIPPED: it needs PyCBC, which cannot be installed on Windows. CI runs it on Linux.")
        return 0
    return subprocess.run(COMMAND, check=False).returncode  # noqa: S603 - a constant command


if __name__ == "__main__":
    sys.exit(main())
