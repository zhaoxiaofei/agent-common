#!/usr/bin/env python3
"""Report the suite's size and refuse a new run-named test module.

The suite used to grow as one append-only ``test_fix_bugs_verified_<run>.py``
file per debugging run: each new case landed in a fresh file, the root filled
with near-identical names, and no single module owned a topic.  The nine modules
below are that history and stay as they are; new cases belong in the topic
module that owns the area (``test_recovery_signal``, ``test_redaction``, ...).

The metric is printed rather than stored: ``N modules, M cases, L lines`` gives a
number to watch without adding a state file that itself would drift.

    python3 check_test_growth.py

Counterexample: a *new* ``tests/test_fix_bugs_*.py`` (or one at the repo root)
fails the check; adding a case to an existing module never does.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"

#: The run-named modules that already exist.  This list is frozen: a new run
#: must add its cases to a topic module instead of appending a file.
HISTORICAL_RUN_MODULES = frozenset(
    {
        "test_fix_bugs_verified_20261124.py",
        "test_fix_bugs_verified_20261124_run135600.py",
        "test_fix_bugs_verified_20261124_run192020.py",
        "test_fix_bugs_verified_20261125.py",
        "test_fix_bugs_verified_20261127.py",
        "test_fix_bugs_verified_20261127_run215450.py",
        "test_fix_bugs_verified_20261211_run225450.py",
        "test_fix_bugs_verified_20261212_run155659.py",
        "test_agent_common_fix_bugs_20261124.py",
    }
)


#: A run-named module carries the run's DATE.  ``test_fix_bugs_regressions.py``
#: is the topic home for new regression cases and is deliberately not run-named.
_RUN_NAME = re.compile(r"^test_(?:fix_bugs_verified|agent_common_fix_bugs)_\d{8}")


def is_run_named(path: Path) -> bool:
    """Whether a file is a per-run regression file (``..._<yyyymmdd>...``)."""
    return bool(_RUN_NAME.match(path.name))


def measure(tests_dir: Path = TESTS) -> dict:
    """Count the suite's modules, cases and lines.

    Example: ``measure()["modules"]`` is the number of ``tests/test_*.py``.

    Counterexample: a module that fails to parse is counted as a module but its
    cases are not guessed; the count only reflects valid Python.
    """
    modules = sorted(p for p in tests_dir.glob("test_*.py") if p.is_file())
    cases = 0
    lines = 0
    for path in modules:
        lines += len(path.read_text(encoding="utf-8").splitlines())
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        cases += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        )
    return {"modules": len(modules), "cases": cases, "lines": lines}


def unexpected_run_modules(tests_dir: Path = TESTS) -> list:
    """The run-named modules that are not part of the frozen history."""
    return [
        p.name
        for p in sorted(tests_dir.glob("test_*.py"))
        if is_run_named(p) and p.name not in HISTORICAL_RUN_MODULES
    ]


def root_level_tests(root: Path = ROOT) -> list:
    """Test modules at the repo root; the suite lives in ``tests/``."""
    return [p.name for p in sorted(root.glob("test_*.py")) if p.is_file()]


def main() -> int:
    stats = measure()
    print(
        "OK suite: %d module(s), %d case(s), %d line(s)"
        % (stats["modules"], stats["cases"], stats["lines"])
    )
    unexpected = unexpected_run_modules()
    if unexpected:
        print(
            "FAIL new run-named test module(s): %s -- add the case to the topic "
            "module that owns it" % ", ".join(unexpected)
        )
    stray = root_level_tests()
    if stray:
        print(
            "FAIL test module(s) outside tests/: %s" % ", ".join(stray)
        )
    return 1 if (unexpected or stray) else 0


if __name__ == "__main__":
    sys.exit(main())
