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
from typing import Optional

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


#: Every module using the documented run-named prefixes is a per-run file,
#: whatever spelling follows the prefix (a date is no longer required: a new
#: ``test_fix_bugs_verified_new.py`` must not bypass the frozen-history guard).
#: ``test_fix_bugs_regressions.py`` is the topic home for new regression cases
#: and is deliberately not run-named.
_RUN_NAME = re.compile(r"^test_(?:fix_bugs_verified|agent_common_fix_bugs)_")


def is_run_named(path: Path) -> bool:
    """Whether a file uses the documented per-run regression module prefix."""
    return bool(_RUN_NAME.match(path.name))


#: Run/scratch roots whose copied test files are never part of the maintained
#: suite (the same names conftest.py prunes from pytest collection).  They are
#: excluded only at the repository/scan root, not when a directory happens to
#: be named ``tmp``/``results``/``logs`` deeper in the tree (a new module under
#: ``tests/tmp/`` is collected by the suite and must stay visible here).
_RUN_ROOTS = frozenset({"debug_runs", "tmp", ".tmp", "results", "logs"})
_ALWAYS_SKIP_DIRS = frozenset({".git", "__pycache__"})


def _excluded_roots(directory: Path) -> tuple:
    directory = Path(directory)
    base = directory.parent if directory.name == "tests" else directory
    return tuple((base / name).resolve() for name in _RUN_ROOTS)


def _test_modules(directory: Path) -> list:
    """Every ``test_*.py`` below ``directory``, excluding run/scratch trees."""
    directory = Path(directory)
    excluded = _excluded_roots(directory)
    modules = []
    for path in sorted(directory.rglob("test_*.py")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory)
        if any(part in _ALWAYS_SKIP_DIRS for part in relative.parts[:-1]):
            continue
        resolved = path.resolve()
        if any(root == resolved or root in resolved.parents for root in excluded):
            continue
        modules.append(path)
    return modules


def measure(tests_dir: Optional[Path] = None) -> dict:
    """Count the suite's modules, cases and lines.

    Example: ``measure()["modules"]`` is the number of ``tests/test_*.py``
    modules (recursively below ``tests_dir``).

    Counterexample: a module that fails to parse is counted as a module but its
    cases are not guessed; the count only reflects valid Python.
    """
    tests_dir = TESTS if tests_dir is None else Path(tests_dir)
    modules = _test_modules(tests_dir)
    cases = 0
    lines = 0
    for path in modules:
        text = _readable_text(path)
        if text is None:
            continue
        lines += len(text.splitlines())
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        cases += _test_case_count(tree)
    return {"modules": len(modules), "cases": cases, "lines": lines}


def _test_case_count(tree: ast.AST) -> int:
    """Count module-level and class-body ``test_*`` functions (sync and async).

    Nested helper functions named ``test_*`` are not collected by unittest and
    were over-counted; async test methods were under-counted because only
    ``ast.FunctionDef`` was inspected.
    """
    count = 0
    body = getattr(tree, "body", ())
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                count += 1
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("test_"):
                        count += 1
    return count


def _readable_text(path: Path) -> Optional[str]:
    """Read a module as UTF-8, or return ``None`` for an unreadable/binary file.

    Returning ``None`` keeps :func:`measure` from crashing on a malformed
    module; :func:`unreadable_modules` reports it as a checker FAIL.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def unreadable_modules(tests_dir: Optional[Path] = None) -> list:
    """Test modules that could not be read as UTF-8 text."""
    tests_dir = Path(TESTS if tests_dir is None else tests_dir)
    unreadable = []
    for path in _test_modules(tests_dir):
        if _readable_text(path) is None:
            unreadable.append(path.relative_to(tests_dir).as_posix())
    return unreadable


def unexpected_run_modules(tests_dir: Optional[Path] = None) -> list:
    """The run-named modules below ``tests_dir`` outside the frozen history.

    Nested modules are reported as paths relative to ``tests_dir`` so a new
    ``tests/sub/test_fix_bugs_verified_20270101.py`` cannot hide from the guard.
    """
    tests_dir = Path(TESTS if tests_dir is None else tests_dir)
    unexpected = []
    for path in _test_modules(tests_dir):
        if not is_run_named(path):
            continue
        relative = path.relative_to(tests_dir).as_posix()
        if relative not in HISTORICAL_RUN_MODULES:
            unexpected.append(relative)
    return unexpected


def root_level_tests(root: Optional[Path] = None) -> list:
    """Test modules anywhere outside ``tests/`` (the suite lives in ``tests/``)."""
    root = Path(ROOT if root is None else root)
    stray = []
    for path in _test_modules(root):
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] == "tests":
            continue
        stray.append(relative.as_posix())
    return stray


def main() -> int:
    stats = measure(TESTS)
    print(
        "OK suite: %d module(s), %d case(s), %d line(s)"
        % (stats["modules"], stats["cases"], stats["lines"])
    )
    unexpected = unexpected_run_modules(TESTS)
    if unexpected:
        print(
            "FAIL new run-named test module(s): %s -- add the case to the topic "
            "module that owns it" % ", ".join(unexpected)
        )
    stray = root_level_tests(ROOT)
    if stray:
        print(
            "FAIL test module(s) outside tests/: %s" % ", ".join(stray)
        )
    unreadable = unreadable_modules(TESTS)
    if unreadable:
        print(
            "FAIL unreadable test module(s): %s -- a malformed or non-UTF8 "
            "module must be fixed or removed" % ", ".join(unreadable)
        )
    return 1 if (unexpected or stray or unreadable) else 0


if __name__ == "__main__":
    sys.exit(main())
