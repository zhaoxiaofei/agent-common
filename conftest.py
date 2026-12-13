"""Keep pytest collection out of the RUN directories.

The maintained suite is the top-level ``test_*.py`` set (the README runs it with
``python3 -m unittest discover``, and it is also pytest-compatible).  Every
``debug_runs/<run>/`` tree carries COPIES of those files -- ``target_delta/``,
``repair/scratch/``, per-attempt directories -- and pytest walks them like any
other directory: ``pytest --collect-only .`` collected 438 items from
``debug_runs/`` beside the 44 maintained ones, 28 of which could not even be
imported from that copy's location.  The same pollution reddened a gate in the
sibling ``paper-refine`` repository (its F34), where the per-suite TMPDIR trees
held runtime-bundle copies of the submodule's ``test_*.py``.

No run directory is ever a suite, so none is collected here.  The list is by
NAME, not "every subdirectory", because the top level also holds the
``agent_common`` package (and might later hold a real ``tests/``).
"""
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# Run trees and scratch roots: their contents are copies, never suites.  ``.tmp`` is
# the Makefile's documented scratch fallback, so it must be ignored like ``tmp``.
_RUN_ROOTS = ("debug_runs", "tmp", ".tmp", "results", "logs")

collect_ignore = [name for name in _RUN_ROOTS if (_HERE / name).is_dir()]


def pytest_ignore_collect(collection_path, config):
    """Ignore a run tree even when pytest is pointed at it explicitly.

    ``collect_ignore`` only prunes the walk from the root; ``pytest
    --collect-only debug_runs`` still collected the copied, unimportable tests
    and exited 2.  This hook applies the same rule to an explicit argument.
    """
    try:
        resolved = Path(collection_path).resolve()
    except OSError:
        return False
    for name in _RUN_ROOTS:
        root = (_HERE / name).resolve()
        if resolved == root or root in resolved.parents:
            return True
    return False
