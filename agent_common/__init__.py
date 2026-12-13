"""Shared model runtime, model catalog, retry policy and recovery policy.

The project directory is ``agent-common`` (hyphenated, as Python project
names may be); this import package is ``agent_common`` (underscored, as Python
import names must be).  Consumers put the ``agent-common`` directory on
``sys.path`` and then import ``agent_common.model_runtime``,
``agent_common.recovery`` or ``agent_common.pausetime``.

Identity
--------
A frozen copy of this package is carried inside every run root, so a run must
be able to name the runtime it executed.  ``describe()`` returns the version
and the source commit; consumers record that dict in their run record.  The
resolution order for the commit is: ``AGENT_COMMON_COMMIT``, a ``COMMIT`` file
beside this module, then a best-effort ``git rev-parse`` of the checkout.

Example:
    ``describe()["version"]`` is the released version string, e.g. ``"0.9.0"``.

Counterexample:
    ``describe()["commit"]`` is ``"unknown"`` in a copy that carries neither the
    environment variable nor the ``COMMIT`` file and is not a git work tree; it is
    never ``None``, because a record field that can be absent cannot be verified.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

NAME = "agent-common"

_HERE = Path(__file__).resolve().parent
_CACHE: Dict[str, Optional[str]] = {}


def _read_version() -> str:
    """The released version, read from the ``VERSION`` file beside this module.

    The file, not a literal, is the one source: a frozen copy carries it, and a
    release bumps it in one place.  A copy without the file reports ``"0.0.0"``
    rather than failing to import -- the commit is what a run record needs.
    """
    try:
        text = (_HERE / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "0.0.0"
    return text or "0.0.0"


#: The released version of this package.  The project keeps one version for the
#: whole package: the modules ship together and a consumer pins one commit.
VERSION = _read_version()

__version__ = VERSION

__all__ = [
    "NAME",
    "VERSION",
    "__version__",
    "describe",
    "source_commit",
    "source_dirty",
]

def _commit_from_git() -> Optional[str]:
    """The HEAD commit of the checkout, or ``None`` outside a git work tree."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(_HERE.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def source_commit() -> str:
    """The commit this package came from, or ``"unknown"``.

    Resolution order: the ``AGENT_COMMON_COMMIT`` environment variable, a
    ``COMMIT`` file beside the package, the enclosing git work tree.  The result
    is cached: a run record asks once and the answer does not change mid-run.

    Example:
        A frozen root written by the packaging step carries a ``COMMIT`` file, so
        ``source_commit()`` returns that 40-character id without running git.

    Counterexample:
        Do not treat ``"unknown"`` as "no commit exists"; it means this copy cannot
        name its source, which is exactly the condition a run record must show.
    """
    if "commit" in _CACHE:
        return _CACHE["commit"] or "unknown"
    commit = (os.environ.get("AGENT_COMMON_COMMIT") or "").strip()
    if not commit:
        try:
            commit = (_HERE / "COMMIT").read_text(encoding="utf-8").strip()
        except OSError:
            commit = ""
    if not commit:
        commit = _commit_from_git() or ""
    _CACHE["commit"] = commit
    return commit or "unknown"


def source_dirty() -> bool:
    """Whether the source work tree had uncommitted changes, best effort.

    ``AGENT_COMMON_DIRTY`` (``1``/``true``/``yes``) wins; otherwise a git work
    tree is asked once and cached.  A copy that cannot answer reports ``False``:
    an unknown state must not make every run look modified.

    Example:
        A packaged copy with no git and no override reports ``False``.

    Counterexample:
        ``False`` is not a promise that the copy is pristine; it means no dirty
        state was detected, which is the only claim a redacted record can support.
    """
    if "dirty" in _CACHE:
        return _CACHE["dirty"] == "1"
    override = (os.environ.get("AGENT_COMMON_DIRTY") or "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        dirty = "1"
    elif override in {"0", "false", "no", "off"}:
        dirty = "0"
    else:
        dirty = "0"
        try:
            completed = subprocess.run(
                ["git", "-C", str(_HERE.parent), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                dirty = "1"
        except (OSError, subprocess.SubprocessError):
            dirty = "0"
    _CACHE["dirty"] = dirty
    return dirty == "1"


def describe() -> Dict[str, object]:
    """The run-record identity of this package.

    Returns the stable keys ``name``, ``version``, ``commit``, ``dirty`` and
    ``source`` (``env``, ``file``, ``git`` or ``unknown``).  Every consumer is
    expected to write this dict into its run record, so a later reader can name
    the runtime that produced the artifacts.

    Example:
        ``describe()`` returns ``{"name": "agent-common", "version": "0.9.0",
        "commit": "...", "dirty": False, "source": "git"}``.

    Counterexample:
        Do not put a ``Path`` or a module object in the record; ``describe()``
        returns JSON-serialisable values only, because it is written to
        ``state.json`` and to the generated markdown report.
    """
    commit = source_commit()
    if (os.environ.get("AGENT_COMMON_COMMIT") or "").strip():
        source = "env"
    elif (_HERE / "COMMIT").exists():
        source = "file"
    elif commit != "unknown":
        source = "git"
    else:
        source = "unknown"
    return {
        "name": NAME,
        "version": VERSION,
        "commit": commit,
        "dirty": source_dirty(),
        "source": source,
    }


def record_json() -> str:
    """``describe()`` as one stable JSON line, for a report or a log record.

    Example:
        ``record_json()`` starts with ``{"commit":`` because the keys are sorted.

    Counterexample:
        Do not append this to a JSON document without a separator; it is a whole
        object, not a fragment.
    """
    return json.dumps(describe(), sort_keys=True)
