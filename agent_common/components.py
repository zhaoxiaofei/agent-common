"""The component manifest: which commit of every repository a copy was built from.

A frozen root carries copies of a driver repository plus its submodules, and none
of those copies has a ``.git`` of its own, so no copy can name its source from the
inside.  The manifest is the answer: one JSON file at the *top level* of the copy
(never inside a digest-covered asset directory such as ``agent-common/``) that
lists every repository and its commit, together with the ``copy_id`` that
identifies this particular copy of the tree.

Nothing in ``describe()`` reads this file: a package can be copied anywhere, and
an implicit ancestor walk would make its identity depend on the layout around it.
The manifest is the root's record; :func:`manifest_problems` is what keeps it
honest in a checkout that still has git.

Example:
    ``write_manifest(root, collect_components(checkout))`` writes
    ``root/repo-commits.json`` with a fresh ``copy_id``; writing again keeps that
    id (regenerating the commit list must not change the copy's identity).

Counterexample:
    A ``repo-commits.json`` inside ``agent-common/`` is wrong: that directory is
    an asset directory covered by the bundle digest, and adding a file there makes
    the root's digest disagree with the checkout it was frozen from.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

try:  # POSIX advisory locking; the unique temp file still prevents races elsewhere.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
from typing import Any, Dict, List, Mapping, Optional

from .errors import config_error

#: The manifest's file name, written at the top level of the copy.
MANIFEST_NAME = "repo-commits.json"

#: How long one git query may take.  A hung git (a network mount, a prompt) must
#: not hang a setup; a timeout is reported as a problem, not as success.
_GIT_TIMEOUT = 20.0


def _safe_git_text(value: str) -> str:
    """Credential-free text for a git error message."""
    from . import redaction as _redaction

    return _redaction._redact_value_text(str(value))


def _git(path: Path, *args: str) -> str:
    """Run one read-only git command in ``path``; raise ConfigError on failure."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "-c", "core.quotepath=off", *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
        )
    except FileNotFoundError:
        raise config_error("git is not installed, so the component manifest cannot be built") from None
    except subprocess.TimeoutExpired:
        raise config_error(
            "git %s in %s did not finish within %.0fs"
            % (_safe_git_text(" ".join(args)), _safe_git_text(str(path)), _GIT_TIMEOUT)
        ) from None
    except OSError as exc:
        # ``subprocess.run`` raises OSError subclasses (PermissionError when the
        # binary is not executable, ENOEXEC, ...); the documented contract is
        # ConfigError on any git failure, and the message must stay credential-free.
        raise config_error(
            "git %s failed in %s: %s"
            % (
                _safe_git_text(" ".join(args)),
                _safe_git_text(str(path)),
                _safe_git_text(str(exc)),
            )
        ) from None
    if completed.returncode != 0:
        raise config_error(
            "git %s failed in %s: %s"
            % (
                _safe_git_text(" ".join(args)),
                _safe_git_text(str(path)),
                _safe_git_text((completed.stderr or completed.stdout).strip()[:300]),
            )
        )
    return completed.stdout


def is_git_work_tree(path: Path) -> bool:
    """Whether ``path`` is itself the top level of a git work tree.

    Example:
        ``is_git_work_tree(repo)`` is True for a checkout, so the manifest can be
        compared against git.

    Counterexample:
        A plain directory inside another checkout, or a frozen copy, returns
        False.  That is not "unreadable": the manifest describes the root's own
        history, and an enclosing repository's HEAD is not this root's commit.
        A missing git, a timeout and an unreadable path still raise.
    """
    try:
        inside = _git(path, "rev-parse", "--is-inside-work-tree").strip() == "true"
    except Exception as exc:  # noqa: BLE001 - re-raised unless git denied the repository
        text = str(exc)
        # Only git itself saying "this is not a repository" means false.  A missing git,
        # a 20 s timeout and an unreadable path are environment failures: reporting them as
        # "frozen copy" silently disabled the comparison, so a stale manifest passed.
        if "not a git repository" in text or "not a git work tree" in text:
            return False
        raise
    if not inside:
        return False
    # ``--is-inside-work-tree`` is True for any subdirectory of a checkout.  A manifest
    # built from such a directory would record the *enclosing* repository's commit for a
    # root that never contained that code, so the root must own the work-tree top level.
    return _is_own_work_tree(Path(path))


def _repos(root: Path) -> List[str]:
    """The root's own path plus every submodule path, recursively.

    ``git submodule status`` prints ``<flag><sha> <path>[ (<describe>)]``; the path is the
    remainder and may contain spaces, so splitting the whole line into whitespace-separated
    fields truncated ``sub dir`` to ``sub`` (and then read the parent repository's commit for a
    path that does not exist).  The trailing describe suffix is stripped only when present.
    """
    paths = ["."]
    configured = set()
    gitmodules = root / ".gitmodules"
    if gitmodules.is_file():
        listing = _git(root, "config", "-f", ".gitmodules", "--list")
        for entry in listing.splitlines():
            key, separator, value = entry.partition("=")
            if separator and key.endswith(".path"):
                configured.add(value.strip())
    # A repository with no submodules answers successfully with empty output.  Any
    # failure here -- a corrupt ``.gitmodules``, a permission/configuration error -- means
    # the component list is unknown, not that the copy has no submodules; swallowing it
    # produced an incomplete manifest that ``manifest_problems`` then accepted.
    status = _git(root, "submodule", "status", "--recursive")
    for line in status.splitlines():
        line = line.rstrip("\n")
        if len(line) < 3:
            continue
        _flag, _separator, rest = line[1:].partition(" ")
        if not _separator:
            continue
        raw_path = rest.strip()
        path = raw_path
        describe = re.match(r"^(?P<path>.*?)\s+\([^()]*\)$", raw_path)
        if describe is not None:
            candidate = describe.group("path").strip()
            # A real path may itself end in `` (v1)``; only strip the suffix
            # when the unstripped path is neither configured nor present.
            if raw_path in configured or (root / raw_path).exists():
                path = raw_path
            else:
                path = candidate
        if path:
            paths.append(path)
    # A submodule path can repeat when a nested module is listed twice; keep the
    # first occurrence so the manifest has one row per repository.
    seen = set()
    unique = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique



def _status_excluding_manifest(
    checkout: Path, *, exclude_manifest: bool = True
) -> str:
    """``git status --porcelain`` without the manifest itself.

    The manifest is the record of this copy, not a change to it: counting it as
    dirty made every checkout that carries one permanently dirty (and made the
    first ``manifest_problems`` run after a write report a mismatch).  Only the
    copy root's own manifest is excluded; a tracked ``repo-commits.json`` in a
    submodule is ordinary repository content.
    """
    lines = []
    for line in _git(checkout, "status", "--porcelain").splitlines():
        # Exclude only the top-level manifest itself; a tracked nested
        # ``sub/repo-commits.json`` is ordinary repository content.
        if exclude_manifest and line[3:].strip() == MANIFEST_NAME:
            continue
        lines.append(line)
    return "\n".join(lines)



#: The submodule states that mean "not checked out here", as opposed to an environment
#: failure.  ``git -C <empty submodule directory>`` walks up to the parent work tree, so the
#: answer must never be trusted without this check.
_UNINITIALIZED_GIT_MESSAGES = (
    "not a git repository",
    "cannot change to",
    "no such file or directory",
)


def _is_own_work_tree(checkout: Path) -> bool:
    """Whether ``checkout`` is itself the work-tree top level (not an enclosing repo)."""
    try:
        toplevel = _git(checkout, "rev-parse", "--show-toplevel").strip()
    except Exception as exc:  # noqa: BLE001 - only the missing-checkout cases are a skip
        text = str(exc).lower()
        if any(message in text for message in _UNINITIALIZED_GIT_MESSAGES):
            return False
        raise
    if not toplevel:
        return False
    try:
        return os.path.realpath(toplevel) == os.path.realpath(os.fspath(checkout))
    except OSError:
        return False


def collect_components(root: Path) -> List[Dict[str, Any]]:
    """Every repository under ``root`` (the root itself included) and its state.

    Each row is ``{"path", "commit", "dirty"}``; ``path`` is ``"."`` for the root
    and the submodule path otherwise.  ``dirty`` is true when that repository's
    work tree differs from its commit (untracked and submodule changes included).

    Example:
        ``collect_components(Path("repos/paper-refine"))`` returns a row for
        ``"."`` and one for ``"agent-common"``.

    Counterexample:
        It raises for a directory that is not a git work tree -- a frozen copy has
        no history to collect, and the caller writes the manifest from the
        checkout instead.  An uninitialized or deinitialized submodule is the one
        exception: its row carries ``commit: None`` and a ``skipped`` reason, never
        the enclosing repository's commit.
    """
    root = Path(root)
    if not is_git_work_tree(root):
        raise config_error("%s is not a git work tree, so it has no component commits" % root)
    rows = []
    for path in _repos(root):
        checkout = root if path == "." else root / path
        if path != "." and not _is_own_work_tree(checkout):
            rows.append(
                {
                    "path": path,
                    "commit": None,
                    "dirty": False,
                    "skipped": "not an initialized git work tree",
                }
            )
            continue
        commit = _git(checkout, "rev-parse", "HEAD").strip()
        dirty = bool(
            _status_excluding_manifest(
                checkout, exclude_manifest=(path == ".")
            )
        )
        rows.append({"path": path, "commit": commit, "dirty": dirty})
    return rows


def read_manifest(root: Path) -> Optional[Dict[str, Any]]:
    """The parsed manifest at ``root``, or ``None`` when there is none.

    Example: a frozen root written by setup has one.

    Counterexample: a malformed file is not ``None`` -- it raises, so a corrupt
    record is visible instead of being silently ignored.
    """
    path = Path(root) / MANIFEST_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise config_error("cannot read %s: %s" % (path, exc)) from None
    try:
        document = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise config_error("%s is not valid JSON: %s" % (path, exc)) from None
    if not isinstance(document, dict):
        raise config_error("%s must be a JSON object, not %s" % (path, type(document).__name__))
    return document


def write_manifest(
    root: Path,
    components: List[Mapping[str, Any]],
    *,
    copy_id: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write ``root/repo-commits.json``; keep an existing ``copy_id``.

    The file is written through a temporary sibling and ``os.replace`` so a
    reader never sees a half-written manifest.  ``copy_id`` (the per-copy U-ID)
    is generated once and preserved across rewrites: regenerating the commit list
    updates what the copy *contains*, not which copy it is.

    Example:
        ``write_manifest(root, collect_components(checkout))``.

    Counterexample:
        Do not pass a ``copy_id`` you generated yourself on every call: that
        makes every rewrite look like a different copy.
    """
    root = Path(root)
    resolved_parts = Path(os.path.realpath(os.fspath(root))).parts
    asset_component = ""
    for index, part in enumerate(resolved_parts):
        if part not in ("agent-common", "agent_common"):
            continue
        candidate = Path(*resolved_parts[:index + 1])
        # A same-named run/control directory is not an asset. Recognize a
        # subdirectory of a checkout or the package markers in a frozen copy.
        # A standalone agent-common checkout is itself a copy root.
        package = candidate / "agent_common" if part == "agent-common" else candidate
        if not (
            (candidate.parent / ".git").exists()
            or ((package / "__init__.py").is_file()
                and (package / "VERSION").is_file()
                and not (candidate / ".git").is_dir())
        ):
            continue
        tail = resolved_parts[index + 1 :]
        if not tail:
            asset_component = part
            break
        # A scratch/control directory directly below the asset directory (the
        # Makefile's documented ``.tmp`` fallback, or ``.git``) is not part of the
        # digest-covered tree.  A plain nested directory is: ``<copy>/agent-common/nested``
        # would put the manifest inside the asset directory.  Only these two names are
        # exempt, so an arbitrary hidden directory is still refused.
        if tail[0] in (".tmp", ".git"):
            continue
        asset_component = part
        break
    if asset_component:
        # The manifest records the copy, and the asset directory is covered by the bundle
        # digest: a manifest written inside it makes the copy disagree with the checkout it
        # was frozen from (the documented counterexample above).  Check every component,
        # not only the last one: ``<copy>/agent-common/nested`` is still inside the
        # digest-covered directory.
        raise config_error(
            "the component manifest belongs at the copy's top level, not inside the "
            "digest-covered %s/ asset directory" % asset_component
        )
    path = root / MANIFEST_NAME
    lock_fd = None
    try:
        # Serialize the read-modify-write with an advisory lock on the root
        # directory itself (flock works on a directory fd on POSIX), so no
        # extra lock file dirties the copy root.
        if fcntl is not None:
            try:
                lock_fd = os.open(os.fspath(root), os.O_RDONLY)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            except OSError:
                if lock_fd is not None:
                    os.close(lock_fd)
                lock_fd = None
        if copy_id is None:
            existing = read_manifest(root) or {}
            copy_id = str(existing.get("copy_id") or "")
        if not copy_id:
            copy_id = uuid.uuid4().hex
        # Extra metadata is merged first; the canonical identity fields are then
        # assigned, so a caller-supplied ``copy_id``/``repos`` cannot replace the
        # preserved copy identity or the computed component rows.
        document: Dict[str, Any] = dict(extra) if extra else {}
        document["copy_id"] = copy_id
        document["generated_at"] = _now()
        document["repos"] = [_manifest_row(row) for row in components]
        temporary = None
        try:
            try:
                rendered = json.dumps(
                    document, indent=2, sort_keys=False, allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise config_error(
                    "the component manifest is not valid JSON: %s" % exc
                ) from None
            fd, temporary = tempfile.mkstemp(
                prefix=path.name + ".", suffix=".tmp", dir=os.fspath(root)
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
            os.replace(temporary, path)
        finally:
            # A failed os.replace (for example the destination is a directory)
            # must not leave the temporary sibling in the copy root.
            if temporary is not None:
                try:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                except OSError:
                    pass
        return document
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)


def _manifest_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """One manifest row; an uninitialized repository is skipped, not given a commit."""
    dirty = row.get("dirty", False)
    if not isinstance(dirty, bool):
        raise config_error(
            "component %r has dirty=%r, not a boolean"
            % (row.get("path"), dirty)
        )
    commit = row.get("commit")
    entry: Dict[str, Any] = {"path": str(row["path"])}
    if commit is None:
        entry["commit"] = None
        entry["dirty"] = False
        entry["skipped"] = str(row.get("skipped") or "not an initialized git work tree")
        return entry
    entry["commit"] = str(commit)
    entry["dirty"] = dirty
    return entry


def manifest_problems(root: Path, document: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Why the manifest at ``root`` disagrees with the checkout, or ``[]``.

    Checked, in order: the file parses and carries a ``copy_id`` and ``repos``;
    every checked-out repository is listed; each listed commit matches; each
    ``dirty`` flag matches.  A repository that is not a git work tree (a frozen
    copy, or an uninitialized submodule) is not checked -- there is nothing to
    compare against -- and is reported as skipped, not as a problem.  A skipped
    row is ``commit: null`` plus a ``skipped`` reason; a plain null commit without
    one is a malformed row.

    Example:
        A committed checkout whose manifest was written after the last commit
        returns ``[]``.

    Counterexample:
        A clean manifest is not proof that the *contents* match: a hand-edited
        file in a git-less copy cannot be detected, which is why setup writes the
        manifest at freeze time rather than trusting a stale one.
    """
    root = Path(root)
    if document is None:
        document = read_manifest(root)
    if document is None:
        return ["no %s at %s" % (MANIFEST_NAME, root)]
    problems = []
    if not document.get("copy_id"):
        problems.append("the manifest has no copy_id")
    listed = document.get("repos")
    if not isinstance(listed, list):
        return problems + ["the manifest's repos field is not a list"]
    by_path = {}
    for row in listed:
        if not isinstance(row, dict) or "path" not in row or "commit" not in row:
            problems.append("a manifest row is not {path, commit, dirty}: %r" % (row,))
            continue
        path_text = row["path"]
        if (
            not isinstance(path_text, str) or not path_text
            or Path(path_text).is_absolute() or ".." in Path(path_text).parts
            or "\x00" in path_text
            or str(Path(path_text)) != path_text
        ):
            problems.append("a manifest row has an invalid repository path")
            continue
        commit = row["commit"]
        if commit is not None and (
            not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit)
        ):
            problems.append("the manifest has an invalid commit at %s" % path_text)
        if path_text == "." and commit is None:
            problems.append("the manifest's root repository has no commit")
        recorded_dirty = row.get("dirty")
        if not isinstance(recorded_dirty, bool):
            # Validate the flag type for every row (including frozen-copy and
            # skipped-submodule rows) before any git comparison is skipped.
            problems.append(
                "the manifest's dirty field at %s is %r, not a boolean"
                % (path_text, recorded_dirty)
            )
        if row.get("commit") is None and not row.get("skipped"):
            problems.append(
                "a manifest row records no commit and no skip reason: %r" % (row,)
            )
            continue
        if path_text in by_path:
            problems.append(
                "the manifest has duplicate rows for the repository at %r"
                % (path_text,)
            )
            continue
        by_path[path_text] = row
    if "." not in by_path:
        problems.append("the manifest does not list the root repository at '.'")
    try:
        has_git = is_git_work_tree(root)
    except Exception as exc:  # noqa: BLE001 - a broken git is a reported problem
        # ``is_git_work_tree`` re-raises a missing/broken git (only git's own "not a
        # repository" answer means false).  A manifest in such a checkout must fail the
        # comparison with a problem line, not escape as an unhandled traceback.
        return problems + ["cannot compare the manifest: %s" % exc]
    if not has_git:
        # A frozen copy: the manifest's whole purpose is that this copy has no
        # history to compare against.  Its structure was validated above.
        return problems
    try:
        actual = collect_components(root)
    except Exception as exc:  # noqa: BLE001 - reported as a problem, never as success
        return problems + ["cannot compare the manifest: %s" % exc]
    for row in actual:
        path = row["path"]
        entry = by_path.get(path)
        if entry is None:
            problems.append("the manifest does not list the repository at %r" % path)
            continue
        if row.get("commit") is None:
            # An uninitialized submodule has no commit to compare against; a manifest that
            # records one describes a checkout that is no longer there.
            if entry.get("commit") is not None:
                problems.append(
                    "the manifest records %r at %s, but that repository is not an "
                    "initialized work tree" % (entry.get("commit"), path)
                )
            continue
        if entry.get("commit") is None:
            problems.append(
                "the manifest records %s as skipped, the checkout is at %s"
                % (path, row["commit"])
            )
            continue
        if str(entry.get("commit")) != row["commit"]:
            problems.append(
                "the manifest records %r at %s, the checkout is at %s"
                % (entry.get("commit"), path, row["commit"])
            )
        recorded_dirty = entry.get("dirty")
        if isinstance(recorded_dirty, bool) and recorded_dirty != row["dirty"]:
            problems.append(
                "the manifest records dirty=%s at %s, the checkout is dirty=%s"
                % (recorded_dirty, path, row["dirty"])
            )
    for path in by_path:
        if path not in {row["path"] for row in actual}:
            problems.append("the manifest lists %r, which is not a checked-out repository" % path)
    return problems


def _now() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
