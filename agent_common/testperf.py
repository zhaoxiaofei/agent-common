"""Speed helpers shared by the repositories' parallel test runners.

Two levers turned out to be repository-independent (measured 2026-12-12 on the
same box):

* **Scratch on tmpfs.**  The suites are I/O-bound -- every test builds its roots
  with ``tempfile.mkdtemp`` and writes thousands of small files -- so pointing
  ``TMPDIR`` at a tmpfs work root is worth 2-3x.  ``generic-debug-pipeline``'s
  200 slowest tests ran 121.0 s with their scratch on the checkout's filesystem
  against 50.6 s on tmpfs at the same ``--cores 20`` (three of them timed out on
  the slow filesystem), and ``paper-refine-eval``'s suite went from 500 s to
  202 s.
* **Longest-first dispatch.**  An alphabetical order leaves an idle tail: the
  alphabetically-last tasks start last and run alone.  ``paper-refine``'s
  359-suite gate took 346 s alphabetically and 295 s longest-first, where
  ``sum(jobs) / 20`` was 273 s.  Estimates come from a per-machine cache of
  measured times, never from a table committed to a repository.

Neither helper imports the agent runtime: this module is standard library only,
so a runner can use it before any agent code loads.  Callers keep their own
environment-variable names so each repository's overrides stay recognizable:

    scratch = point_tmpdir_at_scratch("GDP_TEST_TMPDIR", "GDP_TEST_KEEP_TMP",
                                      "gdp-tests-")

The ``paper-refine`` harness keeps a standard-library-only copy of the tmpfs
lever (``.paper_test/run_all.py``: ``is_tmpfs``/``tmpfs_root``/``work_dir_for``)
because its runner must work before the ``agent-common`` submodule is
initialized; everything else here is the shared implementation.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import math
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:  # POSIX advisory locking; the in-process lock covers non-POSIX hosts.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

#: Where a tmpfs may live.  ``/dev/shm`` is the standard Linux one.
TMPFS_CANDIDATES = ("/dev/shm", "/run/shm")
#: A run needs room for a parallel wave of per-test roots; 4 GiB is far above
#: the observed peak of a 20-worker run and far below a normal ``/dev/shm``.
TMPFS_MIN_FREE = 4 << 30
#: Samples kept per task in the duration cache (the median resists one outlier).
DURATION_SAMPLES = 5

#: Serialises the duration cache read-modify-write inside one process; the
#: sibling ``flock`` serialises separate processes that share the cache.
_DURATION_CACHE_LOCK = threading.Lock()


@contextlib.contextmanager
def _duration_cache_lock(path: Path):
    """Hold the process lock and, where POSIX, a sibling-file ``flock``."""
    with _DURATION_CACHE_LOCK:
        handle = None
        if fcntl is not None:
            try:
                handle = open(str(path) + ".lock", "a+", encoding="utf-8")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except OSError:
                if handle is not None:
                    handle.close()
                handle = None
        try:
            yield
        finally:
            if handle is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()


def is_tmpfs(path: Path) -> bool:
    """True when ``path`` lives on a tmpfs.

    Example: ``is_tmpfs(Path("/dev/shm"))`` is True on Linux.

    Counterexample: a ``/dev/shm`` that is a plain directory inside a
    container's overlay filesystem is False, and the caller falls back.
    """
    try:
        dev = os.stat(path).st_dev
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in mounts.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[2] != "tmpfs":
            continue
        # /proc/mounts octal-escapes space, tab, newline and backslash.
        point = (parts[1].replace("\\040", " ").replace("\\011", "\t")
                 .replace("\\012", "\n").replace("\\134", "\\"))
        try:
            if os.stat(point).st_dev == dev:
                return True
        except OSError:
            continue
    return False


def scratch_root(env_var: str, prefix: str = "tests-",
                 min_free: int = TMPFS_MIN_FREE) -> Tuple[Optional[Path], bool]:
    """(work root for TMPDIR, whether this run created it).

    ``$env_var`` overrides the location and is never deleted.  Otherwise the
    first writable tmpfs with ``min_free`` bytes free gets a fresh directory.
    (None, False) means "no tmpfs": the caller keeps the historical behaviour.

    Example: with no override on a Linux box, ``scratch_root("X_TEST_TMPDIR")``
    returns a fresh ``/dev/shm/tests-...`` directory and ``True``.

    Counterexample: a ``/dev/shm`` smaller than ``min_free`` -- or one that is
    a plain directory on the root filesystem, as in a container -- is skipped
    and the result is ``(None, False)``; an explicit ``$X_TEST_TMPDIR`` is
    returned unchanged with ``False`` even when it is not a tmpfs at all.
    """
    explicit = os.environ.get(env_var)
    if explicit:
        path = Path(explicit).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path, False
    for name in TMPFS_CANDIDATES:
        cand = Path(name)
        try:
            if not cand.is_dir() or not os.access(cand, os.W_OK | os.X_OK):
                continue
            if not is_tmpfs(cand):
                continue        # a size-limited shm mount, or not a tmpfs at all
            if shutil.disk_usage(cand).free < min_free:
                continue
        except OSError:
            continue
        try:
            return Path(tempfile.mkdtemp(prefix=prefix, dir=str(cand))), True
        except OSError:
            # Try the next tmpfs candidate; only exhausting every candidate
            # means "no tmpfs".
            continue
    return None, False


def point_tmpdir_at_scratch(env_var: str, keep_env: str,
                            prefix: str = "tests-") -> Optional[Path]:
    """Point TMPDIR/TMP/TEMP (and ``tempfile``'s cache) at a tmpfs work root.

    Returns the root, or None when the box has no tmpfs and nothing changed.
    An auto-created root is removed at exit unless ``$keep_env`` is set to a
    non-empty value, so a post-mortem can keep it.

    Example: a runner calls ``point_tmpdir_at_scratch("GDP_TEST_TMPDIR",
    "GDP_TEST_KEEP_TMP")`` once before spawning workers, and every child
    inherits the tmpfs path through ``os.environ``.

    Counterexample: on a box whose only candidate is a small or non-tmpfs
    ``/dev/shm`` the call returns None and leaves TMPDIR, TMP, TEMP and
    ``tempfile.tempdir`` exactly as they were.
    """
    root, owned = scratch_root(env_var, prefix)
    if root is None:
        return None
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(root)
    # ``tempfile`` caches its directory on first use; an earlier mkstemp in this
    # process would otherwise keep the old one.
    tempfile.tempdir = str(root)
    if owned and not os.environ.get(keep_env):
        atexit.register(shutil.rmtree, root, True)
    return root


def durations_path(namespace: str, env_var: str) -> Path:
    """The per-machine duration cache for one repository family.

    Keyed by ``namespace`` rather than by the checkout path: a gate runs the
    suites in a disposable copy whose directory name changes every run, and the
    estimates must survive that.  ``$env_var`` overrides the whole path.

    Example: ``durations_path("gdp", "GDP_TEST_DURATIONS")`` resolves to
    ``$XDG_CACHE_HOME/paper-test-durations/gdp.json`` (or below ``~/.cache``).

    Counterexample: a namespace that embeds the checkout path -- one per
    disposable copy -- yields a cache that never accumulates samples, because
    every run writes to a different file.
    """
    text = str(namespace or "")
    if (
        not text
        or text in (".", "..")
        or "\x00" in text
        or os.path.isabs(text)
        or "/" in text
        or "\\" in text
        or os.sep in text
        or (os.altsep is not None and os.altsep in text)
    ):
        raise ValueError(
            "namespace must be a single path component, got %r" % (text,)
        )
    explicit = os.environ.get(env_var)
    if explicit:
        return Path(explicit).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "paper-test-durations" / f"{text}.json"


def median_of(values: Sequence[float]) -> float:
    """The middle value (the mean of the two middle values for an even count).

    Example: ``median_of([3, 1, 2])`` is ``2`` and ``median_of([1, 2, 3, 4])``
    is ``2.5``.

    Counterexample: one outlier barely moves the result, unlike a mean --
    ``median_of([1, 1, 1, 100])`` is ``1.0``, not ``25.75``.  An empty
    sequence has no median and raises ``IndexError``; the cache loader never
    passes one because it drops entries with no valid sample.
    """
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n % 2:
        return vals[n // 2]
    lower, upper = vals[n // 2 - 1], vals[n // 2]
    total = lower + upper
    if math.isfinite(total):
        return total / 2
    return lower / 2 + upper / 2


def load_durations(path: Path) -> Dict[str, float]:
    """{task: median seconds} from the cache; {} when it is absent or broken.

    Example: after ``save_durations`` stored the samples ``10`` and ``20`` for
    ``a``, ``load_durations(path)["a"]`` is ``15.0``.

    Counterexample: a missing, unreadable or non-JSON file returns ``{}``
    instead of raising, so a corrupt cache never aborts a run; a task whose
    stored value is not a list of non-negative numbers is silently ignored for
    the same reason.
    """
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, TypeError):
        return {}
    out: Dict[str, float] = {}
    if isinstance(doc, dict):
        for name, samples in doc.items():
            if not isinstance(samples, list):
                continue
            vals = []
            valid = True
            for value in samples:
                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    valid = False
                    break
                try:
                    number = float(value)
                except (OverflowError, ValueError):
                    # A 400-digit JSON integer is a corrupt sample, not a
                    # reason to abort the run the docstring protects.
                    valid = False
                    break
                if not math.isfinite(number) or number < 0:
                    valid = False
                    break
                vals.append(number)
            if valid and vals:
                out[str(name)] = median_of(vals)
    return out


def save_durations(path: Path, measured: Dict[str, Optional[float]],
                   samples: int = DURATION_SAMPLES) -> None:
    """Fold this run's times into the cache (best effort; never fatal).

    Only the newest ``samples`` values per task are kept, and the write is
    atomic (a sibling ``.tmp`` file plus ``os.replace``), so a concurrent
    reader sees either the old cache or the new one, never half of either.

    Example: saving ``{"a": 4.0}`` over ``[1.0, 2.0, 3.0]`` with
    ``samples=3`` leaves ``[2.0, 3.0, 4.0]`` on disk.

    Counterexample: an unwritable cache directory does not raise; the samples
    are dropped and the run continues.  A ``None`` measurement is not stored
    at all, so a timed-out task keeps its previous estimate.
    """
    path = Path(path)
    if samples < 1:
        raise ValueError("samples must be at least 1")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    with _duration_cache_lock(path):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                doc = {}
        except (OSError, ValueError, RecursionError, TypeError):
            doc = {}
        for name, secs in measured.items():
            if secs is None:
                continue
            try:
                number = float(secs)
            except (OverflowError, TypeError, ValueError):
                continue
            if not math.isfinite(number) or number < 0:
                # A non-finite sample is not valid JSON and must not become an
                # infinite dispatch estimate; drop it like a corrupt cache entry.
                continue
            kept = doc.get(name)
            if not isinstance(kept, list):
                kept = []
            previous = []
            for value in kept:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                try:
                    previous_value = float(value)
                except (OverflowError, ValueError):
                    continue
                if math.isfinite(previous_value) and previous_value >= 0:
                    previous.append(previous_value)
            # Keep the newest ``samples - 1`` previous values before appending the
            # new one.  The old ``[-samples + 1:]`` evaluated to ``[0:]`` for
            # samples=1, retaining the whole history instead of one value.
            kept = previous[-(samples - 1):] if samples > 1 else []
            kept.append(round(number, 1))
            doc[name] = kept
        # A JSON loader accepts NaN/Infinity in an unrelated legacy entry, but
        # allow_nan=False cannot serialize it; sanitize every entry (not only
        # the measured ones) so one corrupt sample cannot block all future
        # updates.
        cleaned_doc = {}
        for name, values in doc.items():
            if not isinstance(values, list):
                continue
            cleaned = []
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                try:
                    numeric = float(value)
                except (OverflowError, ValueError):
                    continue
                if math.isfinite(numeric) and numeric >= 0:
                    cleaned.append(value)
            if cleaned:
                # The documented window applies to every task entry, not only
                # the ones measured in this run.
                cleaned_doc[name] = cleaned[-samples:]
        doc = cleaned_doc
        tmp = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
            )
            tmp = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        doc, indent=0, sort_keys=True, allow_nan=False
                    )
                )
            os.replace(tmp, path)
        except (OSError, ValueError, RecursionError, TypeError):
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass


def dispatch_order(names: List[str], estimates: Dict[str, float]) -> List[str]:
    """Longest-first by the cached median; tasks without an estimate go last.

    The sort is stable, so each group keeps its input (alphabetical) order and
    the dispatch is deterministic for a given cache.

    Example: ``dispatch_order(["a", "b", "c"], {"a": 1.0, "b": 9.0})`` is
    ``["b", "a", "c"]``: the longest task first, the unknown one last.

    Counterexample: an estimate of ``0.0`` is not treated as unknown -- it sorts
    after every positive estimate but still ahead of a task with no cache entry.
    """
    return sorted(names, key=lambda s: (0, -estimates[s]) if s in estimates else (1, 0.0))
