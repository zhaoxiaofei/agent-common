"""Pause-aware process timeouts shared by the consumer repositories.

Every checkout runs agent commands through ``subprocess`` and enforces a
``--timeout``/``--timeout-seconds`` budget with a monotonic deadline.  A
deliberate ``kill -STOP``/``kill -CONT`` of the orchestrator or of the agent
must not reduce that budget: the process was not running, so the paused
interval is not execution time.  The stdlib clock keeps advancing while a
process is stopped, which is why a plain ``proc.wait(timeout=...)`` or
``proc.communicate(timeout=...)`` can report a timeout after a pause.

This module supplies drop-in replacements that charge only *active* time:

* :func:`wait` mirrors ``Popen.wait(timeout=...)``.
* :func:`communicate` mirrors ``Popen.communicate(timeout=...)``.
* :class:`ActiveClock` is the underlying clock for caller-owned wait loops
  (for example a heartbeat loop that must also compare against the budget).

The consumer keeps its own process-group kill, streaming and exception
handling: these helpers raise ``subprocess.TimeoutExpired`` exactly where the
stdlib would and never kill the process on timeout; the caller's existing
cleanup path still runs.

Linux exposes a stopped process as state ``T``/``t`` in
``/proc/<pid>/stat``; that is how a stopped agent or a stopped descendant of
it is excluded.  The consumers often wait on a thin adapter that spawns the
actual harness (for example ``paper_model_agent.py`` spawning ``dsh``), so
walking the descendant tree catches a pause of the process doing the work,
not only a pause of the direct child.  A stopped orchestrator is detected by
the gap between heartbeat samples in :class:`ActiveClock`, which also covers
``kill -STOP -<process-group>``.  On platforms without ``/proc`` the clock
falls back to ordinary monotonic time (child-stop exclusion is Linux-only,
like the repositories' process-group handling).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Any, Optional, Tuple

#: How often :func:`wait`/:func:`communicate` wake to re-check the budget.
DEFAULT_POLL_SECONDS = 0.05

#: How often :class:`ActiveClock` samples the monotonic clock.
_SAMPLE_SECONDS = 0.02

#: A heartbeat gap longer than this is a process-wide stop, not scheduling
#: jitter.
_PAUSE_GAP_SECONDS = 0.25

#: Linux process states that mean the task is stopped, not merely waiting.
_STOPPED_STATES = frozenset({"T", "t"})

#: Upper bound on descendants inspected per sample.  A real agent tree is far
#: smaller; the cap keeps a pathological tree from making every sample walk it.
_MAX_DESCENDANTS = 4096

#: How often the descendant tree is re-walked.  Reading every descendant at the
#: 50 Hz sample rate would multiply /proc traffic across parallel agent
#: sessions; at 10 Hz a pause is still charged at most about 0.1 s.
_DESCENDANT_SCAN_SECONDS = 0.1


def _process_state(pid: Optional[int]) -> Optional[str]:
    """Return the Linux ``/proc/<pid>/stat`` state, or ``None`` when unknown."""
    if not pid or os.name != "posix":
        return None
    try:
        with open("/proc/%d/stat" % int(pid), "rb") as handle:
            raw = handle.read(4096)
    except (OSError, ValueError, TypeError):
        return None
    # The comm field is parenthesised and may itself contain spaces or ')'.
    close = raw.rfind(b")")
    if close < 0:
        return None
    fields = raw[close + 2 :].split()
    if not fields:
        return None
    try:
        return fields[0].decode("ascii", "replace")
    except (UnicodeDecodeError, AttributeError):
        return None


def _is_stopped(pid: Optional[int]) -> bool:
    return _process_state(pid) in _STOPPED_STATES


def _child_pids(pid: int) -> list:
    """Return the direct child PIDs of ``pid`` from Linux procfs.

    ``/proc/<pid>/task/<tid>/children`` is per thread, so every task is read:
    a child can be created by a non-main thread.  A kernel without
    ``CONFIG_PROC_CHILDREN`` or a vanished process simply contributes no
    children, leaving the direct-pid check as the fallback.
    """
    children = []
    task_dir = "/proc/%d/task" % int(pid)
    try:
        tids = os.listdir(task_dir)
    except (OSError, ValueError, TypeError):
        return children
    for tid in tids:
        if not tid.isdigit():
            continue
        try:
            with open(task_dir + "/" + tid + "/children", "rb") as handle:
                raw = handle.read(65536)
        except (OSError, ValueError, TypeError):
            continue
        for token in raw.split():
            try:
                child = int(token)
            except (ValueError, OverflowError):
                continue
            if child > 0:
                children.append(child)
    return children


def _has_stopped_descendant(pid: int) -> bool:
    """Whether any process below ``pid`` is stopped (state ``T``/``t``)."""
    pending = _child_pids(pid)
    seen = set()
    while pending and len(seen) < _MAX_DESCENDANTS:
        child = pending.pop()
        if child in seen:
            continue
        seen.add(child)
        if _is_stopped(child):
            return True
        pending.extend(_child_pids(child))
    return False


def _has_exited(proc: Any) -> bool:
    """True when ``proc.poll()`` says the child already finished.

    A test double may expose only ``wait``; treat a missing ``poll`` as "still
    running" so the helper keeps the stdlib call shape.
    """
    poll = getattr(proc, "poll", None)
    if poll is None:
        return False
    return poll() is not None


class ActiveClock:
    """Active seconds since construction, excluding deliberate process stops.

    ``ActiveClock`` is for a caller that owns the wait loop (for example GDP's
    heartbeat loop).  The sampler thread keeps a heartbeat so a whole-process
    ``SIGSTOP`` appears as a gap; when the target pid or any descendant is
    stopped, the interval is not charged either.  :func:`wait` and
    :func:`communicate` use this class internally.

    Example:
        ``clock = ActiveClock(proc.pid)``; after a 5 s ``kill -STOP`` of the
        process, a harness descendant, or the whole orchestrator,
        ``clock.elapsed()`` advances by roughly the running time only, not by
        those 5 s.

    Counterexample:
        Do not compare a wall deadline (``time.monotonic() + timeout``) while
        using this clock; the two clocks diverge across a pause.  Call
        ``close()`` (or use the context manager) so the sampler thread stops
        even when the caller returns early.
    """

    def __init__(
        self,
        pid: Optional[int] = None,
        *,
        started: Optional[float] = None,
        poll: float = _SAMPLE_SECONDS,
        pause_gap: float = _PAUSE_GAP_SECONDS,
    ) -> None:
        now = time.monotonic()
        try:
            self.pid = int(pid) if pid else None
        except (TypeError, ValueError):
            # A test double or a platform whose Popen has no numeric pid has no
            # stopped-state signal; the orchestrator-gap sampler still works.
            self.pid = None
        self._poll = max(0.001, float(poll))
        self._pause_gap = max(self._poll * 2.0, float(pause_gap))
        # ``started`` lets a caller include work done before the clock existed
        # (GDP starts a session before it enters the wait loop).
        self._last_tick = min(float(started), now) if started is not None else now
        self._last_heartbeat = now
        # Process CPU time is independent evidence that the interpreter kept
        # executing while the sampler thread was starved of the GIL.
        self._last_cpu = time.process_time()
        # A paused descendant is rare and the tree walk is not free, so it is
        # refreshed at a bounded rate instead of on every 20 ms sample.
        self._last_descendant_scan = float("-inf")
        self._stopped_descendant = False
        self._active = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self._poll > 0:
            self._thread = threading.Thread(
                target=self._sample,
                name="agent-common-active-clock",
                daemon=True,
            )
            self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(self._poll):
            self._tick()

    def _tick(self) -> None:
        with self._lock:
            now = time.monotonic()
            cpu_now = time.process_time()
            delta = now - self._last_tick
            if delta < 0:
                delta = 0.0
            heartbeat_gap = now - self._last_heartbeat
            cpu_delta = cpu_now - self._last_cpu
            self._last_tick = now
            self._last_heartbeat = now
            self._last_cpu = cpu_now
            if heartbeat_gap > self._pause_gap:
                # The sampler did not run for this interval.  That is a
                # process-wide stop (SIGSTOP, a frozen cgroup) only when the
                # process consumed no CPU either; a thread holding the GIL in a
                # C call (a large sort, a C extension) produces the same gap
                # while it is executing, and that interval is active time.
                if cpu_delta <= max(0.005, heartbeat_gap * 0.1):
                    # The whole process was stopped, so the interval is not
                    # active time; charging it would let a pause consume the
                    # budget (and could time out the resumed process before its
                    # next line runs).
                    delta = 0.0
            if self.pid is not None:
                if _is_stopped(self.pid):
                    return
                if now - self._last_descendant_scan >= _DESCENDANT_SCAN_SECONDS:
                    self._last_descendant_scan = now
                    self._stopped_descendant = _has_stopped_descendant(self.pid)
                if self._stopped_descendant:
                    return
            self._active += delta

    def elapsed(self) -> float:
        """Active seconds since the clock started.

        Example:
            In a heartbeat loop, compare ``clock.elapsed()`` with the budget
            instead of ``time.monotonic() - started``; a stopped agent then
            keeps the budget intact.

        Counterexample:
            Calling ``elapsed()`` after ``close()`` still returns the last
            accumulated value but no longer updates it; do not reuse a closed
            clock for a second wait.
        """
        if not self._stop.is_set():
            self._tick()
        with self._lock:
            return self._active

    def close(self) -> None:
        """Stop the sampler thread; safe to call more than once.

        Example:
            ``clock.close()`` in a ``finally`` block releases the sampler even
            when the wait raised ``subprocess.TimeoutExpired``.

        Counterexample:
            Do not rely on garbage collection alone in a long-lived process;
            every unclosed clock keeps a sampler thread alive.
        """
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def __enter__(self) -> "ActiveClock":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown guard
        try:
            self._stop.set()
        except Exception:
            pass


def wait(proc: Any, timeout: Optional[float] = None, *, poll: float = DEFAULT_POLL_SECONDS) -> Any:
    """Wait for ``proc`` using active time; drop-in for ``Popen.wait(timeout=...)``.

    ``timeout`` has the same meaning as in the stdlib except that ``None`` and
    a non-positive value mean "no timeout" (the consumers use 0 for a disabled
    budget).  Raises ``subprocess.TimeoutExpired`` when the *active* budget is
    exhausted; a timeout never kills the process, so the caller's cleanup
    path still runs.

    Example:
        ``returncode = pausetime.wait(proc, timeout=600)`` returns 0 after an
        agent that was ``kill -STOP``ped for two minutes and then resumed, or
        after an adapter whose DSH child was stopped; the paused interval did
        not consume any of the 600 s.

    Counterexample:
        Do not use this to poll a process that is meant to be killed on expiry:
        catch ``subprocess.TimeoutExpired`` and kill the group exactly as the
        existing ``proc.wait(timeout=...)`` call site does.
    """
    if timeout is None or float(timeout) <= 0:
        return proc.wait()
    limit = float(timeout)
    interval = max(0.01, float(poll))
    if _has_exited(proc):
        return proc.wait()
    clock = ActiveClock(getattr(proc, "pid", None))
    try:
        while True:
            # A child that exited just before the budget expired must still be
            # reaped and returned; do not report a timeout for a process that
            # already finished.
            if _has_exited(proc):
                return proc.wait()
            remaining = limit - clock.elapsed()
            if remaining <= 0:
                try:
                    return proc.wait(timeout=0)
                except subprocess.TimeoutExpired:
                    raise subprocess.TimeoutExpired(getattr(proc, "args", None), limit)
            try:
                return proc.wait(timeout=min(interval, remaining))
            except subprocess.TimeoutExpired:
                continue
    finally:
        clock.close()


def _partial_communicate_output(proc: Any) -> Tuple[Any, Any]:
    """Best-effort partial pipes for a worker-owned ``communicate`` call.

    ``Popen.communicate`` keeps the bytes it has already read in
    ``_fileobj2output`` (one list per pipe), so a timeout raised by the
    supervisor can report the same partial payload the stdlib would.  When that
    CPython internal is absent the payload is unavailable and stays ``None``.
    """
    mapping = getattr(proc, "_fileobj2output", None)
    if not isinstance(mapping, dict):
        return None, None

    def _joined(stream_name: str) -> Any:
        stream = getattr(proc, stream_name, None)
        chunks = mapping.get(stream) if stream is not None else None
        if not chunks:
            return None
        try:
            # Snapshot the list: the worker thread may append concurrently.
            return b"".join(list(chunks))
        except (TypeError, ValueError):
            return None

    return _joined("stdout"), _joined("stderr")


def _communicate_without_input(proc: Any, limit: float) -> Tuple[Any, Any]:
    """Communicate with a process when no input must be written.

    Repeated ``Popen.communicate(timeout=...)`` calls are safe here and keep
    the stdlib output buffers; no worker thread is left behind on timeout.
    """
    interval = max(0.01, DEFAULT_POLL_SECONDS)
    clock = ActiveClock(getattr(proc, "pid", None))
    expired: Optional[subprocess.TimeoutExpired] = None
    try:
        while True:
            remaining = limit - clock.elapsed()
            if remaining <= 0:
                # Finish a process that exited exactly at the deadline; only
                # report a timeout when communication still cannot finish.
                try:
                    return proc.communicate(timeout=0)
                except subprocess.TimeoutExpired as exc:
                    output = exc.output
                    stderr = exc.stderr
                    if output is None and expired is not None:
                        output = expired.output
                    if stderr is None and expired is not None:
                        stderr = expired.stderr
                    raise subprocess.TimeoutExpired(
                        getattr(proc, "args", None),
                        limit,
                        output=output,
                        stderr=stderr,
                    ) from None
            try:
                return proc.communicate(timeout=min(interval, remaining))
            except subprocess.TimeoutExpired as exc:
                # Keep the last payload: the stdlib accumulates output across
                # repeated communicate() calls, so re-raising with it preserves
                # the partial bytes instead of reporting output=None.
                expired = exc
                continue
    finally:
        clock.close()


def _communicate_with_input(proc: Any, input: Any, limit: float) -> Tuple[Any, Any]:
    """Communicate with input on a worker thread.

    ``Popen.communicate`` cannot reliably resume a large input write after a
    timeout (a retry with ``input=None`` leaves the child waiting for EOF), so
    the single stdlib call owns the write.  A timeout raises while that worker
    is still draining; the caller's kill path closes the pipes and the daemon
    worker then exits.
    """
    outcome: dict = {}

    def _run() -> None:
        try:
            outcome["value"] = proc.communicate(input=input)
        except BaseException as exc:  # re-raised on the supervisor thread
            outcome["error"] = exc

    worker = threading.Thread(
        target=_run,
        name="agent-common-communicate",
        daemon=True,
    )
    worker.start()
    clock = ActiveClock(getattr(proc, "pid", None))
    try:
        while worker.is_alive():
            remaining = limit - clock.elapsed()
            if remaining <= 0:
                if not worker.is_alive():
                    break
                output, stderr = _partial_communicate_output(proc)
                raise subprocess.TimeoutExpired(
                    getattr(proc, "args", None),
                    limit,
                    output=output,
                    stderr=stderr,
                )
            worker.join(timeout=max(0.01, min(DEFAULT_POLL_SECONDS, remaining)))
        error = outcome.get("error")
        if error is not None:
            raise error
        return outcome.get("value")
    finally:
        clock.close()


def communicate(
    proc: Any,
    input: Optional[Any] = None,  # noqa: A002 - matches Popen.communicate
    timeout: Optional[float] = None,
) -> Tuple[Any, Any]:
    """Communicate with ``proc`` using active time.

    Drop-in for ``Popen.communicate(input=..., timeout=...)``.  With no input
    the helper retries the stdlib call with short timeouts and leaves no reader
    thread on expiry.  With input it runs one stdlib call on a worker thread so
    a large write is never resumed incorrectly; on timeout ``TimeoutExpired``
    is raised and the caller must terminate the process, which closes the pipes
    and lets the daemon worker exit.

    Example:
        ``out, err = pausetime.communicate(proc, input=prompt, timeout=300)``
        gives the same bytes/text as the stdlib while excluding a deliberate
        stop of the agent, a harness descendant, or the orchestrator.

    Counterexample:
        Do not close the process's stdin/stdout/stderr from another thread
        after a timeout while the input worker may still be using them; kill
        the process (and its group) and let the worker drain to EOF instead.
    """
    if timeout is None or float(timeout) <= 0:
        return proc.communicate(input=input)
    limit = float(timeout)
    if input is not None:
        return _communicate_with_input(proc, input, limit)
    return _communicate_without_input(proc, limit)
