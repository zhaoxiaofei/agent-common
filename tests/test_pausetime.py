"""Pause-aware timeout tests: stopped agents must not consume the budget."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

from agent_common import pausetime

HERE = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _spawn(code: str) -> subprocess.Popen:
    return subprocess.Popen(
        [PYTHON, "-c", textwrap.dedent(code)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _reap(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _wait_for_marker(path: Path, proc: subprocess.Popen, timeout: float = 10.0) -> bool:
    """Wait until the child writes ``path`` (or exits), without a fixed sleep.

    The pause tests used to stop the orchestrator after a fixed 0.15 s sleep,
    which races interpreter start-up: on a loaded machine the stop could land
    before the orchestrator started waiting, and the test then failed about one
    run in three.  The orchestrator now marks the moment it starts waiting and
    the test stops it only after that mark exists.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        if proc.poll() is not None:
            return path.exists()
        time.sleep(0.005)
    return path.exists()


def _wait_for_pid(path: Path, timeout: float = 10.0):
    """Read the PID a descendant announces in ``path``, allowing the write to finish."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text.isdigit():
            return int(text)
        time.sleep(0.005)
    return None


def _process_state(pid: int) -> str:
    """The Linux ``/proc/<pid>/stat`` state letter, or ``""`` when unknown."""
    try:
        raw = Path("/proc/%d/stat" % pid).read_bytes()
    except OSError:
        return ""
    close = raw.rfind(b")")
    if close < 0:
        return ""
    fields = raw[close + 2 :].split()
    if not fields:
        return ""
    return fields[0].decode("ascii", "replace")


def _wait_until_stopped(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _process_state(pid) in ("T", "t"):
            return True
        time.sleep(0.005)
    return False


def _wrapper_code(child_code: str) -> str:
    """A supervisor script that waits on one child; it is the watched pid."""
    return textwrap.dedent(
        """
        import subprocess, sys
        child = subprocess.Popen([sys.executable, "-c", %r])
        sys.exit(child.wait())
        """
        % (child_code,)
    )


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/proc") and hasattr(signal, "SIGSTOP"),
    "pause-aware child detection needs Linux /proc and POSIX signals",
)
class PauseAwareTimeoutTests(unittest.TestCase):
    def test_a_running_child_still_times_out(self):
        proc = _spawn("import time; time.sleep(5)")
        try:
            with self.assertRaises(subprocess.TimeoutExpired):
                pausetime.wait(proc, 0.3)
        finally:
            _reap(proc)

    def test_a_fast_child_returns_its_exit_code(self):
        proc = _spawn("raise SystemExit(3)")
        try:
            self.assertEqual(pausetime.wait(proc, 5), 3)
        finally:
            _reap(proc)

    def test_a_stopped_child_does_not_consume_the_wait_budget(self):
        proc = _spawn(
            """
            import os, signal, time
            os.kill(os.getpid(), signal.SIGSTOP)
            time.sleep(0.2)
            """
        )
        timer = threading.Timer(0.4, os.kill, args=(proc.pid, signal.SIGCONT))
        timer.start()
        try:
            # Wall time is about 0.6 s; active time is about 0.2 s.  A plain
            # wait(timeout=0.35) would report a timeout during the pause.
            start = time.monotonic()
            self.assertEqual(pausetime.wait(proc, 0.35), 0)
            self.assertGreaterEqual(time.monotonic() - start, 0.45)
        finally:
            timer.cancel()
            _reap(proc)

    def _assert_stopped_descendant_does_not_consume_budget(self, depth: int):
        """The watched process stays alive while a descendant is stopped."""
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "child.pid"
            leaf_code = textwrap.dedent(
                """
                import os, pathlib, signal, time
                pathlib.Path(%r).write_text(str(os.getpid()))
                os.kill(os.getpid(), signal.SIGSTOP)
                time.sleep(0.2)
                """
                % (str(pidfile),)
            )
            code = leaf_code
            for _ in range(depth):
                code = _wrapper_code(code)
            proc = subprocess.Popen(
                [PYTHON, "-c", code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            timer = None
            try:
                child_pid = _wait_for_pid(pidfile)
                self.assertIsNotNone(child_pid, "the leaf never announced its pid")
                self.assertTrue(
                    _wait_until_stopped(child_pid), "the leaf was never stopped"
                )
                timer = threading.Timer(
                    0.7, os.kill, args=(child_pid, signal.SIGCONT)
                )
                timer.start()
                start = time.monotonic()
                # A wall-clock wait would expire at 0.4 s inside the pause.
                self.assertEqual(pausetime.wait(proc, 0.4), 0)
                self.assertGreaterEqual(time.monotonic() - start, 0.6)
            finally:
                if timer is not None:
                    timer.cancel()
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                _reap(proc)

    def test_a_stopped_child_of_the_watched_process_does_not_consume_the_budget(self):
        self._assert_stopped_descendant_does_not_consume_budget(1)

    def test_a_stopped_deeper_descendant_does_not_consume_the_budget(self):
        self._assert_stopped_descendant_does_not_consume_budget(2)

    def test_a_stopped_child_does_not_consume_the_communicate_budget(self):
        proc = _spawn(
            """
            import os, signal, time
            os.kill(os.getpid(), signal.SIGSTOP)
            time.sleep(0.2)
            print("finished")
            """
        )
        timer = threading.Timer(0.4, os.kill, args=(proc.pid, signal.SIGCONT))
        timer.start()
        try:
            out, err = pausetime.communicate(proc, timeout=0.35)
            self.assertIn("finished", out)
            self.assertEqual(err, "")
        finally:
            timer.cancel()
            _reap(proc)

    def test_a_stopped_orchestrator_does_not_consume_the_budget(self):
        # The orchestrator waits on a child that exits only when the test
        # releases it; the test stops the orchestrator before releasing, and it
        # stays stopped for longer than the whole budget.  A stopped orchestrator
        # consumes no active time, so the wait must still succeed -- and a
        # wall-clock implementation must fail, so the test discriminates rather
        # than passing because the child happened to exit.
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "waiting"
            release = Path(directory) / "release"
            # Bounded: a failed assertion above must not leave a grandchild
            # polling a deleted file for ever.
            child_code = (
                "import pathlib, time\n"
                "deadline = time.monotonic() + 30\n"
                "while not pathlib.Path(%r).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n" % (str(release),)
            )
            script = textwrap.dedent(
                """
                import pathlib, subprocess, sys
                sys.path.insert(0, %r)
                from agent_common import pausetime

                child = subprocess.Popen([sys.executable, "-c", %r])
                pathlib.Path(%r).write_text("waiting")
                sys.exit(pausetime.wait(child, 1.0))
                """
                % (str(HERE), child_code, str(marker))
            )
            proc = subprocess.Popen(
                [PYTHON, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertTrue(
                    _wait_for_marker(marker, proc), "the orchestrator never waited"
                )
                os.kill(proc.pid, signal.SIGSTOP)
                release.write_text("go")  # the child exits while we are stopped
                time.sleep(1.6)  # longer than the 1.0 s budget
                os.kill(proc.pid, signal.SIGCONT)
                self.assertEqual(proc.wait(timeout=10), 0, proc.stderr.read())
            finally:
                _reap(proc)

    def test_a_stopped_orchestrator_does_not_consume_the_communicate_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "waiting"
            release = Path(directory) / "release"
            # Bounded: a failed assertion above must not leave a grandchild
            # polling a deleted file for ever.
            child_code = (
                "import pathlib, time\n"
                "deadline = time.monotonic() + 30\n"
                "while not pathlib.Path(%r).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n" % (str(release),)
            )
            script = textwrap.dedent(
                """
                import pathlib, subprocess, sys
                sys.path.insert(0, %r)
                from agent_common import pausetime

                child = subprocess.Popen(
                    [sys.executable, "-c", %r],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                pathlib.Path(%r).write_text("waiting")
                pausetime.communicate(child, timeout=1.0)
                sys.exit(0)
                """
                % (str(HERE), child_code, str(marker))
            )
            proc = subprocess.Popen(
                [PYTHON, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertTrue(
                    _wait_for_marker(marker, proc), "the orchestrator never waited"
                )
                os.kill(proc.pid, signal.SIGSTOP)
                release.write_text("go")
                time.sleep(1.6)
                os.kill(proc.pid, signal.SIGCONT)
                self.assertEqual(proc.wait(timeout=10), 0, proc.stderr.read())
            finally:
                _reap(proc)

    def test_communicate_returns_output(self):
        proc = _spawn("import sys; print('hello'); print('world')")
        try:
            out, err = pausetime.communicate(proc, timeout=5)
            self.assertEqual(out, "hello\nworld\n")
            self.assertEqual(err, "")
        finally:
            _reap(proc)

    def test_communicate_delivers_input_larger_than_a_poll_slice(self):
        proc = subprocess.Popen(
            [
                PYTHON,
                "-c",
                "import sys, time; time.sleep(0.3); print(len(sys.stdin.read()))",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out, err = pausetime.communicate(proc, input="x" * 100000, timeout=5)
            self.assertEqual(out.strip(), "100000")
            self.assertEqual(err, "")
        finally:
            _reap(proc)

    def test_communicate_times_out_on_a_running_child(self):
        proc = _spawn("import time; time.sleep(5)")
        try:
            with self.assertRaises(subprocess.TimeoutExpired):
                pausetime.communicate(proc, timeout=0.3)
        finally:
            _reap(proc)

    def test_a_non_numeric_pid_still_builds_a_clock(self):
        # A Mock/fake Popen in a consumer test has no numeric pid; the sampler
        # must still work and the class must not raise.
        clock = pausetime.ActiveClock(object())
        try:
            self.assertGreaterEqual(clock.elapsed(), 0.0)
        finally:
            clock.close()

    def test_wait_accepts_a_fake_process_without_poll(self):
        class FakeProc:
            pid = None
            args = None

            def wait(self, timeout=None):
                return 0

        self.assertEqual(pausetime.wait(FakeProc(), 0.1), 0)

    def test_a_zero_timeout_means_no_deadline(self):
        proc = _spawn("import time; time.sleep(0.3); raise SystemExit(4)")
        try:
            self.assertEqual(pausetime.wait(proc, 0), 4)
        finally:
            _reap(proc)


if __name__ == "__main__":
    unittest.main()
