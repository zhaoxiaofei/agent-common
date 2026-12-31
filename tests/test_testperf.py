"""Tests for the shared test-runner speed helpers (``agent_common.testperf``)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_common import testperf


class TmpfsTests(unittest.TestCase):
    def test_dev_shm_is_recognized_as_tmpfs(self) -> None:
        """On Linux, /dev/shm is a tmpfs and the detector says so."""
        shm = Path("/dev/shm")
        if not shm.is_dir():
            self.skipTest("no /dev/shm on this box")
        if not os.access(shm, os.W_OK):
            self.skipTest("/dev/shm is not writable here")
        self.assertTrue(testperf.is_tmpfs(shm))

    def test_a_plain_directory_is_not_tmpfs(self) -> None:
        """A directory on the checkout's own filesystem is not a tmpfs."""
        with tempfile.TemporaryDirectory() as tmp:
            # The behaviour under test is the temp directory itself.  Checking
            # /dev/shm as well skipped a valid check when both were tmpfs and
            # failed when only TMPDIR was tmpfs.
            if testperf.is_tmpfs(Path(tmp)):
                self.skipTest("the temp directory is on a tmpfs on this box")
            self.assertFalse(testperf.is_tmpfs(Path(tmp)))

    def test_the_plain_directory_check_skips_only_on_its_own_path(self) -> None:
        """F32: a tmpfs TMPDIR skips, and a non-tmpfs /dev/shm does not fail it."""
        with mock.patch.object(testperf, "is_tmpfs", return_value=True):
            with self.assertRaises(unittest.SkipTest):
                TmpfsTests.test_a_plain_directory_is_not_tmpfs(self)
        with mock.patch.object(testperf, "is_tmpfs", return_value=False):
            TmpfsTests.test_a_plain_directory_is_not_tmpfs(self)

    def test_explicit_override_is_used_and_not_owned(self) -> None:
        """$<ENV> wins over tmpfs discovery, and the caller keeps the directory."""
        with tempfile.TemporaryDirectory() as tmp:
            wanted = Path(tmp) / "scratch"
            os.environ["TESTPERF_TMPDIR"] = str(wanted)
            try:
                root, owned = testperf.scratch_root("TESTPERF_TMPDIR")
            finally:
                os.environ.pop("TESTPERF_TMPDIR", None)
            self.assertEqual(root, wanted.resolve())
            self.assertFalse(owned)
            self.assertTrue(wanted.is_dir())

    def test_pointing_tmpdir_sets_every_variable(self) -> None:
        """TMPDIR/TMP/TEMP feed tempfile, so all three move together."""
        with tempfile.TemporaryDirectory() as tmp:
            wanted = Path(tmp) / "work"
            os.environ["TESTPERF_TMPDIR"] = str(wanted)
            saved = {k: os.environ.get(k) for k in ("TMPDIR", "TMP", "TEMP")}
            saved_tempdir = tempfile.tempdir
            try:
                root = testperf.point_tmpdir_at_scratch("TESTPERF_TMPDIR", "TESTPERF_KEEP")
                self.assertEqual(root, wanted.resolve())
                for name in ("TMPDIR", "TMP", "TEMP"):
                    self.assertEqual(os.environ[name], str(wanted.resolve()))
                self.assertEqual(tempfile.tempdir, str(wanted.resolve()))
            finally:
                os.environ.pop("TESTPERF_TMPDIR", None)
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                tempfile.tempdir = saved_tempdir


class DurationCacheTests(unittest.TestCase):
    def test_round_trip_and_median(self) -> None:
        """Two samples collapse to their median; a third shifts it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "durations.json"
            testperf.save_durations(path, {"a": 10.0, "b": 100.0})
            testperf.save_durations(path, {"a": 20.0})
            got = testperf.load_durations(path)
            self.assertEqual(got["a"], 15.0)
            self.assertEqual(got["b"], 100.0)

    def test_only_the_last_samples_are_kept(self) -> None:
        """The cache keeps a bounded window, so an old outlier ages out."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "durations.json"
            for value in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
                testperf.save_durations(path, {"a": value}, samples=3)
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["a"], [4.0, 5.0, 6.0])

    def test_a_one_sample_window_keeps_only_the_newest_value(self) -> None:
        """F02: ``samples=1`` must not retain the whole previous history."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "durations.json"
            for value in (1.0, 2.0, 3.0):
                testperf.save_durations(path, {"a": value}, samples=1)
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["a"], [3.0])

    def test_an_impossible_sample_window_is_rejected(self) -> None:
        """F02: a zero window has no meaningful "newest" value."""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                testperf.save_durations(Path(tmp) / "durations.json", {"a": 1.0}, samples=0)

    def test_non_finite_and_oversized_samples_are_ignored(self) -> None:
        """F03: a corrupt cache never aborts and never yields an infinite estimate."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "durations.json"
            path.write_text('{"a": [1e400]}', encoding="utf-8")
            self.assertEqual(testperf.load_durations(path), {})
            path.write_text('{"a": [' + "9" * 400 + "]}", encoding="utf-8")
            self.assertEqual(testperf.load_durations(path), {})
            testperf.save_durations(path, {"a": 1.0})
            self.assertEqual(testperf.load_durations(path), {"a": 1.0})
            testperf.save_durations(path, {"a": float("inf"), "b": float("nan")})
            self.assertEqual(testperf.load_durations(path), {"a": 1.0})

    def test_a_missing_or_broken_cache_is_empty(self) -> None:
        """A corrupt cache must never abort a run."""
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.json"
            self.assertEqual(testperf.load_durations(missing), {})
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            self.assertEqual(testperf.load_durations(broken), {})

    def test_dispatch_is_longest_first_with_unknown_last(self) -> None:
        """Known tasks descend by estimate; unknown ones keep their order at the end."""
        names = ["a.py", "b.py", "c.py", "d.py"]
        order = testperf.dispatch_order(names, {"a.py": 10.0, "b.py": 100.0, "c.py": 50.0})
        self.assertEqual(order, ["b.py", "c.py", "a.py", "d.py"])

    def test_dispatch_is_deterministic_for_equal_estimates(self) -> None:
        """Ties keep the input order (the runner passes it alphabetical), so runs agree."""
        names = ["z.py", "a.py", "m.py"]
        self.assertEqual(testperf.dispatch_order(names, {"z.py": 5.0, "a.py": 5.0, "m.py": 5.0}),
                         ["z.py", "a.py", "m.py"])

class DurationMedianOverflowTests(unittest.TestCase):
    def test_finite_large_samples_do_not_create_infinite_median(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durations.json"
            path.write_text(json.dumps({"x": [1.6e308, 1.7e308]}))
            self.assertAlmostEqual(testperf.load_durations(path)["x"] / 1e308, 1.65)
        self.assertEqual(testperf.median_of([5e-324, 5e-324]), 5e-324)


if __name__ == "__main__":
    unittest.main()
