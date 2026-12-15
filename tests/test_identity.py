"""The package identity a run records, and the cases where it must say "unknown".

A frozen copy of this package is routinely dropped inside another repository's
working tree.  Plain ``git -C`` then answers with *that* repository's HEAD, which
is a false attribution -- worse than "unknown", because a run record would name a
commit that never contained this code.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_common import describe

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "agent_common"


@contextlib.contextmanager
def _nested_copy():
    """A copy of the package nested inside a synthetic outer git work tree.

    The scratch directory is a normal temporary directory (honouring the
    configured TMPDIR/TEST_TMPDIR), never ``REPO/.tmp`` inside the checkout.
    """
    with tempfile.TemporaryDirectory() as directory:
        outer = Path(directory) / "outer"
        outer.mkdir()
        subprocess.run(
            ["git", "-C", str(outer), "init", "-q"],
            capture_output=True,
            text=True,
            check=True,
        )
        # The outer work tree must have a real HEAD commit; otherwise a
        # regression that attributes the enclosing repository to this copy
        # would still answer "unknown" and the negative test would pass.
        subprocess.run(
            [
                "git",
                "-C",
                str(outer),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.com",
                "commit",
                "--allow-empty",
                "-q",
                "-m",
                "init",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        package = outer / "nested" / "agent_common"
        package.mkdir(parents=True)
        for name in ("__init__.py", "VERSION"):
            shutil.copy2(PACKAGE / name, package / name)
        yield directory, package

#: Identity overrides a caller (or CI) may have exported.  The negative cases below
#: assert an unknown commit, so they must run without the parent's override: a test
#: that inherited ``AGENT_COMMON_COMMIT`` failed only when the caller exported it.
_IDENTITY_ENV = ("AGENT_COMMON_COMMIT", "AGENT_COMMON_DIRTY")


def _child_env(**overrides: str) -> dict:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _IDENTITY_ENV
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(overrides)
    return env


class DescribeTests(unittest.TestCase):
    def test_the_record_is_json_safe_and_names_the_version(self):
        record = describe()
        self.assertEqual(json.loads(json.dumps(record)), record)
        self.assertEqual(record["name"], "agent-common")
        self.assertTrue(str(record["version"]))
        self.assertIn(
            record["source"], {"env", "file", "git", "unknown"}
        )

    def test_the_nested_copy_fixture_has_a_committed_outer_work_tree(self):
        """The negative identity test needs an outer HEAD it could falsely claim."""
        with _nested_copy() as (_directory, package):
            outer = package.parents[1]
            completed = subprocess.run(
                ["git", "-C", str(outer), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertRegex(completed.stdout.strip(), r"^[0-9a-f]{40}$")

    def test_a_nested_copy_reports_an_unknown_commit(self):
        """A copy inside another work tree must not claim the outer HEAD."""
        with _nested_copy() as (_directory, package):
            directory = str(package.parent)
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env=_child_env(),
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "unknown")
        self.assertEqual(record["source"], "unknown")

    def test_an_explicit_commit_environment_variable_wins(self):
        with _nested_copy() as (_directory, package):
            directory = str(package.parent)
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env=_child_env(AGENT_COMMON_COMMIT="a" * 40),
            )
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "a" * 40)
        self.assertEqual(record["source"], "env")


class ExportedOverrideTests(unittest.TestCase):
    """The negative cases are green when the caller exported an identity (F05)."""

    def test_the_unknown_commit_cases_ignore_an_exported_override(self):
        env = {
            **os.environ,
            "AGENT_COMMON_COMMIT": "b" * 40,
            "AGENT_COMMON_DIRTY": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for test in (
            "tests.test_identity.DescribeTests."
            "test_a_nested_copy_reports_an_unknown_commit",
            "tests.test_identity.CommitFileTests."
            "test_a_whitespace_only_commit_file_is_unknown",
        ):
            with self.subTest(test=test):
                completed = subprocess.run(
                    [sys.executable, "-m", "unittest", test],
                    cwd=str(REPO),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)


class SharedErrorTaxonomyTests(unittest.TestCase):
    """The shared ConfigError keeps its host's hierarchy across the split."""

    def test_the_class_is_the_one_the_runtime_exports(self):
        from agent_common import errors, model_runtime

        self.assertIs(model_runtime.ConfigError, errors.ConfigError)

    def test_the_helper_follows_a_host_rebinding(self):
        from agent_common import errors, model_runtime

        class HostError(Exception):
            pass

        original = model_runtime.ConfigError
        model_runtime.ConfigError = HostError
        try:
            self.assertIsInstance(errors.config_error("x"), HostError)
        finally:
            model_runtime.ConfigError = original
        self.assertIsInstance(errors.config_error("x"), errors.ConfigError)

    def test_a_resolution_error_is_that_class(self):
        from agent_common import model_runtime

        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.resolve_agent_selection(model="no-such-model")


class CommitFileTests(unittest.TestCase):
    """A COMMIT file is provenance only when it holds a commit id."""

    def test_a_whitespace_only_commit_file_is_unknown(self):
        with _nested_copy() as (_directory, package):
            directory = str(package.parent)
            (package / "COMMIT").write_text("  \n", encoding="utf-8")
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True,
                env=_child_env(),
            )
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "unknown")
        self.assertEqual(record["source"], "unknown")



class _Fixes20261215VersionTests(unittest.TestCase):
    """Regression test for the 2026-12-15 non-UTF8 VERSION finding."""

    def test_a_non_utf8_version_file_falls_back_to_zero(self):
        import subprocess
        import sys

        package = Path(__file__).resolve().parents[1] / "agent_common"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "agent_common"
            target.mkdir()
            shutil.copy2(package / "__init__.py", target / "__init__.py")
            (target / "VERSION").write_bytes(b"\xff\xfe0.9")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import sys; sys.path.insert(0, %r); import agent_common; "
                    "print(agent_common.VERSION)" % directory,
                ],
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "0.0.0")


if __name__ == "__main__":
    unittest.main()
