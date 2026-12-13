"""The package identity a run records, and the cases where it must say "unknown".

A frozen copy of this package is routinely dropped inside another repository's
working tree.  Plain ``git -C`` then answers with *that* repository's HEAD, which
is a false attribution -- worse than "unknown", because a run record would name a
commit that never contained this code.
"""

from __future__ import annotations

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


class DescribeTests(unittest.TestCase):
    def test_the_record_is_json_safe_and_names_the_version(self):
        record = describe()
        self.assertEqual(json.loads(json.dumps(record)), record)
        self.assertEqual(record["name"], "agent-common")
        self.assertTrue(str(record["version"]))
        self.assertIn(
            record["source"], {"env", "file", "git", "unknown"}
        )

    def test_a_nested_copy_reports_an_unknown_commit(self):
        """A copy inside another work tree must not claim the outer HEAD."""
        scratch = REPO / ".tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(scratch)) as directory:
            package = Path(directory) / "agent_common"
            package.mkdir()
            for name in ("__init__.py", "VERSION"):
                shutil.copy2(PACKAGE / name, package / name)
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "unknown")
        self.assertEqual(record["source"], "unknown")

    def test_an_explicit_commit_environment_variable_wins(self):
        scratch = REPO / ".tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(scratch)) as directory:
            package = Path(directory) / "agent_common"
            package.mkdir()
            for name in ("__init__.py", "VERSION"):
                shutil.copy2(PACKAGE / name, package / name)
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "AGENT_COMMON_COMMIT": "a" * 40,
                },
            )
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "a" * 40)
        self.assertEqual(record["source"], "env")


if __name__ == "__main__":
    unittest.main()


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
        scratch = REPO / ".tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(scratch)) as directory:
            package = Path(directory) / "agent_common"
            package.mkdir()
            for name in ("__init__.py", "VERSION"):
                shutil.copy2(PACKAGE / name, package / name)
            (package / "COMMIT").write_text("  \n", encoding="utf-8")
            code = (
                "import sys, json; sys.path.insert(0, %r); import agent_common; "
                "print(json.dumps(agent_common.describe()))" % (directory,)
            )
            completed = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        record = json.loads(completed.stdout)
        self.assertEqual(record["commit"], "unknown")
        self.assertEqual(record["source"], "unknown")
