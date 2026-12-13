"""The component manifest names every repository a copy was built from.

The manifest lives at the top level of the copy -- never inside a digest-covered
asset directory -- carries the per-copy U-ID, and is checked against git where
git exists.  These cases build real throwaway repositories; no network.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_common import components


def git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True, text=True, check=True,
    ).stdout


class ManifestTests(unittest.TestCase):
    def make_repo(self, directory: str) -> Path:
        root = Path(directory) / "repo"
        root.mkdir()
        git(root, "init", "-q")
        (root / "a.txt").write_text("a\n")
        git(root, "add", "a.txt")
        git(root, "commit", "-q", "-m", "first")
        return root

    def test_collect_names_the_root_and_its_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            rows = components.collect_components(root)
        self.assertEqual([row["path"] for row in rows], ["."])
        self.assertFalse(rows[0]["dirty"])
        self.assertRegex(rows[0]["commit"], r"^[0-9a-f]{40}$")

    def test_a_modified_file_makes_the_copy_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            (root / "a.txt").write_text("changed\n")
            rows = components.collect_components(root)
        self.assertTrue(rows[0]["dirty"])

    def test_a_non_git_directory_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(Exception) as caught:
                components.collect_components(Path(directory))
        self.assertIn("not a git work tree", str(caught.exception))

    def test_write_then_read_round_trips_and_keeps_the_copy_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            copy = Path(directory) / "copy"
            copy.mkdir()
            rows = components.collect_components(root)
            first = components.write_manifest(copy, rows)
            second = components.write_manifest(copy, rows)
            on_disk = components.read_manifest(copy)
        self.assertEqual(first["copy_id"], second["copy_id"])
        self.assertEqual(on_disk["copy_id"], first["copy_id"])
        self.assertEqual(on_disk["repos"][0]["commit"], rows[0]["commit"])

    def test_a_manifest_is_not_written_inside_agent_common(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            components.write_manifest(root, components.collect_components(root))
            written = sorted(p.name for p in root.iterdir() if p.is_file())
        self.assertIn(components.MANIFEST_NAME, written)
        self.assertFalse((root / "agent_common" / components.MANIFEST_NAME).exists())

    def test_manifest_problems_accepts_a_current_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            components.write_manifest(root, components.collect_components(root))
            self.assertEqual(components.manifest_problems(root), [])

    def test_manifest_problems_reports_a_stale_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            components.write_manifest(root, components.collect_components(root))
            (root / "a.txt").write_text("next\n")
            git(root, "commit", "-q", "-am", "second")
            problems = components.manifest_problems(root)
        self.assertTrue(any("the checkout is at" in problem for problem in problems), problems)

    def test_manifest_problems_reports_a_missing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            problems = components.manifest_problems(root)
        self.assertTrue(any("no repo-commits.json" in problem for problem in problems))

    def test_manifest_problems_reports_a_missing_copy_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            document = components.write_manifest(root, components.collect_components(root))
            document.pop("copy_id")
            (root / components.MANIFEST_NAME).write_text(json.dumps(document))
            problems = components.manifest_problems(root)
        self.assertTrue(any("copy_id" in problem for problem in problems), problems)

    def test_a_frozen_copy_has_nothing_to_compare_and_no_problems(self):
        import shutil

        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            components.write_manifest(root, components.collect_components(root))
            frozen = Path(directory) / "frozen"
            shutil.copytree(root, frozen, ignore=shutil.ignore_patterns(".git"))
            problems = components.manifest_problems(frozen)
        self.assertEqual(problems, [])

    def test_a_corrupt_manifest_raises_instead_of_reading_as_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_repo(directory)
            (root / components.MANIFEST_NAME).write_text("{not json")
            with self.assertRaises(Exception):
                components.read_manifest(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
