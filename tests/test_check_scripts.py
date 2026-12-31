"""Tests for the repository-level consistency check scripts."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_cross_repo_consistency
import check_llm_policy
import check_model_catalog


class CrossRepoProbeTests(unittest.TestCase):
    def _canonical_observation(self):
        observation = {}
        for model_id in check_cross_repo_consistency.CATALOGUE:
            observation[model_id] = {
                field: check_cross_repo_consistency.CATALOGUE[model_id].get(field)
                for field in check_cross_repo_consistency.expected_fields(model_id)
            }
        return observation

    def _run(self, observed):
        completed = mock.Mock(returncode=0, stdout="OK", stderr="")
        output = io.StringIO()
        with mock.patch.object(
            check_cross_repo_consistency.subprocess, "run", return_value=completed
        ), mock.patch.object(
            check_cross_repo_consistency, "probe", return_value=observed
        ):
            with contextlib.redirect_stdout(output):
                code = check_cross_repo_consistency.main()
        return code, output.getvalue()

    def test_a_probe_that_cannot_run_is_a_failed_check(self):
        code, output = self._run(None)
        self.assertEqual(code, 1)
        self.assertIn("gdp probe failed", output)
        self.assertNotIn("OK gdp", output)

    def test_a_missing_model_is_a_problem(self):
        observed = self._canonical_observation()
        del observed["deepseek-flash"]
        code, output = self._run(observed)
        self.assertEqual(code, 1)
        self.assertIn("missing model deepseek-flash", output)

    def test_a_missing_field_is_a_problem(self):
        observed = self._canonical_observation()
        del observed["qwen3.8-27b"]["max_tokens"]
        code, output = self._run(observed)
        self.assertEqual(code, 1)
        self.assertIn("qwen3.8-27b is missing max_tokens", output)

    def test_a_wrong_value_is_still_a_problem(self):
        observed = self._canonical_observation()
        observed["qwen3.8-27b"]["context_window"] = 1
        code, output = self._run(observed)
        self.assertEqual(code, 1)
        self.assertIn("catalog says", output)

    def test_a_complete_observation_passes(self):
        code, output = self._run(self._canonical_observation())
        self.assertEqual(code, 0)
        self.assertIn("OK gdp, paper-refine-eval and paper-refine", output)

    def test_a_catalog_without_the_optional_chat_cap_passes(self):
        catalogue = {
            model_id: dict(entry)
            for model_id, entry in check_cross_repo_consistency.CATALOGUE.items()
        }
        for entry in catalogue.values():
            entry.pop("chat_max_tokens", None)
        observed = {}
        for model_id, entry in catalogue.items():
            observation = {
                field: entry.get(field)
                for field in check_cross_repo_consistency.expected_fields(
                    model_id, catalogue
                )
            }
            # A probe still reports its adapter default even when the catalog
            # leaves the optional chat cap out.
            observation["chat_max_tokens"] = None
            observed[model_id] = observation
        completed = mock.Mock(returncode=0, stdout="OK", stderr="")
        output = io.StringIO()
        with mock.patch.object(
            check_cross_repo_consistency,
            "_read_catalogue",
            return_value=(catalogue, ""),
        ), mock.patch.object(
            check_cross_repo_consistency.subprocess, "run", return_value=completed
        ), mock.patch.object(
            check_cross_repo_consistency, "probe", return_value=observed
        ):
            with contextlib.redirect_stdout(output):
                code = check_cross_repo_consistency.main()
        self.assertEqual(code, 0, output.getvalue())
        self.assertIn("OK gdp, paper-refine-eval and paper-refine", output.getvalue())

    def test_a_malformed_catalog_is_reported_by_main_not_at_import(self):
        for text, message in (
            ("[]", "not a JSON object"),
            ("{", "cannot read catalog"),
        ):
            with self.subTest(text=text):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                path = Path(directory.name) / "model_catalog.json"
                path.write_text(text, encoding="utf-8")
                output = io.StringIO()
                # Isolate main() from the sibling-checkout checks: in a
                # standalone checkout their missing copies also print FAIL,
                # which made the old assertion pass on the unfixed checker.
                completed = mock.Mock(returncode=0, stdout="OK", stderr="")
                with mock.patch.object(
                    check_cross_repo_consistency, "CATALOG", path
                ), mock.patch.object(
                    check_cross_repo_consistency.subprocess,
                    "run",
                    return_value=completed,
                ):
                    with contextlib.redirect_stdout(output):
                        try:
                            code = check_cross_repo_consistency.main()
                        except Exception as exc:  # pragma: no cover - the bug
                            self.fail(
                                "checker crashed: %s: %s"
                                % (type(exc).__name__, exc)
                            )
                self.assertEqual(code, 1)
                self.assertIn(message, output.getvalue())

    def test_importing_a_malformed_catalog_does_not_crash(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "agent_common").mkdir()
        (root / "agent_common" / "model_catalog.json").write_text(
            "[]", encoding="utf-8"
        )
        shutil.copy(
            Path(check_cross_repo_consistency.__file__),
            root / "check_cross_repo_consistency.py",
        )
        completed = subprocess.run(
            [sys.executable, "-c", "import check_cross_repo_consistency"],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class ModelCatalogCheckTests(unittest.TestCase):
    def _document(self):
        return json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )

    def _run(self, document):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_model_catalog, "CANONICAL", path
        ), mock.patch.object(check_model_catalog, "COPIES", []):
            with contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        return code, output.getvalue()

    def test_a_catalog_missing_an_expected_model_fails(self):
        document = self._document()
        document["models"] = [
            entry
            for entry in document["models"]
            if entry["id"] != "qwen3.8-27b"
        ]
        code, output = self._run(document)
        self.assertEqual(code, 1)
        self.assertIn("missing expected model id qwen3.8-27b", output)

    def test_a_catalog_with_an_extra_model_fails(self):
        document = self._document()
        extra = json.loads(json.dumps(document["models"][0]))
        extra["id"] = "extra-model"
        extra["name"] = "extra-model"
        document["models"].append(extra)
        code, output = self._run(document)
        self.assertEqual(code, 1)
        self.assertIn("unexpected model id extra-model", output)

    def test_the_canonical_catalog_passes(self):
        code, output = self._run(self._document())
        self.assertEqual(code, 0)
        self.assertIn("OK 7 models", output)

    def test_a_non_object_catalog_fails_instead_of_crashing(self):
        for document in ([], 3, "text"):
            with self.subTest(document=document):
                code, output = self._run(document)
                self.assertEqual(code, 1)
                self.assertIn("FAIL", output)
                self.assertIn("not a JSON object", output)

    def test_invalid_catalog_json_fails_instead_of_crashing(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text("{", encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_model_catalog, "CANONICAL", path
        ), mock.patch.object(check_model_catalog, "COPIES", []):
            with contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read canonical catalog", output.getvalue())

    def test_boolean_capacities_are_rejected(self):
        document = self._document()
        for entry in document["models"]:
            if entry["id"] == "deepseek-flash":
                entry["context_window"] = 2
                entry["max_tokens"] = True
                entry["chat_max_tokens"] = True
        code, output = self._run(document)
        self.assertEqual(code, 1)
        self.assertIn("bad max_tokens True", output)
        self.assertIn("bad chat_max_tokens True", output)

    def test_a_malformed_entry_is_reported_instead_of_crashing(self):
        document = self._document()
        entries = (
            None,
            "x",
            {"id": ["x"]},
            {"id": {"x": 1}},
            {"id": 1},
            {"id": ""},
        )
        for entry in entries:
            with self.subTest(entry=entry):
                document["models"] = [entry]
                code, output = self._run(document)
                self.assertEqual(code, 1)
                self.assertNotIn("Traceback", output)
                if isinstance(entry, dict):
                    self.assertIn("bad model id", output)
                else:
                    self.assertIn("not an object", output)


class LlmPolicyCheckTests(unittest.TestCase):
    def test_a_missing_adapter_in_an_initialized_checkout_fails(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "paper-refine").mkdir()
        output = io.StringIO()
        with mock.patch.object(check_llm_policy, "ROOT", root), mock.patch.object(
            check_llm_policy, "COPIES", ()
        ):
            with contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        self.assertEqual(code, 1)
        self.assertIn("missing adapter", output.getvalue())


class LlmPolicyRuntimeValidationTests(unittest.TestCase):
    def _checkout(self, mutate_policy=None, module_text=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        canonical = root / "agent_common"
        canonical.mkdir()
        shutil.copy(check_llm_policy.CANONICAL_JSON, canonical / "llm_policy.json")
        if mutate_policy is not None:
            document = json.loads(
                (canonical / "llm_policy.json").read_text(encoding="utf-8")
            )
            mutate_policy(document)
            (canonical / "llm_policy.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        (canonical / "llm_retry.py").write_text(
            module_text
            if module_text is not None
            else check_llm_policy.CANONICAL_MODULE.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return root, canonical

    def _run(self, root, canonical):
        output = io.StringIO()
        with mock.patch.object(check_llm_policy, "ROOT", root), mock.patch.object(
            check_llm_policy, "CANONICAL_DIR", canonical
        ), mock.patch.object(
            check_llm_policy, "CANONICAL_JSON", canonical / "llm_policy.json"
        ), mock.patch.object(
            check_llm_policy, "CANONICAL_MODULE", canonical / "llm_retry.py"
        ), mock.patch.object(
            check_llm_policy, "COPIES", ()
        ):
            with contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        return code, output.getvalue()

    def test_a_syntactically_invalid_module_fails_the_check(self):
        root, canonical = self._checkout(
            module_text="this is not valid python !!!\n"
        )
        code, output = self._run(root, canonical)
        self.assertEqual(code, 1)
        self.assertIn("not importable Python", output)

    def test_a_policy_the_runtime_rejects_fails_the_check(self):
        def mutate(document):
            document["retry"]["jitter_ratio"] = -1

        root, canonical = self._checkout(mutate_policy=mutate)
        code, output = self._run(root, canonical)
        self.assertEqual(code, 1)
        self.assertIn("runtime rejects this policy", output)

    def test_a_rejected_value_does_not_crash_the_derived_schedule(self):
        def mutate(document):
            document["retry"]["initial_delay_seconds"] = "abc"

        root, canonical = self._checkout(mutate_policy=mutate)
        code, output = self._run(root, canonical)
        self.assertEqual(code, 1)
        self.assertIn("runtime rejects this policy", output)
        self.assertNotIn("Traceback", output)


class LlmPolicyDocumentShapeTests(unittest.TestCase):
    def _run_text(self, text):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "llm_policy.json"
        path.write_text(text, encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_llm_policy, "CANONICAL_JSON", path
        ), mock.patch.object(check_llm_policy, "COPIES", ()):
            with contextlib.redirect_stdout(output):
                try:
                    code = check_llm_policy.main()
                except Exception as exc:  # pragma: no cover - the bug itself
                    self.fail("checker crashed: %s: %s" % (type(exc).__name__, exc))
        return code, output.getvalue()

    def test_a_non_object_policy_fails_instead_of_crashing(self):
        for text in ("[]", "3"):
            with self.subTest(text=text):
                code, output = self._run_text(text)
                self.assertEqual(code, 1)
                self.assertIn("not a JSON object", output)

    def test_invalid_policy_json_fails_instead_of_crashing(self):
        code, output = self._run_text("{")
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read canonical policy", output)


class PolicyDocumentationTests(unittest.TestCase):
    def test_the_description_does_not_claim_generated_per_checkout_copies(self):
        document = json.loads(
            check_llm_policy.CANONICAL_JSON.read_text(encoding="utf-8")
        )
        description = document["description"]
        self.assertNotIn("copies beside each checkout are generated", description)
        self.assertIn("submodule", description)
        script = (
            check_llm_policy.CANONICAL_JSON.parent.parent
            / "sync_llm_policy.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'git -C "$checkout" submodule update --init --recursive agent-common',
            script,
        )
        self.assertNotIn("cp ", script)


class TestGrowthCheckerTests(unittest.TestCase):
    """The suite's shape is checked, not its size: a new run-named file fails."""

    def test_measure_counts_the_real_suite(self):
        import check_test_growth

        stats = check_test_growth.measure()
        self.assertGreaterEqual(stats["modules"], 20)
        self.assertGreaterEqual(stats["cases"], 500)
        self.assertGreater(stats["lines"], 5000)

    def test_the_current_tree_has_no_unexpected_run_module(self):
        import check_test_growth

        self.assertEqual(check_test_growth.unexpected_run_modules(), [])
        self.assertEqual(check_test_growth.root_level_tests(), [])

    def test_a_new_dated_run_module_is_refused(self):
        import check_test_growth

        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory)
            (tests / "test_fix_bugs_verified_20270101.py").write_text("")
            (tests / "test_recovery_signal.py").write_text("")
            self.assertEqual(
                check_test_growth.unexpected_run_modules(tests),
                ["test_fix_bugs_verified_20270101.py"],
            )

    def test_the_topic_regression_module_is_not_run_named(self):
        import check_test_growth

        self.assertFalse(check_test_growth.is_run_named(Path("test_fix_bugs_regressions.py")))
        self.assertTrue(
            check_test_growth.is_run_named(Path("test_fix_bugs_verified_20261125.py"))
        )


class RepoManifestCheckerTests(unittest.TestCase):
    """The checker skips a plain checkout and fails a stale manifest."""

    def _run(self, root):
        import check_repo_commits

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = check_repo_commits.main(["--root", str(root)])
        return code, output.getvalue()

    def test_a_plain_checkout_is_a_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            code, output = self._run(directory)
        self.assertEqual(code, 0)
        self.assertIn("not a frozen copy", output)

    def test_a_stale_manifest_fails(self):
        from agent_common import components
        import check_repo_commits  # noqa: F401  (imported for the checker's path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("a\n")
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e",
                 "init", "-q"], check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e",
                 "add", "a.txt"], check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e",
                 "commit", "-q", "-m", "one"], check=True,
            )
            components.write_manifest(root, components.collect_components(root))
            (root / "a.txt").write_text("b\n")
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e",
                 "commit", "-q", "-am", "two"], check=True,
            )
            code, output = self._run(root)
        self.assertEqual(code, 1)
        self.assertIn("the checkout is at", output)



class ManifestCheckerRobustnessTests(unittest.TestCase):
    """A malformed manifest is a controlled FAIL, not a traceback."""

    def _run(self, argv):
        import check_repo_commits

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = check_repo_commits.main(argv)
        return code, output.getvalue()

    def test_a_structurally_invalid_manifest_fails_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "repo-commits.json").write_text(
                json.dumps({"repos": []}), encoding="utf-8"
            )
            code, output = self._run(["--root", str(root)])
        self.assertEqual(code, 1)
        self.assertIn("FAIL", output)
        self.assertIn("copy_id", output)

    def test_the_default_root_reads_the_manifest_one_level_up(self):
        import check_repo_commits

        with tempfile.TemporaryDirectory() as directory:
            copy_root = Path(directory) / "copy"
            (copy_root / "agent-common").mkdir(parents=True)
            (copy_root / "repo-commits.json").write_text(
                json.dumps({
                    "copy_id": "abc123",
                    "repos": [{"path": ".", "commit": "a" * 40, "dirty": False}],
                }), encoding="utf-8"
            )
            with mock.patch.object(
                check_repo_commits, "ROOT", copy_root / "agent-common"
            ):
                code, output = self._run([])
        self.assertEqual(code, 0)
        self.assertIn("read (copy_id abc123", output)

    def test_a_nonexistent_root_fails_instead_of_checking_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "misspelled"
            code, output = self._run(["--root", str(missing)])
        self.assertEqual(code, 1)
        self.assertIn("not an existing directory", output)

    def test_a_broken_git_is_a_fail_line_not_a_traceback(self):
        import check_repo_commits

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "repo-commits.json").write_text(
                json.dumps({"copy_id": "abc123", "repos": []}), encoding="utf-8"
            )
            with mock.patch.object(
                check_repo_commits.components,
                "is_git_work_tree",
                side_effect=RuntimeError("git is not installed"),
            ):
                code, output = self._run(["--root", str(root)])
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot compare the manifest", output)


class ScratchCollectionTests(unittest.TestCase):
    """The Makefile's ``.tmp`` fallback is ignored by pytest collection (F07)."""

    def _load_conftest(self):
        path = Path(__file__).resolve().parents[1] / "conftest.py"
        spec = importlib.util.spec_from_file_location("repo_conftest", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_the_dot_tmp_scratch_root_is_ignored_when_named_explicitly(self):
        conftest = self._load_conftest()
        probe = Path(__file__).resolve().parents[1] / ".tmp" / "pytest-copy"
        self.assertIn(".tmp", conftest._RUN_ROOTS)
        self.assertTrue(conftest.pytest_ignore_collect(probe, None))


@unittest.skipUnless(shutil.which("make"), "make is not installed")
class MakefileScratchTests(unittest.TestCase):
    """The test target creates one quoted scratch dir, lazily, and cleans it (F27/F29)."""

    ROOT = Path(__file__).resolve().parents[1]
    TRUE = shutil.which("true")

    def _make(self, *args, path=None):
        env = dict(os.environ)
        env["TMPDIR"] = "/tmp"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if path is not None:
            env["PATH"] = str(path) + os.pathsep + env.get("PATH", "")
        return subprocess.run(
            [shutil.which("make"), *args],
            cwd=str(self.ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def _fake_mktemp(self, directory):
        real = shutil.which("mktemp")
        self.assertIsNotNone(real)
        log = directory / "calls.log"
        script = directory / "mktemp"
        # The Makefile pins ``TMPDIR=/tmp`` for its mktemp call, so a sandbox
        # with a read-only /tmp would never create the directory (R01).  Give
        # the real tool a writable root owned by this test instead; the
        # auto-created directory is still removed by the recipe's trap.
        root = directory / "mktemp-root"
        root.mkdir()
        script.write_text(
            "#!/bin/sh\n"
            "dir=$(%s -d -p %s)\n"
            "printf '%%s\\n' \"$dir\" >> %s\n"
            "printf '%%s\\n' \"$dir\"\n"
            % (shlex.quote(real), shlex.quote(str(root)), shlex.quote(str(log))),
            encoding="utf-8",
        )
        script.chmod(0o755)
        return log

    def test_a_spaced_scratch_path_is_created(self):
        if self.TRUE is None:
            self.skipTest("no true(1)")
        with tempfile.TemporaryDirectory() as directory:
            spaced = Path(directory) / "space dir"
            completed = self._make(
                "test", "PYTHON=%s" % self.TRUE, "TEST_TMPDIR=%s" % spaced
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(spaced.is_dir())

    def test_unrelated_targets_do_not_create_a_scratch_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            log = self._fake_mktemp(directory)
            for target in ("version", "clean"):
                completed = self._make("-n", target, path=directory)
                self.assertEqual(completed.returncode, 0, completed.stderr)
            if log.exists():
                self.fail(log.read_text())

    def test_an_auto_created_scratch_directory_is_removed(self):
        if self.TRUE is None:
            self.skipTest("no true(1)")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            log = self._fake_mktemp(directory)
            completed = self._make(
                "test", "PYTHON=%s" % self.TRUE, "TEST_TMPDIR=", path=directory
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            created = [line for line in log.read_text().splitlines() if line]
            self.assertEqual(len(created), 1, created)
            self.assertFalse(Path(created[0]).exists(), created[0])



class DiagnosticUrlRedactionTests(unittest.TestCase):
    """F04: diagnostics must not print credentials embedded in query values."""

    def test_embedded_credentials_in_query_values_are_scrubbed(self):
        redactors = (
            ("catalog", check_model_catalog._redacted_url),
            ("cross", check_cross_repo_consistency._redacted),
        )
        for value in (
            "https://host:99999/v1?redirect=api_key=SECRET",
            "https:///v1?redirect=api_key=SECRET",
        ):
            for name, redactor in redactors:
                with self.subTest(value=value, redactor=name):
                    rendered = redactor(value)
                    self.assertIsInstance(rendered, str)
                    self.assertNotIn("SECRET", rendered)


class MakefileReadOnlyChecksTests(unittest.TestCase):
    """F12: the checks target must compile in memory, not write __pycache__."""

    def test_checks_succeeds_on_a_read_only_tree_without_bytecode(self):
        make = shutil.which("make")
        if make is None:
            self.skipTest("make is not installed")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory) / "agent-common"
            tree.mkdir()
            shutil.copy2(root / "Makefile", tree / "Makefile")
            (tree / "agent_common").mkdir()
            (tree / "agent_common" / "__init__.py").write_text(
                "VALUE = 1\n", encoding="utf-8"
            )
            (tree / "tests").mkdir()
            (tree / "tests" / "test_sample.py").write_text(
                "import unittest\n"
                "class Sample(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            for script in (
                "check_model_catalog.py",
                "check_llm_policy.py",
                "check_test_growth.py",
                "check_repo_commits.py",
            ):
                (tree / script).write_text(
                    "import sys\nsys.exit(0)\n", encoding="utf-8"
                )
            paths = [tree, *tree.rglob("*")]
            for path in paths:
                path.chmod(path.stat().st_mode & ~0o222)
            try:
                env = dict(os.environ)
                env["TMPDIR"] = "/tmp"
                completed = subprocess.run(
                    [make, "-C", str(tree), "checks"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            finally:
                for path in reversed(paths):
                    path.chmod(path.stat().st_mode | 0o200)
            self.assertEqual(
                completed.returncode,
                0,
                completed.stdout + completed.stderr,
            )
            self.assertFalse((tree / "agent_common" / "__pycache__").exists())

    def test_checks_do_not_write_bytecode_into_a_writable_checkout(self):
        make = shutil.which("make")
        if make is None:
            self.skipTest("make is not installed")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory) / "agent-common"
            tree.mkdir()
            shutil.copy2(root / "Makefile", tree / "Makefile")
            (tree / "agent_common").mkdir()
            (tree / "agent_common" / "__init__.py").write_text(
                "VALUE = 1\n", encoding="utf-8"
            )
            (tree / "tests").mkdir()
            (tree / "tests" / "test_sample.py").write_text(
                "import unittest\n"
                "class Sample(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            (tree / "check_model_catalog.py").write_text(
                "import sys\n"
                "import agent_common\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            for script in (
                "check_llm_policy.py",
                "check_test_growth.py",
                "check_repo_commits.py",
            ):
                (tree / script).write_text(
                    "import sys\nsys.exit(0)\n", encoding="utf-8"
                )
            env = dict(os.environ)
            env.pop("PYTHONDONTWRITEBYTECODE", None)
            env["TMPDIR"] = "/tmp"
            completed = subprocess.run(
                [make, "-C", str(tree), "checks"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                completed.returncode,
                0,
                completed.stdout + completed.stderr,
            )
            self.assertEqual(
                list(tree.rglob("__pycache__")),
                [],
                "make checks wrote bytecode into the checkout",
            )


class _Fixes20261215TestGrowthTests(unittest.TestCase):
    """Regression test for the 2026-12-15 verified test-growth finding."""

    def test_run_named_module_under_a_scratch_named_subdirectory_is_reported(self):
        import check_test_growth

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "tests" / "tmp"
            nested.mkdir(parents=True)
            (nested / "test_fix_bugs_verified_20270101.py").write_text(
                "def test_x(): pass\n", encoding="utf-8"
            )
            self.assertEqual(
                check_test_growth.unexpected_run_modules(root / "tests"),
                ["tmp/test_fix_bugs_verified_20270101.py"],
            )


class _VerifiedCheckScriptFixes20261227Tests(unittest.TestCase):
    """Regression cases for the 2026-12-27 verified checker/catalog findings."""

    def test_measure_counts_async_and_class_tests_not_nested_helpers(self):
        import check_test_growth

        fixtures = (
            (
                "async",
                "class T:\n    async def test_a(self): pass\n",
                1,
            ),
            (
                "nested",
                "class T:\n    def test_b(self):\n"
                "        def test_inner(): pass\n",
                1,
            ),
            (
                "module",
                "async def test_top(): pass\n",
                1,
            ),
        )
        for name, text, expected in fixtures:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "test_x.py").write_text(
                    text, encoding="utf-8"
                )
                self.assertEqual(
                    check_test_growth.measure(Path(directory))["cases"],
                    expected,
                )

    def test_readable_text_documents_and_returns_none_sentinel(self):
        import check_test_growth

        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "test_bad.py"
            bad.write_bytes(b"\xff\xfe")
            self.assertIsNone(check_test_growth._readable_text(bad))
            self.assertIn(
                "``None``", check_test_growth._readable_text.__doc__ or ""
            )
            self.assertEqual(
                check_test_growth.unreadable_modules(Path(directory)),
                ["test_bad.py"],
            )

    def test_catalog_overlay_rejects_whitespace_host_and_missing_evidence(self):
        from agent_common import catalog, model_runtime

        base = json.loads(
            Path("agent_common/model_catalog.json").read_text(encoding="utf-8")
        )
        mapping = {
            "qwen38-27b": "qwen3.8-27b",
            "dots3-note-preview": "dots3-note-prev",
            "deepseek-flash": "deepseek-flash",
            "gpt-sol": "gpt-6.1-sol",
            "claude-opus": "claude-opus-5-5",
        }
        table = {
            key: {"id": ident, "context_window": 1, "max_tokens": 1}
            for key, ident in mapping.items()
        }
        for label, mutate in (
            (
                "host",
                lambda entry: entry.__setitem__(
                    "base_url", "https://bad host/v1"
                ),
            ),
            (
                "evidence",
                lambda entry: entry.pop("default_reasoning_evidence", None),
            ),
        ):
            document = json.loads(json.dumps(base))
            for entry in document["models"]:
                if entry["id"] == "qwen3.8-27b":
                    mutate(entry)
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "c.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(model_runtime.ConfigError):
                    catalog.overlay_catalog(
                        {key: dict(value) for key, value in table.items()},
                        path,
                        missing_is_fatal=True,
                    )


if __name__ == "__main__":
    unittest.main()
