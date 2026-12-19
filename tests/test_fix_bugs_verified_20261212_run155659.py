"""Regression tests for the verified findings of run 20261212-155659.

Each test class names the finding it proves.  The failure mode is described in
the test docstring so a later reader can tell a regression from a changed
contract.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import check_cross_repo_consistency
from agent_common import llm_retry, model_runtime, recovery


class CrossFamilyRawModelTests(unittest.TestCase):
    """F01: a known raw model from another family is refused, not re-provided."""

    def test_dsh_refuses_a_cross_family_raw_model(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.dsh_patch_text(selection, raw_model="deepseek-flash")

    def test_codex_and_claude_refuse_a_cross_family_raw_model(self):
        qwen = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.codex_provider_args(qwen, raw_model="deepseek-flash")
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.claude_environment(qwen, raw_model="gpt-6.1-sol")

    def test_a_same_family_raw_model_is_still_accepted(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        patch = model_runtime.dsh_patch_text(selection, raw_model="qwen38-27b")
        self.assertIn("provider: qwen", patch)
        self.assertIn('model: "qwen38-27b"', patch)


class RunDirectoryCollectionTests(unittest.TestCase):
    """F04: naming a run directory explicitly still collects copied suites."""

    def test_pytest_ignores_an_explicitly_named_run_directory(self):
        if importlib.util.find_spec("pytest") is None:
            self.skipTest("pytest is not installed")
        root = Path(__file__).resolve().parents[1]
        # ``debug_runs/`` is git-ignored: a clean checkout has none, and passing
        # the literal path makes pytest exit 4 ("file or directory not found"),
        # which is neither 0 nor 5.  The copy-collection hazard this proves only
        # exists where a run directory exists.
        if not (root / "debug_runs").is_dir():
            self.skipTest("no debug_runs directory in this checkout")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--collect-only",
                "-q",
                "debug_runs",
            ],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        # pytest 5 is "no tests collected"; 2 was the collection-error exit.
        self.assertIn(completed.returncode, (0, 5), completed.stdout + completed.stderr)
        self.assertNotIn("errors during collection", completed.stderr + completed.stdout)


class ThresholdOutcomeTests(unittest.TestCase):
    """F06: a policy stop is persisted with outcome ``terminated``."""

    def test_threshold_stop_is_recorded_as_terminated(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "run")
            journal.start()
            controller = recovery.RecoveryController(
                run_id="run",
                policy=recovery.FailurePolicy(recovery.TIER_WARNING),
                journal=journal,
                logger=lambda line: None,
            )
            with self.assertRaises(recovery.ThresholdExceeded):
                controller.emit(
                    recovery.Diagnostic(recovery.TIER_ERROR, "X", "op", "boom"),
                    recovery_action="none",
                )
            line = (Path(directory) / "rec" / "recovery.jsonl").read_text(
                encoding="utf-8"
            ).strip().splitlines()[-1]
            record = json.loads(line)
        self.assertEqual(record["outcome"], "terminated")
        self.assertTrue(record["human_review"])


class EventIdReuseTests(unittest.TestCase):
    """F07: a reassigned event id carries the matching sequence."""

    def test_reused_event_id_gets_the_new_sequence(self):
        base = {
            "run_id": "run",
            "timestamp": "t",
            "code": "X",
            "tier": 3,
            "operation": "op",
            "failure": "f",
            "recovery_action": "a",
            "attempt": 1,
            "max_attempts": 1,
            "outcome": "recorded",
        }
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "run")
            journal.start()
            journal.append(dict(base, event_id="run-0003", sequence=3))
            journal.append(dict(base, event_id="run-0002", sequence=2))
            journal.append(dict(base, event_id="run-0002", sequence=2))
            records = [(item["event_id"], item["sequence"]) for item in journal.records()]
        self.assertEqual(records, [("run-0002", 2), ("run-0003", 3), ("run-0004", 4)])


class BareUserinfoRedactionTests(unittest.TestCase):
    """F09: a no-path/query bare-userinfo endpoint is redacted."""

    def test_recovery_masks_a_no_path_bare_userinfo_endpoint(self):
        for value in ("user:pw@host", "user:pw@host:8080", "user:pw@host?x=1"):
            with self.subTest(value=value):
                rendered = recovery.redact_text("connect " + value + " failed")
                self.assertNotIn("pw", rendered)
        self.assertNotIn("pw", json.dumps(recovery.redact_value({"endpoint": "user:pw@host"})))

    def test_cross_repo_probe_text_masks_a_bare_userinfo_endpoint(self):
        for value in ("user:pw@host", "user:pw@host/v1", "user:pw@host:8080"):
            with self.subTest(value=value):
                rendered = check_cross_repo_consistency._redacted_text(
                    "probe " + value + " failed"
                )
                self.assertNotIn("pw", rendered)

    def test_ordinary_addresses_stay_readable(self):
        for value in ("user@example.com", "mailto:user@example.com"):
            self.assertEqual(recovery.redact_value(value), value)


class DottedCredentialKeyTests(unittest.TestCase):
    """F10: dotted credential names are credential-shaped in both modules."""

    def test_dotted_names_are_credentials(self):
        for name in ("db.password", "database.password", "auth.token"):
            with self.subTest(name=name):
                self.assertTrue(recovery._credential_key(name))
                self.assertTrue(model_runtime._credential_key(name))

    def test_dotted_assignments_are_masked(self):
        self.assertNotIn(
            "SECRET", recovery.redact_text("db.password=SECRET")
        )
        self.assertNotIn(
            "SECRET", json.dumps(recovery.redact_value({"db.password": "SECRET"}))
        )
        self.assertNotIn(
            "SECRET",
            json.dumps(model_runtime.redact_prep_object({"db.password": "SECRET"})),
        )


class PrepBearerRedactionTests(unittest.TestCase):
    """F11: Bearer values in list-of-pairs and bare-string headers are masked."""

    def test_every_header_shape_is_masked(self):
        for candidate in (
            {"headers": [["Authorization", "Bearer SECRET123"]]},
            {"headers": ["Bearer SECRET123"]},
            {"header": "Bearer SECRET123"},
        ):
            with self.subTest(candidate=candidate):
                rendered = json.dumps(model_runtime.redact_prep_object(candidate))
                self.assertNotIn("SECRET123", rendered)
                selection = model_runtime.AgentSelection(
                    harness="dsh", model="qwen38-27b", prep_json=candidate
                )
                self.assertNotIn("SECRET123", repr(selection))

    def test_short_and_uppercase_bearer_tokens_are_masked(self):
        """R01: the Bearer branch masks any non-lowercase token, not only digits."""
        for token in ("ABCDEF", "ABCDEFGHIJKLMNOP", "AbCdEfGh"):
            with self.subTest(token=token):
                candidate = {"header": "Bearer " + token}
                rendered = json.dumps(model_runtime.redact_prep_object(candidate))
                self.assertNotIn(token, rendered)
                selection = model_runtime.AgentSelection(
                    harness="dsh", model="qwen38-27b", prep_json=candidate
                )
                self.assertNotIn(token, repr(selection))
                self.assertEqual(
                    model_runtime.redact_prep_object({"header": "Bearer " + token}),
                    {"header": "Bearer <redacted>"},
                )
        # Lowercase prose after the scheme is not a credential and stays readable.
        for prose in ("Bearer token", "Bearer authentication"):
            self.assertEqual(
                model_runtime.redact_prep_object({"header": prose}),
                {"header": prose},
            )


class CodexUnknownRawModelTests(unittest.TestCase):
    """F12: a config-owned Codex selection still forwards an unknown raw id."""

    def test_unknown_raw_model_reaches_codex(self):
        for selection in (
            model_runtime.AgentSelection(harness="gpt-codex", model=None),
            model_runtime.AgentSelection(harness="gpt-codex", model="default"),
        ):
            with self.subTest(model=selection.model):
                args = model_runtime.codex_provider_args(
                    selection, raw_model="my-gpt-7"
                )
                self.assertIn('model="my-gpt-7"', args)

    def test_a_known_raw_model_still_selects_its_provider(self):
        selection = model_runtime.AgentSelection(harness="gpt-codex", model=None)
        args = model_runtime.codex_provider_args(
            selection, raw_model="deepseek-flash"
        )
        self.assertIn('model_provider="deepseek"', args)


class JsonReadyRecordTests(unittest.TestCase):
    """F15: to_dict/render_run_markdown accept set and Path context values."""

    def test_set_and_path_context_are_json_ready(self):
        record = recovery.RecoveryRecord(
            run_id="r",
            event_id="e",
            timestamp="t",
            sequence=1,
            code="X",
            tier=3,
            operation="op",
            failure="f",
            recovery_action="a",
            context={"items": {1, 2}, "path": Path("/x")},
        )
        payload = record.to_dict()
        json.dumps(payload)
        self.assertEqual(payload["context"]["path"], "/x")
        self.assertEqual(sorted(payload["context"]["items"]), [1, 2])
        recovery.render_run_markdown(
            "r",
            status="s",
            records=[],
            configuration={"p": Path("/x")},
            summary={"s": {1, 2}},
        )


class DeeplyNestedJournalTests(unittest.TestCase):
    """F18: append does not raise on a deeply nested record context."""

    def test_deep_context_is_truncated_instead_of_recursing(self):
        deep: dict = {}
        cursor = deep
        for _ in range(2000):
            cursor["x"] = {}
            cursor = cursor["x"]
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "run")
            journal.start()
            self.assertTrue(
                journal.append(
                    {
                        "run_id": "run",
                        "event_id": "run-0001",
                        "sequence": 1,
                        "context": deep,
                    }
                )
            )
            self.assertEqual(len(journal.records()), 1)


class UnicodeTierTests(unittest.TestCase):
    """F19: an unparseable Unicode digit is a FailTierError, not ValueError."""

    def test_superscript_and_circled_digits_are_usage_errors(self):
        for value in ("³", "④", "１２"):
            with self.subTest(value=value):
                with self.assertRaises(recovery.FailTierError):
                    recovery.parse_fail_tier(value)


class PolicyCompactionTypeTests(unittest.TestCase):
    """F20: malformed compaction values fall back instead of being coerced."""

    def test_boolean_and_string_values_are_rejected(self):
        for key, value in (
            ("compaction_retries", True),
            ("max_overflow_retries", "2"),
            ("summarization_max_tokens", True),
            ("compaction_stream_idle_timeout_ms", True),
        ):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    llm_retry._merge_policy(
                        {"schema_version": 1, "compaction": {key: value}}
                    )

    def test_load_policy_falls_back_to_the_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_policy.json"
            path.write_text(
                json.dumps({"compaction": {"summarization_max_tokens": True}}),
                encoding="utf-8",
            )
            loaded = llm_retry.load_policy(path)
        self.assertEqual(
            loaded["compaction"], llm_retry._copy(llm_retry.DEFAULT_POLICY["compaction"])
        )


class MalformedReportMarkerTests(unittest.TestCase):
    """F24: an end marker before its start marker does not crash the report."""

    def test_upsert_and_mark_tolerate_reversed_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "RECOVERY.md"
            path.write_text(
                "<!-- /recovery-run:r1 -->\n<!-- recovery-run:r1 -->\n",
                encoding="utf-8",
            )
            report = recovery.MarkdownReport(path)
            report.upsert_section("r1", "body")
            self.assertIn("body", report.read())
            self.assertEqual(report.mark_interrupted("r2"), 0)


class ConcurrentReportTests(unittest.TestCase):
    """F26: concurrent finalizers do not erase each other's sections."""

    def test_two_threads_keep_every_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "RECOVERY.md"
            barrier = threading.Barrier(2)

            def worker(prefix: str) -> None:
                report = recovery.MarkdownReport(path)
                barrier.wait()
                for index in range(50):
                    report.upsert_section("%s%03d" % (prefix, index), "body")

            threads = [
                threading.Thread(target=worker, args=("A",)),
                threading.Thread(target=worker, args=("B",)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count("<!-- recovery-run:A"), 50)
        self.assertEqual(text.count("<!-- recovery-run:B"), 50)


class PublicModuleDocsTests(unittest.TestCase):
    """F31: the public testperf module is in the README and API index."""

    def test_docs_name_testperf(self):
        root = Path(__file__).resolve().parents[1]
        self.assertIn("testperf", (root / "README.md").read_text(encoding="utf-8"))
        self.assertIn("testperf", (root / "API.md").read_text(encoding="utf-8"))


class AtSignModelIdTests(unittest.TestCase):
    """F35: a plain @-containing model id is not treated as userinfo."""

    def test_at_containing_model_ids_are_preserved(self):
        for value in ("user@host", "user@host/model", "meta-llama@3-8b", "gpt-4@2024"):
            with self.subTest(value=value):
                self.assertEqual(model_runtime._redacted_endpoint_text(value), value)
                self.assertEqual(model_runtime.agent_model_label(value), value)

    def test_a_colon_password_form_is_still_redacted(self):
        rendered = model_runtime._redacted_endpoint_text("user:pw@host/v1")
        self.assertNotIn("pw", rendered)


class UrlCredentialRecordTests(unittest.TestCase):
    """F37: a credential carried by the endpoint URL sets api_key_set."""

    def test_endpoint_url_credential_is_reported(self):
        record = model_runtime.effective_agent_model(
            ["dsh", "--endpoint", "https://user:pw@host/v1", "--model-name", "m"]
        )
        self.assertTrue(record["api_key_set"])
        record = model_runtime.effective_agent_model(
            ["dsh", "--endpoint", "https://host/v1?api_key=SECRET"]
        )
        self.assertTrue(record["api_key_set"])

    def test_harness_model_url_credential_is_reported(self):
        record = model_runtime.effective_agent_model(
            ["dsh", "--harness", "dsh", "--model", "https://user:pw@host/v1"]
        )
        self.assertTrue(record["api_key_set"])
        self.assertNotIn("pw", json.dumps(record))

    def test_plain_at_sign_model_ids_do_not_claim_a_key(self):
        """R02: an @-containing model id stays a model id and sets no key."""
        with mock.patch.dict(os.environ, {}, clear=True):
            for model in (
                "user@host",
                "user@host/model",
                "meta-llama@3-8b",
                "gpt-4@2024",
            ):
                with self.subTest(model=model):
                    record = model_runtime.effective_agent_model(
                        ["dsh", "--harness", "dsh", "--model", model]
                    )
                    self.assertEqual(record["name"], model)
                    self.assertEqual(record["id"], model)
                    self.assertFalse(record["api_key_set"])

    def test_url_shaped_model_still_reports_its_key(self):
        """R02: the URL controls keep reporting a credential."""
        with mock.patch.dict(os.environ, {}, clear=True):
            for model in (
                "https://user:pw@host/v1",
                "https://TOKEN@host/v1",
                "//user:pw@host/v1",
                "user:pw@host/v1",
                "https://host/v1?api_key=SECRET",
            ):
                with self.subTest(model=model):
                    record = model_runtime.effective_agent_model(
                        ["dsh", "--harness", "dsh", "--model", model]
                    )
                    self.assertTrue(record["api_key_set"])
                    self.assertNotIn("pw", json.dumps(record))
                    self.assertNotIn("SECRET", json.dumps(record))
                    self.assertNotIn("TOKEN", json.dumps(record))


if __name__ == "__main__":
    unittest.main()
