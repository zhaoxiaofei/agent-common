"""Regression tests for the verified findings of run 20261211-225450.

Each test class names the verified finding it pins down.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import check_llm_policy
from agent_common import llm_retry, model_runtime, pausetime, recovery

HERE = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _spawn(code: str, *, with_input: bool = False) -> subprocess.Popen:
    kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if with_input:
        kwargs["stdin"] = subprocess.PIPE
    return subprocess.Popen(
        [PYTHON, "-c", textwrap.dedent(code)], **kwargs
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
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


_PARTIAL_CHILD = """
import sys, time
print('hello-partial')
sys.stdout.flush()
time.sleep(5)
"""


class CommunicatePayloadTests(unittest.TestCase):
    """F03: a timeout keeps the partial bytes the stdlib already read."""

    def test_no_input_timeout_keeps_partial_output(self):
        proc = _spawn(_PARTIAL_CHILD)
        try:
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                pausetime.communicate(proc, timeout=0.3)
        finally:
            _reap(proc)
        self.assertEqual(caught.exception.output, b"hello-partial\n")

    def test_input_timeout_keeps_partial_output(self):
        proc = _spawn(_PARTIAL_CHILD, with_input=True)
        try:
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                pausetime.communicate(proc, input=b"x" * 10, timeout=0.3)
        finally:
            _reap(proc)
        self.assertEqual(caught.exception.output, b"hello-partial\n")


class ReapStreamTests(unittest.TestCase):
    """F14: _reap closes the captured pipes instead of leaking handles."""

    def test_reap_closes_the_captured_pipes(self):
        proc = _spawn("import time; time.sleep(0.01)", with_input=True)
        _reap(proc)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)


class ActiveClockGilTests(unittest.TestCase):
    """F04: a GIL-bound gap is active time, a SIGSTOP gap is not."""

    def _clock_at(self, monotonic: float, cpu: float) -> pausetime.ActiveClock:
        clock = pausetime.ActiveClock(None)
        clock.close()
        clock._last_tick = 0.0
        clock._last_heartbeat = 0.0
        clock._last_cpu = 0.0
        with mock.patch.object(
            pausetime.time, "monotonic", return_value=monotonic
        ), mock.patch.object(
            pausetime.time, "process_time", return_value=cpu
        ):
            clock._tick()
        return clock

    def test_a_gap_that_consumed_cpu_is_charged(self):
        clock = self._clock_at(1.0, 0.9)
        self.assertAlmostEqual(clock.elapsed(), 1.0, places=3)

    def test_a_gap_without_cpu_is_a_process_stop(self):
        clock = self._clock_at(5.0, 0.0)
        self.assertEqual(clock.elapsed(), 0.0)

    def test_a_normal_heartbeat_is_charged_even_without_cpu(self):
        clock = self._clock_at(0.1, 0.0)
        self.assertAlmostEqual(clock.elapsed(), 0.1, places=3)


class RedactionTests(unittest.TestCase):
    """F05/F06: free-text credentials and multi-slash userinfo are masked."""

    def test_structured_values_run_the_free_text_scanner(self):
        values = (
            {"detail": "upstream token=abc123"},
            {"detail": "Authorization: Bearer sk-live-999"},
        )
        for value in values:
            with self.subTest(value=value):
                rendered = json.dumps(recovery.redact_value(value))
                self.assertNotIn("abc123", rendered)
                self.assertNotIn("sk-live-999", rendered)

    def test_triple_and_four_slash_userinfo_are_masked(self):
        for raw in (
            "http:///user:S3CR3Tzz@host/v1",
            "http:////user:S3CR3Tzz@host/v1",
        ):
            with self.subTest(raw=raw):
                self.assertNotIn("S3CR3Tzz", recovery.redact_text(raw))
                self.assertNotIn(
                    "S3CR3Tzz",
                    json.dumps(recovery.redact_value({"endpoint": raw})),
                )


class RedactValueGuardTests(unittest.TestCase):
    """F13: a cyclic or very deep context is bounded, not a RecursionError."""

    def test_a_cyclic_context_becomes_a_marker(self):
        cyclic: dict = {}
        cyclic["self"] = cyclic
        self.assertEqual(recovery.redact_value(cyclic), {"self": "<cycle>"})

    def test_a_deep_context_is_truncated(self):
        deep: dict = {}
        current = deep
        for _ in range(3000):
            child: dict = {}
            current["n"] = child
            current = child
        rendered = json.dumps(recovery.redact_value(deep))
        self.assertIn("<truncated>", rendered)


class JournalTests(unittest.TestCase):
    """F07/F10/F23/F38/F43: journal ordering, parsing and cleanup paths."""

    def test_a_reopened_journal_continues_the_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            first = recovery.RecoveryJournal(Path(directory), "r")
            first.start()
            controller = recovery.RecoveryController(
                run_id="r", journal=first, logger=lambda line: None
            )
            for _ in range(2):
                controller.emit(
                    recovery.Diagnostic(
                        recovery.TIER_ERROR, "X", "op", "m"
                    ),
                    recovery_action="retry",
                )
            reopened = recovery.RecoveryJournal(Path(directory), "r")
            second = recovery.RecoveryController(
                run_id="r", journal=reopened, logger=lambda line: None
            )
            record = second.emit(
                recovery.Diagnostic(recovery.TIER_ERROR, "X", "op", "m"),
                recovery_action="retry",
            )
            self.assertEqual(record.sequence, 3)
            self.assertEqual(record.event_id, "r-0003")
            self.assertEqual(
                [entry["sequence"] for entry in reopened.records()],
                [1, 2, 3],
            )

    def test_finalize_tolerates_a_deeply_nested_run_json(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "run.json").write_text(
                "[" * 100000 + "]" * 100000, encoding="utf-8"
            )
            journal = recovery.RecoveryJournal(Path(directory), "r")
            manifest = journal.finalize("completed")
            self.assertEqual(manifest["status"], "completed")

    def test_a_nan_is_written_as_valid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory), "n")
            journal.start()
            journal.append(
                {"event_id": "n-1", "sequence": 1, "value": float("nan")}
            )
            line = (Path(directory) / "recovery.jsonl").read_text(
                encoding="utf-8"
            ).strip()
            # strict readers must accept the line
            json.dumps(json.loads(line), allow_nan=False)
            self.assertNotIn("NaN", line)

    def test_flush_audit_never_raises_on_an_unencodable_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory), "s")
            journal.start()
            controller = recovery.RecoveryController(
                run_id="s", journal=journal, logger=lambda line: None
            )
            controller.emit(
                recovery.Diagnostic(
                    recovery.TIER_ERROR,
                    "X",
                    "op",
                    "m",
                    context={"x": "\ud800"},
                ),
                recovery_action="retry",
            )
            alerts = controller.flush_audit()
            self.assertEqual(len(journal.pending), 1)
            self.assertIn(
                "JOURNAL_FLUSH_FAILED", [alert["code"] for alert in alerts]
            )

    def test_a_failed_start_does_not_report_in_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "not-a-directory"
            parent.write_text("x", encoding="utf-8")
            journal = recovery.RecoveryJournal(parent / "journal", "r")
            self.assertFalse(journal.start())
            self.assertEqual(journal.status, "start_failed")

    def test_a_failed_start_writes_the_failed_status_to_the_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "not-a-directory"
            parent.write_text("x", encoding="utf-8")
            fallback = Path(directory) / "fallback"
            journal = recovery.RecoveryJournal(
                parent / "journal", "r", fallback_directory=fallback
            )
            self.assertFalse(journal.start())
            saved = json.loads((fallback / "r-run.json").read_text())
            self.assertEqual(saved["status"], "start_failed")


class SelectionEnvTests(unittest.TestCase):
    """F14: a legacy selection with model=None still exports a raw model key."""

    def test_a_model_none_selection_exports_the_raw_model_key(self):
        selection = model_runtime.AgentSelection(
            harness="", model=None, legacy="codex"
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            env = model_runtime.selection_env(
                selection, raw_model="qwen38-27b"
            )
        self.assertIn("PAPER_QWEN_API_KEY", env)
        patch = model_runtime.dsh_patch_text(
            selection, raw_model="qwen38-27b"
        )
        self.assertIn("apiKeyEnv: PAPER_QWEN_API_KEY", patch)


class EndpointProbeTests(unittest.TestCase):
    """F16: the /models probe keeps a required non-secret query parameter."""

    def _opener(self, seen):
        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, size=-1):
                return b'{"data":[{"id":"m1"}]}'

        class _Opener:
            def open(self, request, timeout=None):
                seen.append(request.full_url)
                return _Response()

        return _Opener()

    def test_the_models_url_places_the_path_before_the_query(self):
        seen = []
        with mock.patch.object(
            model_runtime.urllib.request,
            "build_opener",
            return_value=self._opener(seen),
        ):
            entries = model_runtime._endpoint_catalog(
                "https://h/v1?api-version=2024"
            )
        self.assertEqual(entries, [{"id": "m1"}])
        self.assertEqual(seen, ["https://h/v1/models?api-version=2024"])

    def test_resolve_endpoint_model_passes_the_query_to_the_probe(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="https://h/v1?api-version=2024"
        )
        calls = []

        def fake_catalog(base_url, api_key="", timeout=5.0):
            calls.append(base_url)
            return [{"id": "m1"}]

        with mock.patch.object(
            model_runtime, "_endpoint_catalog", side_effect=fake_catalog
        ):
            model_runtime.resolve_endpoint_model(selection)
        self.assertEqual(calls, ["https://h/v1?api-version=2024"])


class PatchFamilyTests(unittest.TestCase):
    """F17: a cross-family raw model on a named selection is refused."""

    def test_a_cross_family_raw_model_is_rejected(self):
        selection = model_runtime.resolve_agent_selection(
            harness="claude-code", model="claude-opus"
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.dsh_patch_text(selection, raw_model="gpt-sol")

    def test_a_same_family_raw_model_is_still_accepted(self):
        selection = model_runtime.resolve_agent_selection(
            harness="claude-code", model="claude-opus"
        )
        patch = model_runtime.dsh_patch_text(
            selection, raw_model="claude-sonnet"
        )
        self.assertIn('provider: "anthropic"', patch)
        self.assertIn('model: "claude-sonnet"', patch)


class ModelTextRedactionTests(unittest.TestCase):
    """F21/R01: a free-text credential pasted as a model id is masked."""

    _CREDENTIAL_FORMS = (
        "client_secret=SECRET123",
        "api key=SECRET123",
        "access key=SECRET123",
        "private_key=SECRET123",
        "refresh_token=SECRET123",
        "db_password=SECRET123",
    )

    def test_a_credential_assignment_is_masked(self):
        rendered = model_runtime._redacted_endpoint_text(
            "not a url api_key=S3CR3Tzz"
        )
        self.assertNotIn("S3CR3Tzz", rendered)
        selection = model_runtime.AgentSelection(
            harness="dsh", model="not a url api_key=S3CR3Tzz"
        )
        self.assertNotIn("S3CR3Tzz", json.dumps(selection.to_record()))

    def test_recovery_credential_names_are_masked(self):
        for raw in self._CREDENTIAL_FORMS:
            with self.subTest(raw=raw):
                rendered = model_runtime._redacted_endpoint_text(raw)
                self.assertNotIn("SECRET123", rendered)
                selection = model_runtime.AgentSelection(
                    harness="dsh", model=raw
                )
                self.assertNotIn(
                    "SECRET123", json.dumps(selection.to_record())
                )

    def test_an_authorization_bearer_token_is_masked(self):
        rendered = model_runtime._redacted_endpoint_text(
            "Authorization: Bearer sk-live-999"
        )
        self.assertNotIn("sk-live-999", rendered)


class RequestBodyBoundTests(unittest.TestCase):
    """F25: a huge declared body is rejected before it is buffered."""

    def test_a_huge_declared_body_is_rejected_without_reading(self):
        calls = []

        class _RFile:
            def read(self, size):
                calls.append(size)
                return b""

        with self.assertRaises(ValueError):
            llm_retry._read_request_body(
                _RFile(), {"Content-Length": str(10 ** 15)}
            )
        self.assertEqual(calls, [])

    def test_a_body_within_the_bound_is_read(self):
        class _RFile:
            def __init__(self):
                self.remaining = b"data"

            def read(self, size):
                chunk, self.remaining = self.remaining, b""
                return chunk

        self.assertEqual(
            llm_retry._read_request_body(
                _RFile(), {"Content-Length": "4"}
            ),
            b"data",
        )


class DocumentationTests(unittest.TestCase):
    """F34/F35: the documented shapes match the implemented behaviour."""

    def test_claude_environment_documents_the_effort_override(self):
        doc = inspect.getdoc(model_runtime.claude_environment) or ""
        self.assertIn("Without an explicit", doc)
        selection = model_runtime.AgentSelection(
            harness="gpt-codex", model="gpt-sol"
        )
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_REASONING_EFFORT": "high"}
        ):
            self.assertEqual(
                model_runtime.claude_environment(selection),
                {"CLAUDE_CODE_EFFORT_LEVEL": "high"},
            )

    def test_the_api_import_example_lists_every_public_module(self):
        """Every public module is named by the documented import.

        The earlier form pinned one literal ordering, so adding a module failed
        the test without telling the reader what to add, and a module could
        still be absent from the example as long as the prefix matched.
        """
        import pkgutil

        import agent_common

        text = (HERE / "API.md").read_text(encoding="utf-8")
        start = text.index("from agent_common import")
        end = text.index("```", start)
        block = text[start:end]
        modules = {
            module.name
            for module in pkgutil.iter_modules(agent_common.__path__)
            if not module.name.startswith("_")
        }
        missing = sorted(name for name in modules if name not in block)
        self.assertEqual(missing, [], "API.md import example omits: %r" % missing)


class PolicyCheckerAdapterTests(unittest.TestCase):
    """F36: paper_model_agent.py must use the shared DSH patch generator."""

    _RUNTIME_IMPORT = "from agent_common import model_runtime as rt\n"

    def _root(self, model_adapter: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        adapters = root / "paper-refine"
        adapters.mkdir()
        for name in ("paper_dots_agent.py", "paper_qwen_agent.py"):
            (adapters / name).write_text(
                self._RUNTIME_IMPORT
                + "SCHEDULE = rt.RETRY_SCHEDULE\n"
                + "PATCH = rt.dsh_patch_text\n",
                encoding="utf-8",
            )
        (adapters / "paper_model_agent.py").write_text(
            self._RUNTIME_IMPORT + model_adapter, encoding="utf-8"
        )
        return root

    def _run(self, root: Path):
        output = io.StringIO()
        with mock.patch.object(check_llm_policy, "ROOT", root), mock.patch.object(
            check_llm_policy, "COPIES", ()
        ):
            with contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        return code, output.getvalue()

    def test_a_local_patch_copy_is_reported(self):
        root = self._root(
            "def dsh_patch_text(cfg):\n"
            "    return 'local copy'\n"
        )
        code, output = self._run(root)
        self.assertEqual(code, 1)
        self.assertIn(
            "paper_model_agent.py does not generate its DSH patch via common",
            output,
        )

    def test_the_shared_generator_passes(self):
        root = self._root("def dsh_patch_text(cfg):\n    return rt.dsh_patch_text\n")
        code, output = self._run(root)
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
