"""Regression tests for the confirmed fix-bugs candidates (wave 1)."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import check_cross_repo_consistency
import check_llm_policy
import check_model_catalog
from agent_common import (
    agent_cli,
    catalog,
    chat,
    components,
    dsh_events,
    endpoint,
    llm_retry,
    model_runtime,
    proxy,
    recovery,
    redaction,
    testperf,
)


def _real_digest(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _start_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _stop_server(server):
    server.shutdown()
    server.server_close()


def _raw_exchange(port, request_line, *, body=b""):
    payload = request_line.encode("latin-1") + b"\r\nHost: x\r\n"
    if body:
        payload += b"Content-Length: %d\r\n" % len(body)
    payload += b"\r\n" + body
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    return b"".join(chunks)


class RedactionRegressionTests(unittest.TestCase):
    def test_redact_endpoint_url_never_returns_a_credential(self):
        cases = {
            "//user:pw@host/v1?api_key=SECRET": "//host/v1",
            "ftp://user:pw@host/v1?api_key=SECRET": "ftp://host/v1",
            "https:///v1?api_key=SECRET": "https:///v1",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                safe = model_runtime.redact_endpoint_url(raw)
                self.assertEqual(safe, expected)
                self.assertNotIn("pw", safe)
                self.assertNotIn("SECRET", safe)

    def test_an_unparsable_url_is_redacted_textually(self):
        safe = model_runtime.redact_endpoint_url(
            "https://user:pw@[bad/v1?api_key=SECRET"
        )
        self.assertNotIn("pw", safe)
        self.assertNotIn("SECRET", safe)

    def test_a_url_shaped_model_name_is_redacted_everywhere(self):
        selection = model_runtime.AgentSelection(
            harness="dsh",
            model="https://host/v1",
            model_name="https://user:pw@host/model?api_key=S",
        )
        record = selection.to_record()
        self.assertNotIn("pw", json.dumps(record))
        self.assertNotIn("api_key=S", json.dumps(record))
        self.assertEqual(record["model_name"], "https://host/model")
        self.assertEqual(record["id"], "https://host/model")
        self.assertNotIn("pw", repr(selection))
        self.assertNotIn("api_key=S", repr(selection))
        patch = model_runtime.dsh_patch_text(selection)
        self.assertNotIn("pw", patch)
        self.assertNotIn("api_key=S", patch)

    def test_non_http_url_shaped_models_are_redacted_everywhere(self):
        cases = {
            "//user:pw@host/v1?api_key=S": "//host/v1",
            "ftp://user:pw@host/v1?api_key=S": "ftp://host/v1",
        }
        for raw, safe in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(model_runtime.agent_model_label(raw), safe)
                selection = model_runtime.AgentSelection(harness="dsh", model=raw)
                record = selection.to_record()
                self.assertEqual(record["model"], safe)
                self.assertEqual(record["id"], safe)
                self.assertNotIn("pw", json.dumps(record))
                self.assertNotIn("pw", repr(selection))
                info = model_runtime.effective_agent_model(
                    ["dsh", "--harness", "dsh", "--model", raw]
                )
                self.assertEqual(info["name"], safe)
                self.assertEqual(info["id"], safe)
                self.assertNotIn("pw", json.dumps(info))
                patch = model_runtime.dsh_patch_text(selection)
                self.assertNotIn("pw", patch)
                self.assertNotIn("api_key=S", patch)

    def test_unparsable_non_http_urls_are_redacted_textually(self):
        for raw in (
            "//user:pw@[bad/v1?api_key=S",
            "ftp://user:pw@[bad/v1?api_key=S",
        ):
            with self.subTest(raw=raw):
                selection = model_runtime.AgentSelection(harness="dsh", model=raw)
                self.assertNotIn("pw", repr(selection))
                self.assertNotIn("pw", json.dumps(selection.to_record()))
                self.assertNotIn("pw", model_runtime.dsh_patch_text(selection))

    def test_a_non_http_url_shaped_model_name_is_redacted_in_the_patch(self):
        selection = model_runtime.AgentSelection(
            harness="dsh",
            model="https://host/v1",
            model_name="ftp://user:pw@host/model?api_key=S",
        )
        self.assertNotIn("pw", repr(selection))
        record = selection.to_record()
        self.assertEqual(record["model_name"], "ftp://host/model")
        self.assertNotIn("pw", json.dumps(record))
        patch = model_runtime.dsh_patch_text(selection)
        self.assertNotIn("pw", patch)
        self.assertNotIn("api_key=S", patch)
        self.assertIn('id: "ftp://host/model"', patch)


class CatalogCredentialRegressionTests(unittest.TestCase):
    def setUp(self):
        self._path = model_runtime._MODEL_CATALOG_PATH

    def tearDown(self):
        model_runtime._MODEL_CATALOG_PATH = self._path
        model_runtime.reload_model_catalog()

    def test_a_catalog_base_url_credential_is_not_exported(self):
        catalog = json.loads(self._path.read_text(encoding="utf-8"))
        for entry in catalog["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["base_url"] = "https://user:pw@qwen.example/v1"
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text(json.dumps(catalog), encoding="utf-8")
        model_runtime._MODEL_CATALOG_PATH = path
        model_runtime.reload_model_catalog()

        self.assertEqual(model_runtime.QWEN_DEFAULT_BASE_URL, "https://qwen.example/v1")
        self.assertEqual(
            model_runtime.AGENT_MODELS["qwen38-27b"]["base_url"],
            "https://qwen.example/v1",
        )
        self.assertEqual(
            model_runtime.API_PROVIDER_DEFAULTS["qwen"]["base_url"],
            "https://qwen.example/v1",
        )
        # The live route still receives the credential through the key channel.
        with mock.patch.dict(os.environ, {}, clear=True):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="qwen38-27b"
            )
            env = model_runtime.selection_env(selection)
        self.assertEqual(env["PAPER_QWEN_API_KEY"], "pw")

    def test_a_non_http_catalog_base_url_imports_credential_free(self):
        package_dir = Path(model_runtime.__file__).resolve().parent
        cases = {
            "ftp://user:pw@qwen.example/v1": "ftp://qwen.example/v1",
            "//user:pw@qwen.example/v1": "//qwen.example/v1",
        }
        for raw, expected in cases.items():
            with self.subTest(base_url=raw):
                with tempfile.TemporaryDirectory() as directory:
                    target = Path(directory) / "agent_common"
                    shutil.copytree(
                        package_dir,
                        target,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                    )
                    catalog_path = target / "model_catalog.json"
                    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
                    for entry in catalog["models"]:
                        if entry["id"] == "qwen3.8-27b":
                            entry["base_url"] = raw
                    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
                    env = dict(os.environ)
                    env["PYTHONPATH"] = directory
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    completed = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-c",
                            "import agent_common.model_runtime as m; "
                            "print(m.QWEN_DEFAULT_BASE_URL)",
                        ],
                        cwd=directory,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                self.assertEqual(
                    completed.returncode, 0, completed.stderr
                )
                self.assertEqual(completed.stdout.strip(), expected)


class PrepProxyRegressionTests(unittest.TestCase):
    def test_a_truncated_success_body_keeps_the_declared_length(self):
        class TruncatedSuccess(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"x")
                self.wfile.flush()
                self.close_connection = True

        upstream = _start_server(TruncatedSuccess)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = base.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)
            connection = http.client.HTTPConnection(host, int(port), timeout=5)
            connection.request("POST", "/v1/chat/completions", body=b"{}")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Length"), "100")
            with self.assertRaises(http.client.IncompleteRead):
                response.read()
            connection.close()
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_a_success_response_is_streamed_before_the_upstream_body_finishes(self):
        release = threading.Event()

        class SlowSuccess(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "10")
                self.end_headers()
                self.wfile.write(b"12345")
                self.wfile.flush()
                try:
                    release.wait(timeout=4.0)
                    self.wfile.write(b"67890")
                    self.wfile.flush()
                except OSError:
                    pass

        upstream = _start_server(SlowSuccess)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = base.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)
            connection = http.client.HTTPConnection(host, int(port), timeout=2.0)
            started = time.monotonic()
            connection.request("GET", "/v1/models")
            response = connection.getresponse()
            first = response.read1(5)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 1.5)
            self.assertEqual(first, b"12345")
            release.set()
            self.assertEqual(response.read(), b"67890")
            connection.close()
        finally:
            release.set()
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_an_oversized_success_body_is_still_bounded(self):
        class OversizedSuccess(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "100")
                self.end_headers()
                try:
                    self.wfile.write(b"x" * 100)
                    self.wfile.flush()
                except OSError:
                    pass

        upstream = _start_server(OversizedSuccess)
        try:
            with mock.patch.object(proxy, "MAX_RESPONSE_BODY_BYTES", 16):
                base, error = model_runtime.start_prep_proxy(
                    "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
                )
                self.assertEqual(error, "")
                try:
                    host, port = base.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)
                    connection = http.client.HTTPConnection(
                        host, int(port), timeout=5
                    )
                    connection.request("GET", "/v1/models")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 502)
                    body = response.read()
                    self.assertIn(b"larger than 16 bytes", body)
                    connection.close()
                finally:
                    model_runtime.stop_prep_proxy(base)
        finally:
            _stop_server(upstream)

    def test_a_non_json_prep_object_is_rejected_before_binding(self):
        base, error = model_runtime.start_prep_proxy(
            "https://host/v1", {"bad": {1, 2}}
        )
        self.assertEqual(base, "")
        self.assertIn("not JSON-serialisable", error)

    def test_a_credential_bearing_target_is_rejected_before_binding(self):
        base, error = model_runtime.start_prep_proxy(
            "https://user:pw@host/v1", {}
        )
        self.assertEqual(base, "")
        self.assertIn("must not carry a credential", error)

    def test_a_non_ascii_path_is_percent_encoded(self):
        # A raw non-ASCII request target is legal-ish on the wire but not in
        # http.client's ASCII request line: the handler used to die.  The path
        # is now percent-encoded and forwarded (the loopback answers 200).
        upstream = _start_server(_QuietHandler)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            port = int(base.rsplit(":", 1)[1].split("/", 1)[0])
            response = _raw_exchange(port, "GET /caf\xe9 HTTP/1.0")
            self.assertIn(b"200 OK", response)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_an_absolute_form_path_gets_a_400(self):
        upstream = _start_server(_QuietHandler)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            port = int(base.rsplit(":", 1)[1].split("/", 1)[0])
            response = _raw_exchange(port, "GET http://other/v1/chat HTTP/1.0")
            self.assertIn(b"400 Bad Request", response)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)


class _QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


class RetryProxyRegressionTests(unittest.TestCase):
    def test_the_bad_scheme_error_does_not_echo_the_credential(self):
        with self.assertRaises(ValueError) as caught:
            llm_retry.RetryProxy("ftp://user:secret@host/v1")
        self.assertNotIn("secret", str(caught.exception))

    def test_malformed_targets_are_rejected(self):
        # Only targets that name another origin are refused; a slash-less
        # origin-form path is normalised (a legal client may omit the slash).
        proxy = llm_retry.RetryProxy("https://host/v1")
        for target in ("http://other/v1/chat", "//other/v1"):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    proxy.target_path(target)
        self.assertEqual(proxy.target_path("chat"), "/v1/chat")

    def test_absolute_form_is_refused_and_non_ascii_is_forwarded(self):
        upstream = _start_server(_QuietHandler)
        proxy = llm_retry.RetryProxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1]
        )
        base = proxy.start()
        try:
            port = int(base.rsplit(":", 1)[1].split("/", 1)[0])
            absolute = _raw_exchange(port, "GET http://other/v1/chat HTTP/1.0")
            self.assertIn(b"400 Bad Request", absolute)
            # The non-ASCII target is percent-encoded and forwarded instead of
            # killing the handler thread; the loopback answers 200.
            non_ascii = _raw_exchange(port, "GET /caf\xe9 HTTP/1.0")
            self.assertIn(b"200 OK", non_ascii)
        finally:
            llm_retry.stop_retry_proxy(proxy)
            _stop_server(upstream)


class DshEventRegressionTests(unittest.TestCase):
    def test_a_failing_reason_wins_over_a_stale_success_marker(self):
        cases = (
            {"kind": "completed", "reason": {"kind": "error"}},
            {"kind": "completed", "reason": {"error": {"message": "boom"}}},
            {"kind": "completed", "reason": {"kind": "completed", "error": "boom"}},
        )
        for extra in cases:
            with self.subTest(extra=extra):
                event = {
                    "type": "turn_end",
                    "status": "ok",
                    "reason": {"kind": "completed"},
                }
                event.update(extra)
                self.assertIs(dsh_events.turn_end_failed(event), True)

    def test_a_clean_completed_turn_is_still_success(self):
        event = {
            "type": "turn_end",
            "status": "ok",
            "kind": "completed",
            "reason": {"kind": "completed"},
        }
        self.assertIs(dsh_events.turn_end_failed(event), False)


class ChatRegressionTests(unittest.TestCase):
    def test_non_string_text_parts_are_not_stringified(self):
        for value in ({"a": 1}, [1], 3, True):
            with self.subTest(value=value):
                self.assertEqual(
                    chat.message_text([{"type": "text", "text": value}]), ""
                )
        self.assertEqual(
            chat.message_text(
                [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
            ),
            "ab",
        )


class ModelPatchRegressionTests(unittest.TestCase):
    def test_a_config_owned_selection_emits_no_patch(self):
        self.assertEqual(
            model_runtime.dsh_patch_text(
                model_runtime.AgentSelection(
                    harness="gpt-codex", model=None, legacy="codex"
                )
            ),
            "",
        )
        self.assertEqual(
            model_runtime.dsh_patch_text(
                model_runtime.AgentSelection(harness="gpt-codex", model=None)
            ),
            "",
        )

    @mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": ""})
    def test_default_plus_raw_qwen_gets_the_family_builder(self):
        patch = model_runtime.dsh_patch_text(
            model_runtime.AgentSelection(harness="dsh", model="default"),
            raw_model="qwen3.8-27b",
        )
        self.assertIn("- id: llm-pi-ai", patch)
        self.assertIn("baseURL:", patch)
        self.assertIn("provider: qwen", patch)
        self.assertIn('reasoningEffort: "medium"', patch)

    @mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": ""})
    def test_default_plus_raw_dots_and_deepseek_use_their_builders(self):
        dots = model_runtime.dsh_patch_text(
            model_runtime.AgentSelection(harness="dsh", model="default"),
            raw_model="dots3-note-preview",
        )
        self.assertIn("- id: llm-pi-ai", dots)
        self.assertIn("provider: dots", dots)
        deepseek = model_runtime.dsh_patch_text(
            model_runtime.AgentSelection(harness="dsh", model="default"),
            raw_model="deepseek-flash",
        )
        self.assertIn('provider: "deepseek-official"', deepseek)
        self.assertIn('reasoningEffort: "high"', deepseek)

    def test_model_none_with_a_raw_gpt_model_uses_the_gpt_provider(self):
        patch = model_runtime.dsh_patch_text(
            model_runtime.AgentSelection(harness="gpt-codex", model=None),
            raw_model="gpt-6.1-sol",
        )
        self.assertIn('provider: "openai"', patch)
        self.assertIn('model: "gpt-6.1-sol"', patch)

    def test_effort_override_reaches_gpt_and_claude(self):
        for model, harness in (
            ("gpt-sol", "gpt-codex"),
            ("claude-opus", "claude-code"),
        ):
            with self.subTest(model=model):
                patch = model_runtime.dsh_patch_text(
                    model_runtime.resolve_agent_selection(
                        harness=harness, model=model
                    ),
                    effort_override="high",
                )
                self.assertIn('reasoningEffort: "high"', patch)

    def test_codex_honours_a_raw_model_for_a_config_owned_selection(self):
        for selection in (
            model_runtime.AgentSelection(harness="gpt-codex", model="default"),
            model_runtime.AgentSelection(harness="gpt-codex", model=None),
        ):
            with self.subTest(model=selection.model):
                args = model_runtime.codex_provider_args(
                    selection, raw_model="gpt-6.1-terra"
                )
                self.assertIn('model="gpt-6.1-terra"', args)

    def test_codex_emits_the_gpt_model_override(self):
        args = model_runtime.codex_provider_args(
            model_runtime.resolve_agent_selection(
                harness="gpt-codex", model="gpt-sol"
            ),
            raw_model="gpt-6.1-terra",
        )
        self.assertIn('model="gpt-6.1-terra"', args)

    def test_a_chat_completions_base_url_is_normalized_on_every_route(self):
        with mock.patch.dict(
            os.environ,
            {"PAPER_QWEN_BASE_URL": "https://q.example/v1/chat/completions"},
            clear=True,
        ):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="qwen38-27b"
            )
            patch = model_runtime.dsh_patch_text(selection)
            codex = model_runtime.codex_provider_args(selection)
            claude = model_runtime.claude_environment(selection)
        self.assertIn('baseURL: "https://q.example/v1"', patch)
        self.assertIn(
            'model_providers.qwen.base_url="https://q.example/v1"', codex
        )
        self.assertEqual(claude["ANTHROPIC_BASE_URL"], "https://q.example")


class _CheckerCase(unittest.TestCase):
    def catalog_document(self):
        return json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )

    def run_catalog(self, document, *, copies=()):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        if isinstance(document, str):
            path.write_text(document, encoding="utf-8")
        else:
            path.write_text(json.dumps(document), encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_model_catalog, "CANONICAL", path
        ), mock.patch.object(check_model_catalog, "COPIES", copies):
            with contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        return code, output.getvalue()

    def run_policy(self, document, *, module_text=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        canonical = root / "agent_common"
        canonical.mkdir()
        (canonical / "llm_policy.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
        (canonical / "llm_retry.py").write_text(
            module_text
            if module_text is not None
            else check_llm_policy.CANONICAL_MODULE.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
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
                try:
                    code = check_llm_policy.main()
                except Exception as exc:  # pragma: no cover - the bug
                    self.fail(
                        "checker crashed: %s: %s" % (type(exc).__name__, exc)
                    )
        return code, output.getvalue()

    def policy_document(self):
        return json.loads(
            check_llm_policy.CANONICAL_JSON.read_text(encoding="utf-8")
        )


class CheckerRegressionTests(_CheckerCase):
    def test_an_unhashable_reasoning_level_is_reported(self):
        document = self.catalog_document()
        for entry in document["models"]:
            if entry["id"] == "deepseek-flash":
                entry["default_reasoning_level"] = ["x"]
        code, output = self.run_catalog(document)
        self.assertEqual(code, 1)
        self.assertIn("bad default_reasoning_level", output)
        self.assertNotIn("Traceback", output)

    def test_a_deeply_nested_catalog_is_reported(self):
        code, output = self.run_catalog("[" * 100000 + "]" * 100000)
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read canonical catalog", output)

    def test_a_deeply_nested_policy_is_reported(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "llm_policy.json"
        path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_llm_policy, "CANONICAL_JSON", path
        ), mock.patch.object(check_llm_policy, "COPIES", ()):
            with contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read canonical policy", output.getvalue())

    def test_a_deeply_nested_catalog_does_not_break_the_cross_check_import(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
        catalogue, error = check_cross_repo_consistency._read_catalogue(path)
        self.assertEqual(catalogue, {})
        self.assertIn("cannot read catalog", error)

    def test_an_unreadable_catalog_digest_is_a_fail_not_a_crash(self):
        document = self.catalog_document()
        code, _output = self.run_catalog(document)
        self.assertEqual(code, 0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            check_model_catalog, "CANONICAL", path
        ), mock.patch.object(check_model_catalog, "COPIES", ()), mock.patch.object(
            check_model_catalog, "digest", side_effect=PermissionError("denied")
        ):
            with contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read canonical catalog", output.getvalue())


    def test_an_unreadable_policy_copy_is_a_fail_not_a_crash(self):
        document = self.policy_document()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        canonical = root / "canonical"
        canonical.mkdir()
        (canonical / "llm_policy.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
        (canonical / "llm_retry.py").write_text(
            check_llm_policy.CANONICAL_MODULE.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        # The module imports the shared credential vocabulary, so a synthetic
        # canonical tree must carry it too; a real copy always ships whole.
        (canonical / "redaction.py").write_text(
            check_llm_policy.CANONICAL_MODULE.with_name("redaction.py").read_text(
                encoding="utf-8"
            ),
            encoding="utf-8",
        )
        copy = root / "copy"
        copy.mkdir()
        (copy / "llm_policy.json").write_text("{}", encoding="utf-8")
        (copy / "llm_retry.py").write_text("", encoding="utf-8")
        output = io.StringIO()
        # Copy comparison is a release-time operation now (--copies): without
        # the flag this test would prove nothing about an unreadable copy.
        with mock.patch.object(
            sys, "argv", ["check_llm_policy.py", "--copies"]
        ), mock.patch.object(
            check_llm_policy, "ROOT", root
        ), mock.patch.object(
            check_llm_policy, "CANONICAL_DIR", canonical
        ), mock.patch.object(
            check_llm_policy, "CANONICAL_JSON", canonical / "llm_policy.json"
        ), mock.patch.object(
            check_llm_policy, "CANONICAL_MODULE", canonical / "llm_retry.py"
        ), mock.patch.object(
            check_llm_policy, "COPIES", (copy,)
        ), mock.patch.object(
            check_llm_policy,
            "digest",
            side_effect=lambda path: (
                (_ for _ in ()).throw(PermissionError("denied"))
                if str(path).startswith(str(copy))
                else _real_digest(path)
            ),
        ):
            with contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        self.assertEqual(code, 1)
        self.assertIn("FAIL cannot read", output.getvalue())

    def test_an_overflowing_schedule_is_reported(self):
        document = self.policy_document()
        document["retry"]["multiplier"] = 1e308
        code, output = self.run_policy(document)
        self.assertEqual(code, 1)
        self.assertIn("cannot derive the retry schedule", output)

    def test_a_failing_child_check_prints_its_stderr(self):
        completed = mock.Mock(
            returncode=1, stdout="", stderr="Traceback: boom"
        )
        output = io.StringIO()
        with mock.patch.object(
            check_cross_repo_consistency.subprocess, "run", return_value=completed
        ):
            with contextlib.redirect_stdout(output):
                code = check_cross_repo_consistency.main()
        self.assertEqual(code, 1)
        self.assertIn("Traceback: boom", output.getvalue())

    def test_a_boolean_schema_version_is_rejected(self):
        document = self.catalog_document()
        document["schema_version"] = True
        code, output = self.run_catalog(document)
        self.assertEqual(code, 1)
        self.assertIn("unsupported schema_version True", output)

    def test_a_default_policy_divergence_is_reported(self):
        document = self.policy_document()
        saved = llm_retry.DEFAULT_POLICY["retry"]["initial_delay_seconds"]
        try:
            llm_retry.DEFAULT_POLICY["retry"]["initial_delay_seconds"] = 99
            code, output = self.run_policy(document)
        finally:
            llm_retry.DEFAULT_POLICY["retry"]["initial_delay_seconds"] = saved
        self.assertEqual(code, 1)
        self.assertIn("differs from llm_retry.DEFAULT_POLICY", output)

    def test_the_policy_docstring_describes_the_shared_runtime(self):
        doc = check_llm_policy.__doc__ or ""
        self.assertNotIn("carry the same constants", doc)
        self.assertIn("shared model runtime", doc)
        self.assertIn("DEFAULT_POLICY", doc)


class SecretShapeRegressionTests(unittest.TestCase):
    """F01/F03/F10: Authorization value boundaries and empty assignments."""

    def test_authorization_redaction_preserves_json_fields(self):
        payload = '{"Authorization": "Digest SECRET", "status": 200}'
        for name, redactor in (
            ("recovery", recovery.redact_text),
            ("endpoint", endpoint._redact_free_text_credentials),
        ):
            with self.subTest(redactor=name):
                redacted = redactor(payload)
                self.assertNotIn("SECRET", redacted)
                self.assertEqual(
                    json.loads(redacted),
                    {"Authorization": "<redacted>", "status": 200},
                )

    def test_authorization_suffix_keys_mask_the_whole_scheme_value(self):
        for key in ("X-Authorization", "My-Authorization", "proxyAuthorization"):
            text = "%s: Digest SECRET" % key
            with self.subTest(key=key):
                for redactor in (
                    recovery.redact_text,
                    endpoint._redact_free_text_credentials,
                ):
                    redacted = redactor(text)
                    self.assertNotIn("SECRET", redacted)
                    self.assertIn("<redacted>", redacted)

    def test_empty_credential_assignment_does_not_mask_the_next_line(self):
        cases = ("api_key=\nNOTSECRET", "Authorization:\nNOTSECRET")
        for text in cases:
            with self.subTest(text=text):
                self.assertIn("NOTSECRET", recovery.redact_text(text))
                self.assertIn("NOTSECRET", endpoint._redact_free_text_credentials(text))

    def test_authorization_escaped_quotes_in_json_are_fully_masked(self):
        payload = r'{"Authorization": "Digest \"SECRET\"", "status": 200}'
        for name, redactor in (
            ("recovery", recovery.redact_text),
            ("endpoint", endpoint._redact_free_text_credentials),
        ):
            with self.subTest(redactor=name):
                redacted = redactor(payload)
                self.assertNotIn("SECRET", redacted)
                self.assertEqual(
                    json.loads(redacted),
                    {"Authorization": "<redacted>", "status": 200},
                )
        header = 'Authorization: Digest username="u", response="SECRET"'
        for redactor in (
            recovery.redact_text,
            endpoint._redact_free_text_credentials,
        ):
            self.assertNotIn("SECRET", redactor(header))

    def test_credential_assignment_inside_trailing_json_string_keeps_valid_json(self):
        payload = '{"Authorization": "Digest SECRET", "other": "api_key=OTHER"}'
        for name, redactor in (
            ("recovery", recovery.redact_text),
            ("endpoint", endpoint._redact_free_text_credentials),
        ):
            with self.subTest(redactor=name):
                redacted = redactor(payload)
                self.assertNotIn("SECRET", redacted)
                self.assertNotIn("OTHER", redacted)
                parsed = json.loads(redacted)
                self.assertEqual(parsed["Authorization"], "<redacted>")
                self.assertIn("<redacted>", parsed["other"])


class EndpointPathCredentialRegressionTests(unittest.TestCase):
    """F16/F17/F18: path credentials, percent-encoded userinfo, scheme-relative @."""

    URL = "https://host/v1/api_key=SECRET"

    def test_path_credentials_are_scrubbed_from_every_persisted_base(self):
        self.assertNotIn("SECRET", endpoint.redact_endpoint_url(self.URL))
        self.assertNotIn("SECRET", endpoint.endpoint_base(self.URL))
        safe, _secret = endpoint.split_endpoint_credentials(self.URL)
        self.assertNotIn("SECRET", safe)
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model=self.URL
        )
        self.assertNotIn("SECRET", model_runtime.dsh_patch_text(selection))
        self.assertNotIn("SECRET", json.dumps(selection.to_record()))
        overlay = llm_retry.dots_dsh_overlay(
            model="m", base_url=self.URL, context_window=100, max_tokens=10
        )
        self.assertNotIn("SECRET", overlay)
        proxy = llm_retry.RetryProxy(self.URL)
        self.assertNotIn("SECRET", proxy.upstream_base)
        self.assertNotIn("SECRET", proxy.start())
        proxy.stop()

    def test_catalog_base_url_path_credential_is_scrubbed(self):
        base = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for entry in base["models"]:
            if entry["id"] == "dots3-note-prev":
                entry["base_url"] = self.URL
        mapping = {
            "qwen38-27b": "qwen3.8-27b",
            "dots3-note-preview": "dots3-note-prev",
            "deepseek-flash": "deepseek-flash",
            "gpt-sol": "gpt-6.1-sol",
            "claude-opus": "claude-opus-5-5",
        }
        table = {
            key: {"id": value, "context_window": 1, "max_tokens": 1}
            for key, value in mapping.items()
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            catalog.overlay_catalog(table, path, missing_is_fatal=True)
        self.assertNotIn(
            "SECRET", json.dumps(table["dots3-note-preview"])
        )

    def test_llm_retry_path_redactor_masks_multi_token_credentials(self):
        for path, base in (
            (
                "/v1/proxyAuthorization=Digest SECRET",
                "https://host/v1/proxyAuthorization=Digest SECRET",
            ),
            (
                "/v1/api_key=Bearer SECRET",
                "https://host/v1/api_key=Bearer SECRET",
            ),
        ):
            with self.subTest(base=base):
                self.assertNotIn(
                    "SECRET", llm_retry._redact_path_credentials(path)
                )
                proxy = llm_retry.RetryProxy(base)
                self.assertNotIn("SECRET", proxy.upstream_base)
                overlay = llm_retry.dots_dsh_overlay(
                    model="m",
                    base_url=base,
                    context_window=100,
                    max_tokens=10,
                )
                self.assertNotIn("SECRET", overlay)

    def test_percent_encoded_userinfo_is_decoded(self):
        safe, secret = endpoint.split_endpoint_credentials(
            "https://user:p%40ss@host/v1"
        )
        self.assertEqual(safe, "https://host/v1")
        self.assertEqual(secret, "p@ss")

    def test_at_sign_in_scheme_relative_path_is_not_userinfo(self):
        value = "//host/user@example/v1"
        self.assertEqual(endpoint.endpoint_credentials(value), "")
        self.assertEqual(
            endpoint.split_endpoint_credentials(value), (value, "")
        )
        self.assertEqual(endpoint.redact_endpoint_url(value), value)


class PredicateRegressionTests(unittest.TestCase):
    """F08/F43/F46: camel authorization, bytes keys, query_pairs docs."""

    def test_camel_proxy_authorization_is_a_credential_everywhere(self):
        self.assertTrue(redaction.credential_key("proxyAuthorization"))
        self.assertTrue(model_runtime._credential_key("proxyAuthorization"))
        self.assertTrue(llm_retry._credential_query_key("proxyAuthorization"))
        url = "https://host/v1?proxyAuthorization=SECRET"
        self.assertTrue(endpoint.endpoint_credentials(url))
        safe, secret = endpoint.split_endpoint_credentials(url)
        self.assertNotIn("SECRET", safe)
        self.assertEqual(secret, "SECRET")
        self.assertTrue(redaction.query_carries_credential("proxyAuthorization=SECRET"))
        rendered = model_runtime.redact_prep_object(
            {"name": "proxyAuthorization", "value": "Digest SECRET"}
        )
        self.assertNotIn("SECRET", json.dumps(rendered))

    def test_bytes_credential_keys_are_recognised(self):
        self.assertTrue(redaction.credential_key(b"api_key"))
        self.assertTrue(model_runtime._credential_key(b"api_key"))
        selection = model_runtime.AgentSelection(
            harness="dsh", model="qwen38-27b", prep_json={b"api_key": "sk-live"}
        )
        self.assertNotIn("sk-live", repr(selection))

    def test_query_pairs_doc_matches_malformed_escaping(self):
        self.assertEqual(
            redaction.query_pairs("a=%ZZ&b=2"), [("a", "%ZZ"), ("b", "2")]
        )
        doc = redaction.query_pairs.__doc__ or ""
        self.assertIn("%ZZ", doc)


class RecoveryRegressionTests(unittest.TestCase):
    """F12/F25/F26/F41: set/Path redaction, pending duplicates, report fields."""

    def test_sets_and_paths_are_redacted_before_json_safe(self):
        value = recovery._json_safe(
            recovery.redact_value(
                {"items": {"api_key=SECRET"}, "path": Path("/tmp/api_key=SECRET")}
            )
        )
        self.assertNotIn("SECRET", json.dumps(value))

    def test_duplicate_pending_records_survive_a_partial_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            journal.start()
            real = journal._append_line
            with mock.patch.object(journal, "_append_line", side_effect=OSError("down")):
                journal.append({"message": "dup"})
                journal.append({"message": "dup"})
            calls = {"n": 0}

            def flaky(path, payload):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("second failed")
                return real(path, payload)

            with mock.patch.object(journal, "_append_line", side_effect=flaky):
                self.assertEqual(journal.flush_pending(), 1)
            self.assertEqual(len(journal.pending), 1)
            self.assertEqual(len(journal.records()), 1)

    def test_render_run_markdown_redacts_command_and_timestamps(self):
        rendered = recovery.render_run_markdown(
            "run-1",
            status="completed",
            records=[],
            started_at="api_key=START",
            finished_at="token=FINISH",
            command="run --api-key SECRET api_key=OTHER",
        )
        for secret in ("START", "FINISH", "SECRET", "OTHER"):
            self.assertNotIn(secret, rendered)

    def test_cli_credential_flags_mask_scheme_and_token(self):
        for command in (
            "run --authorization Digest SECRET",
            "run --authorization Negotiate SECRET",
            "run --token Bearer SECRET",
            "run --api-key SECRET",
        ):
            with self.subTest(command=command):
                redacted = recovery.redact_text(command)
                self.assertNotIn("SECRET", redacted)
                self.assertIn("<redacted>", redacted)
        rendered = recovery.render_run_markdown(
            "run-1",
            status="completed",
            records=[],
            command="run --authorization Digest SECRET",
        )
        self.assertNotIn("SECRET", rendered)

    def test_documented_recovery_helpers_are_exported(self):
        for name in ("normalize_status", "review_required", "audit_gaps"):
            self.assertIn(name, recovery.__all__)


class ComponentRegressionTests(unittest.TestCase):
    """F04/F19/F20/F21/F23/F39/F40: manifest validation and parsing."""

    @staticmethod
    def _git(path, *args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.com",
                *args,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def _repo(self, directory):
        root = Path(directory) / "repo"
        root.mkdir()
        self._git(root, "init", "-q")
        (root / "a.txt").write_text("a\n")
        self._git(root, "add", ".")
        self._git(root, "commit", "-q", "-m", "first")
        return root

    def test_frozen_and_skipped_rows_validate_dirty_type(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory)
            document = {
                "copy_id": "c",
                "repos": [
                    {"path": ".", "commit": "a", "dirty": "false"},
                    {"path": "sub", "commit": None, "dirty": 0, "skipped": "x"},
                ],
            }
            problems = components.manifest_problems(frozen, document)
        self.assertGreaterEqual(
            sum("not a boolean" in problem for problem in problems), 2
        )

    def test_duplicate_path_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._repo(directory)
            commit = self._git(root, "rev-parse", "HEAD").strip()
            document = {
                "copy_id": "c",
                "repos": [
                    {"path": ".", "commit": "0" * 40, "dirty": False},
                    {"path": ".", "commit": commit, "dirty": False},
                ],
            }
            problems = components.manifest_problems(root, document)
        self.assertTrue(any("duplicate" in problem for problem in problems), problems)

    def test_nested_tracked_manifest_modification_is_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self._git(root, "init", "-q")
            (root / "sub").mkdir()
            (root / "sub" / "repo-commits.json").write_text("one\n")
            (root / "a.txt").write_text("a\n")
            self._git(root, "add", ".")
            self._git(root, "commit", "-q", "-m", "first")
            (root / "sub" / "repo-commits.json").write_text("TWO\n")
            rows = components.collect_components(root)
        self.assertTrue(rows[0]["dirty"])

    def test_parenthesized_deinitialized_submodule_path_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inner = base / "inner"
            inner.mkdir()
            self._git(inner, "init", "-q")
            (inner / "b.txt").write_text("b\n")
            self._git(inner, "add", ".")
            self._git(inner, "commit", "-q", "-m", "inner")
            root = base / "repo"
            root.mkdir()
            self._git(root, "init", "-q")
            (root / "a.txt").write_text("a\n")
            self._git(root, "add", ".")
            self._git(root, "commit", "-q", "-m", "outer")
            self._git(
                root,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-q",
                str(inner),
                "sub (v1)",
            )
            self._git(root, "commit", "-q", "-m", "add submodule")
            self._git(root, "submodule", "deinit", "-q", "-f", "sub (v1)")
            self.assertEqual(components._repos(root), [".", "sub (v1)"])

    def test_extra_cannot_override_canonical_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = components.write_manifest(
                root,
                [],
                extra={
                    "copy_id": "attacker",
                    "repos": [{"path": ".", "commit": "x", "dirty": False}],
                    "meta": 1,
                },
            )
            self.assertNotEqual(document["copy_id"], "attacker")
            self.assertEqual(document["repos"], [])
            self.assertEqual(document["meta"], 1)
            self.assertEqual(components.read_manifest(root)["copy_id"], document["copy_id"])

    def test_manifest_row_rejects_non_boolean_dirty(self):
        with self.assertRaises(Exception):
            components._manifest_row({"path": ".", "commit": "a", "dirty": "false"})

    def test_deep_manifest_json_is_a_controlled_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repo-commits.json"
            depth = 100000
            path.write_text('{"a":' * depth + "1" + "}" * depth)
            with self.assertRaises(Exception) as caught:
                components.read_manifest(Path(directory))
            self.assertNotIsInstance(caught.exception, RecursionError)
            with self.assertRaises(Exception):
                components.write_manifest(Path(directory), [])


class UtilsAndDocsRegressionTests(unittest.TestCase):
    """F09/F27/F28/F32/F33/F35/F36/F38: utilities, guards and docs."""

    def test_deep_duration_cache_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deep.json"
            depth = 100000
            path.write_text('{"a":' * depth + "1" + "}" * depth)
            self.assertEqual(testperf.load_durations(path), {})
            testperf.save_durations(path, {"a": 1.0})

    def test_nested_test_modules_are_detected(self):
        import check_test_growth

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub").mkdir()
            (root / "sub" / "test_new.py").write_text("")
            (root / "tests" / "sub").mkdir(parents=True)
            (
                root / "tests" / "sub" / "test_fix_bugs_verified_20270101.py"
            ).write_text("")
            self.assertEqual(
                check_test_growth.root_level_tests(root), ["sub/test_new.py"]
            )
            self.assertEqual(
                check_test_growth.unexpected_run_modules(root / "tests"),
                ["sub/test_fix_bugs_verified_20270101.py"],
            )

    def test_make_scratch_path_preserves_shell_metacharacters(self):
        make = shutil.which("make")
        true = shutil.which("true")
        if make is None or true is None:
            self.skipTest("make/true not installed")
        with tempfile.TemporaryDirectory() as directory:
            weird = Path(directory) / "weird $HOME `true` \"dq\" 'sq'"
            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            completed = subprocess.run(
                [
                    make,
                    "test",
                    "PYTHON=%s" % true,
                    "TEST_TMPDIR=%s" % weird,
                ],
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(weird.is_dir())

    def test_documented_version_examples_match_version(self):
        root = Path(__file__).resolve().parents[1]
        version = (root / "agent_common" / "VERSION").read_text(encoding="utf-8").strip()
        api = (root / "API.md").read_text(encoding="utf-8")
        init = (root / "agent_common" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn('"version": "%s"' % version, api)
        self.assertIn('"%s"' % version, init)
        self.assertNotIn('"version": "0.9.1"', api)
        self.assertNotIn('"version": "0.9.0"', init)

    def test_readme_mentions_release_copy_hashing(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("not a property a script needs to hash", readme)
        self.assertIn("sync-check", readme)
        self.assertIn("--copies", readme)

    def test_claude_model_arg_rejects_cross_family_raw_model(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.claude_model_arg(selection, raw_model="gpt-6.1-sol")

    def test_selection_problem_validates_raw_model_without_a_selection_model(self):
        selection = model_runtime.AgentSelection(harness="dsh", model=None)
        with mock.patch.object(
            model_runtime, "_endpoint_catalog", return_value=[{"id": "a"}, {"id": "b"}]
        ):
            problem = model_runtime.selection_problem(
                selection, raw_model="https://user:pw@host/v1"
            )
        self.assertIn("pass --agent-model-name", problem)
        self.assertNotEqual(
            model_runtime.selection_problem(selection, raw_model="no-such"), ""
        )

    def test_selection_problem_accepts_default_sentinel_raw_model(self):
        selection = model_runtime.AgentSelection(harness="dsh", model=None)
        self.assertEqual(
            model_runtime.agent_model_choice("default"), model_runtime.MODEL_DEFAULT
        )
        self.assertEqual(
            model_runtime.selection_problem(selection, raw_model="default"), ""
        )

    def test_overlay_rejects_whitespace_padded_provider_fields(self):
        base = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        mapping = {
            "qwen38-27b": "qwen3.8-27b",
            "dots3-note-preview": "dots3-note-prev",
            "deepseek-flash": "deepseek-flash",
            "gpt-sol": "gpt-6.1-sol",
            "claude-opus": "claude-opus-5-5",
        }
        for field, value in (
            ("provider", " dots "),
            ("api_key_env", " DOTS_API_KEY "),
        ):
            document = json.loads(json.dumps(base))
            for entry in document["models"]:
                if entry["id"] == "dots3-note-prev":
                    entry[field] = value
            table = {
                key: {"id": ident, "context_window": 1, "max_tokens": 1}
                for key, ident in mapping.items()
            }
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model_catalog.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(Exception):
                    catalog.overlay_catalog(table, path, missing_is_fatal=True)


class DshEventPathCredentialRegressionTests(unittest.TestCase):
    """F15: detail["url"] uses the same free-text credential redactor."""

    def test_url_path_credential_is_redacted_in_record_and_one_line(self):
        failure = dsh_events.classify_turn_end(
            {
                "type": "turn_end",
                "reason": {
                    "kind": "error",
                    "error": {
                        "message": "transport failed for "
                        "https://host/v1/api_key=SECRET"
                    },
                },
            }
        )
        record = failure.as_record()
        self.assertNotIn("SECRET", record["url"])
        self.assertNotIn("SECRET", failure.one_line())


class CliFlagRedactionTests(unittest.TestCase):
    """F01: CLI credential flags are scrubbed by every shared redactor path."""

    def test_cli_flag_secret_is_scrubbed_on_every_public_path(self):
        secret = "ZzSecret42"
        command = "--api-key " + secret
        self.assertNotIn(
            secret, json.dumps(model_runtime.redact_prep_object({"args": command}))
        )
        self.assertNotIn(
            secret,
            model_runtime._redacted_endpoint_text(command),
        )
        self.assertNotIn(secret, endpoint._redact_free_text_credentials(command))
        self.assertNotIn(
            secret,
            redaction._redact_value_text(command),
        )
        selection = model_runtime.AgentSelection(
            harness="dsh",
            model="https://host/v1",
            model_name=command,
        )
        self.assertNotIn(secret, json.dumps(selection.to_record()))
        patch = model_runtime.dsh_patch_text(
            model_runtime.AgentSelection(
                harness="dsh", model="https://host/v1?x=--api-key%20" + secret
            )
        )
        self.assertNotIn(secret, patch)
        safe, _secret = endpoint.split_endpoint_credentials(
            "https://host/v1?args=--api-key%20" + secret
        )
        self.assertNotIn(secret, safe)
        self.assertNotIn(
            secret, check_model_catalog._redacted_url(
                "https://h/v1?x=--api-key%20" + secret
            )
        )
        self.assertNotIn(
            secret, check_cross_repo_consistency._redacted(
                "https://h/v1?x=--api-key%20" + secret
            )
        )
        auth = "run --authorization Digest " + secret
        self.assertNotIn(secret, redaction._redact_value_text(auth))
        self.assertNotIn(secret, endpoint._redact_free_text_credentials(auth))
        self.assertNotIn(secret, model_runtime._redacted_endpoint_text(auth))


class MappingKeyRedactionTests(unittest.TestCase):
    """F04: credential-bearing mapping keys are scrubbed, collision-safe."""

    def test_credential_bearing_keys_are_scrubbed(self):
        secret = "ZzSecret44"
        redacted = recovery.redact_value(
            {"api_key=" + secret: "v1", "https://u:%s@host" % secret: "v2"}
        )
        self.assertEqual(len(redacted), 2)
        self.assertEqual(set(redacted.values()), {"v1", "v2"})
        self.assertNotIn(secret, json.dumps(redacted))
        diagnostic = recovery.Diagnostic(
            recovery.TIER_ERROR,
            "X",
            "op",
            "msg",
            context={"headers": {"https://u:%s@host" % secret: "v"}},
        )
        self.assertNotIn(secret, json.dumps(diagnostic.record_context()))

    def test_colliding_redacted_keys_keep_every_value(self):
        secret = "ZzSecret45"
        redacted = recovery.redact_value(
            {"api_key=" + secret: "first", "api_key=<redacted>": "second"}
        )
        self.assertEqual(len(redacted), 2)
        self.assertEqual(set(redacted.values()), {"first", "second"})
        self.assertNotIn(secret, json.dumps(redacted))

    def test_bytes_credential_key_is_scrubbed(self):
        secret = "ZzSecret46"
        redacted = recovery.redact_value(
            {("api_key=" + secret).encode("utf-8"): "v"}
        )
        safe = recovery._json_safe(redacted)
        self.assertNotIn(secret, json.dumps(safe))
        self.assertNotIn(secret, repr(redacted))

    def test_journal_never_persists_a_key_credential(self):
        secret = "ZzSecret47"
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            journal.start()
            journal.append(
                {
                    "event_id": "r-0001",
                    "sequence": 1,
                    "context": {"https://u:%s@host" % secret: "v"},
                }
            )
            text = (Path(directory) / "rec" / "recovery.jsonl").read_text(
                encoding="utf-8"
            )
        self.assertNotIn(secret, text)


class EndpointFragmentCredentialSplitTests(unittest.TestCase):
    """F05: non-http/scheme-less fragment credentials are split out."""

    def test_non_http_and_scheme_less_fragment_credentials_are_split(self):
        for url in (
            "ftp://host/v1#api_key=SECRET",
            "//host/v1#api_key=SECRET",
            "host/v1#api_key=SECRET",
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(secret, "SECRET")
                self.assertNotIn("SECRET", safe)

    def test_malformed_userinfo_keeps_the_documented_empty_secret(self):
        safe, secret = endpoint.split_endpoint_credentials(
            "https://user:pw@[bad/v1"
        )
        self.assertNotIn("pw", safe)
        self.assertEqual(secret, "")


class DefaultSentinelRawModelTests(unittest.TestCase):
    """F08: raw model validation applies to both config-owned shapes."""

    def test_unknown_raw_model_on_sentinel_is_rejected_like_model_none(self):
        for selection in (
            model_runtime.AgentSelection(harness="dsh", model="default"),
            model_runtime.AgentSelection(harness="dsh", model=None),
        ):
            with self.subTest(model=selection.model):
                problem = model_runtime.selection_problem(
                    selection, raw_model="no-such"
                )
                self.assertIn("unknown model", problem)
                with self.assertRaises(model_runtime.ConfigError):
                    model_runtime.dsh_patch_text(
                        selection, raw_model="no-such"
                    )

    def test_raw_default_is_no_override_for_the_bare_sentinel(self):
        for selection in (
            model_runtime.AgentSelection(harness="dsh", model="default"),
            model_runtime.AgentSelection(harness="dsh", model=None),
        ):
            with self.subTest(model=selection.model):
                self.assertEqual(
                    model_runtime.dsh_patch_text(
                        selection, raw_model="default"
                    ),
                    "",
                )
                self.assertEqual(
                    model_runtime.selection_problem(
                        selection, raw_model="default"
                    ),
                    "",
                )

    def test_known_raw_model_still_selects_its_provider(self):
        selection = model_runtime.AgentSelection(
            harness="dsh", model="default"
        )
        patch = model_runtime.dsh_patch_text(
            selection, raw_model="qwen38-27b"
        )
        self.assertIn("provider: qwen", patch)

    def test_config_owned_codex_still_forwards_an_unknown_raw_model(self):
        for selection in (
            model_runtime.AgentSelection(harness="gpt-codex", model="default"),
            model_runtime.AgentSelection(harness="gpt-codex", model=None),
        ):
            with self.subTest(model=selection.model):
                self.assertEqual(
                    model_runtime.selection_problem(
                        selection, raw_model="my-gpt-7"
                    ),
                    "",
                )


class ModelQueryCredentialRedactionTests(unittest.TestCase):
    """F09: public model-query helpers never return an embedded credential."""

    def test_credential_bearing_model_query_is_redacted(self):
        secret = "ZzSecret42"
        url = "https://h/v1?model=api_key=" + secret
        self.assertNotIn(secret, endpoint.endpoint_query_model(url))
        selection = model_runtime.AgentSelection(harness="dsh", model=url)
        self.assertNotIn(secret, selection.effective_model_id())
        model_name, _context, _error = model_runtime.resolve_endpoint_model(
            selection, probe=False
        )
        self.assertNotIn(secret, model_name)

    def test_non_credential_model_query_is_unchanged(self):
        self.assertEqual(
            endpoint.endpoint_query_model("https://h/v1?model=qwen"), "qwen"
        )


class CorruptCommitFileTests(unittest.TestCase):
    """F10: an invalid UTF-8 COMMIT file falls back instead of raising."""

    def test_invalid_utf8_commit_file_does_not_crash_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "agent_common"
            shutil.copytree(
                Path(__file__).resolve().parents[1] / "agent_common",
                package,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            (package / "COMMIT").write_bytes(b"\xff\xfe")
            code = (
                "import sys, json\n"
                "sys.path.insert(0, %r)\n"
                "from agent_common import describe, source_commit\n"
                "print(json.dumps({'commit': source_commit(), "
                "'description': describe()}))\n" % directory
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip())
        self.assertTrue(payload["description"]["commit"])
        self.assertNotIn("UnicodeDecodeError", completed.stderr)


class DegradedRunStatusTests(unittest.TestCase):
    """F14: degraded recovery outcomes cannot be reported as completed."""

    @staticmethod
    def record(outcome="degraded", **overrides):
        payload = dict(
            run_id="r",
            event_id="e-0001",
            timestamp="2026-01-01T00:00:00Z",
            sequence=1,
            code="PARTIAL_RESULT",
            tier=2,
            operation="op",
            failure="f",
            recovery_action="a",
            outcome=outcome,
            omissions=["omitted"],
            affected_outputs=["/out"],
            validation="checked",
            human_review=(outcome != "retried"),
        )
        payload.update(overrides)
        return recovery.RecoveryRecord(**payload)

    def test_finalize_reconciles_completed_with_degraded_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            journal.start()
            manifest = journal.finalize(
                "completed",
                summary={
                    "events": 1,
                    "outcomes": {"degraded": 1},
                    "review_codes": ["PARTIAL_RESULT"],
                },
            )
            saved = json.loads(
                (Path(directory) / "rec" / "run.json").read_text(
                    encoding="utf-8"
                )
            )
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(saved["status"], "partial")
        self.assertIn("review", manifest["status_detail"])

    def test_finalize_reconciles_completed_with_degraded_record(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            journal.start()
            journal.append(self.record().to_dict())
            manifest = journal.finalize("completed")
        self.assertEqual(manifest["status"], "partial")

    def test_render_reconciles_completed_with_degraded_record(self):
        rendered = recovery.render_run_markdown(
            "r", status="completed", records=[self.record()]
        )
        self.assertIn("Status: **partial**", rendered)
        self.assertNotIn("Status: **completed**", rendered)

    def test_clean_and_retried_runs_stay_completed(self):
        rendered = recovery.render_run_markdown(
            "r",
            status="completed",
            records=[self.record(outcome="retried")],
        )
        self.assertIn("Status: **completed**", rendered)
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            journal.start()
            manifest = journal.finalize(
                "completed", summary={"outcomes": {"retried": 1}}
            )
        self.assertEqual(manifest["status"], "completed")


def _duration_worker(path, prefix, count, start_path):
    from agent_common import testperf as _testperf

    # A file-based start barrier avoids multiprocessing's /dev/shm-backed
    # semaphores, which fail in sandboxes with a read-only /dev/shm.
    deadline = time.monotonic() + 30
    while not Path(start_path).exists():
        if time.monotonic() > deadline:
            raise RuntimeError("start barrier timed out")
        time.sleep(0.005)
    for index in range(count):
        _testperf.save_durations(
            Path(path), {"%s_%d" % (prefix, index): 1.0}
        )


class ConcurrentDurationCacheTests(unittest.TestCase):
    """F16: concurrent save_durations calls keep every measurement."""

    def test_concurrent_save_durations_keeps_every_key(self):
        count = 50
        workers = 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durations.json"
            start_path = Path(directory) / "start"
            processes = [
                multiprocessing.Process(
                    target=_duration_worker,
                    args=(str(path), "proc%d" % index, count, str(start_path)),
                )
                for index in range(workers)
            ]
            for process in processes:
                process.start()
            start_path.write_text("go", encoding="utf-8")
            for process in processes:
                process.join(timeout=60)
                self.assertEqual(process.exitcode, 0)
            document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(document), workers * count)


class RecordRawModelTests(unittest.TestCase):
    """F17: to_record validates raw overrides and records endpoint routes."""

    def test_cross_family_raw_override_is_rejected_by_to_record(self):
        selection = model_runtime.AgentSelection(
            harness="dsh", model="qwen38-27b"
        )
        with self.assertRaises(model_runtime.ConfigError):
            selection.to_record(raw_model="deepseek-flash")

    def test_sentinel_and_none_raw_endpoint_populate_route(self):
        for model in ("default", None):
            with self.subTest(model=model):
                selection = model_runtime.AgentSelection(
                    harness="dsh", model=model, model_name="custom"
                )
                record = selection.to_record(raw_model="https://host/v1")
                self.assertEqual(record["endpoint"], "https://host/v1")
                self.assertEqual(record["model_name"], "custom")
                self.assertEqual(record["id"], "https://host/v1")
        for model in ("default", None):
            with self.subTest(model=model):
                record = model_runtime.AgentSelection(
                    harness="dsh", model=model
                ).to_record(raw_model="https://host/v1")
                self.assertEqual(record["endpoint"], "https://host/v1")
                self.assertEqual(record["model_name"], "default")

    def test_sentinel_raw_known_model_record_reflects_effective_selection(self):
        selection = model_runtime.AgentSelection(
            harness="dsh", model="default"
        )
        record = selection.to_record(raw_model="deepseek-flash")
        self.assertEqual(record["model"], "deepseek-flash")
        self.assertEqual(record["id"], "deepseek-flash")


class RetrySchedulePolicyTypeTests(unittest.TestCase):
    """F18: only None loads defaults; other non-mappings are errors."""

    def test_falsy_non_mapping_policy_is_rejected(self):
        for value in ([], "", 0, False):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    llm_retry.RetrySchedule(value)

    def test_none_and_empty_mapping_use_defaults(self):
        self.assertEqual(llm_retry.RetrySchedule(None).max_retries, 10)
        self.assertEqual(llm_retry.RetrySchedule({}).max_retries, 10)


class FormatDiagnosticRedactionTests(unittest.TestCase):
    """F19: format_diagnostic redacts credentials like Diagnostic.formatted."""

    def test_format_diagnostic_redacts_credential_message(self):
        secret = "ZzSecret43"
        message = "api_key=" + secret
        rendered = recovery.format_diagnostic(
            recovery.TIER_ERROR, "X", message
        )
        self.assertNotIn(secret, rendered)
        self.assertIn("<redacted>", rendered)
        diagnostic = recovery.Diagnostic(
            recovery.TIER_ERROR, "X", "op", message
        )
        self.assertEqual(rendered, diagnostic.formatted)
        self.assertNotIn(secret, diagnostic.formatted)


class CatalogMissingProviderTests(unittest.TestCase):
    """F23: a catalog omitting provider falls back by family, not DeepSeek."""

    def test_claude_without_provider_routes_to_anthropic(self):
        entries = {
            "claude-opus": {
                key: value
                for key, value in model_runtime.AGENT_MODELS[
                    "claude-opus"
                ].items()
                if key != "dsh_provider"
            }
        }
        selection = model_runtime.AgentSelection(
            harness="dsh", model="claude-opus"
        )
        with mock.patch.dict(model_runtime.AGENT_MODELS, entries):
            patch = model_runtime.dsh_patch_text(selection)
        self.assertIn('provider: "anthropic"', patch)

    def test_gpt_without_provider_routes_to_openai(self):
        entries = {
            "gpt-sol": {
                key: value
                for key, value in model_runtime.AGENT_MODELS[
                    "gpt-sol"
                ].items()
                if key != "dsh_provider"
            }
        }
        selection = model_runtime.AgentSelection(
            harness="dsh", model="gpt-sol"
        )
        with mock.patch.dict(model_runtime.AGENT_MODELS, entries):
            patch = model_runtime.dsh_patch_text(selection)
        self.assertIn('provider: "openai"', patch)


class EndpointRedactionWaveTests(unittest.TestCase):
    """F01/F02/F03/F04/F35: encoded query credentials and URL identity."""

    def test_double_encoded_query_credentials_are_detected_and_split(self):
        secret = "SUPERSECRET123"
        url = "https://h/v1?x=a%2526api_key%253D" + secret
        safe, extracted = endpoint.split_endpoint_credentials(url)
        self.assertNotIn(secret, safe)
        self.assertEqual(extracted, secret)
        self.assertIn("embedded credential", endpoint.endpoint_credentials(url))
        self.assertTrue(redaction.query_carries_credential("x=a%26api_key%3D" + secret))
        self.assertTrue(llm_retry._query_carries_credential("x=a%26api_key%3D" + secret))
        self.assertNotIn(
            secret, redaction._redact_value_text(url)
        )
        self.assertNotIn(
            secret, model_runtime._non_secret_query(url)
        )
        self.assertNotIn(secret, check_model_catalog._redacted_url(url))
        self.assertNotIn(secret, check_cross_repo_consistency._redacted(url))

    def test_encoded_credential_query_key_is_detected_and_split(self):
        url = "https://h/v1?api%255Fkey=SECRET"
        safe, extracted = endpoint.split_endpoint_credentials(url)
        self.assertNotIn("SECRET", safe)
        self.assertEqual(extracted, "SECRET")
        self.assertTrue(endpoint.endpoint_credentials(url))
        self.assertTrue(redaction.query_carries_credential("api%255Fkey=SECRET"))

    def test_embedded_credentials_agree_between_public_and_private_predicates(self):
        for query in ("x=api_key=SECRET", "y=token=SECRET", "redirect=https://u:pw@h/v1"):
            with self.subTest(query=query):
                self.assertTrue(redaction.query_carries_credential(query))
                self.assertTrue(llm_retry._query_carries_credential(query))

    def test_split_keeps_query_spelling_when_no_credential_exists(self):
        for url in (
            "https://h/v1?a=1;b=2",
            "https://h/v1?flag",
            "https://h/v1?x=a%20b",
            "https://h/v1?x=%41",
            "https://h/v1?a=1&&b=2",
        ):
            with self.subTest(url=url):
                self.assertEqual(endpoint.split_endpoint_credentials(url), (url, ""))

    def test_endpoint_base_strips_root_credential_slash(self):
        self.assertEqual(
            endpoint.endpoint_base("https://host/api_key=SECRET"), "https://host"
        )

    def test_opaque_scheme_address_with_credential_query_is_preserved(self):
        self.assertEqual(
            redaction._redact_value_text("mailto:alice@example.com?token=SECRET"),
            "mailto:alice@example.com?token=<redacted>",
        )
        self.assertEqual(
            redaction._redact_value_text("mailto:alice@example.com"),
            "mailto:alice@example.com",
        )


class RecoveryWaveTests(unittest.TestCase):
    """F05/F06/F07/F09/F10/F11/F13/F16: journal and report durability."""

    def test_redact_value_scans_arbitrary_objects_and_non_string_keys(self):
        secret = "SUPERSECRET123"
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
            context={
                Path("/tmp/api_key=" + secret): 1,
                "err": ValueError("api_key=" + secret),
            },
        )
        rendered = json.dumps(record.to_dict())
        self.assertNotIn(secret, rendered)

    def test_start_and_failed_start_redact_run_id_and_fallback_filename(self):
        secret = "SECRET123"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = recovery.RecoveryJournal(
                root / "rec", "run-token=" + secret
            )
            self.assertTrue(journal.start({}))
            saved = (root / "rec" / "run.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, saved)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            fallback = root / "fallback"
            journal = recovery.RecoveryJournal(
                blocker / "rec",
                "run-token=" + secret,
                fallback_directory=fallback,
            )
            self.assertFalse(journal.start())
            files = list(fallback.iterdir())
            self.assertTrue(files)
            for path in files:
                self.assertNotIn(secret, path.name)
                self.assertNotIn(secret, path.read_text(encoding="utf-8"))

    def test_fallback_report_preserves_earlier_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fallback = root / "fallback"
            fallback.mkdir()
            report = recovery.MarkdownReport(
                root / "missing" / "RECOVERY.md",
                fallback_path=fallback / "RECOVERY.md",
            )
            report.upsert_section("r1", "one")
            report.upsert_section("r2", "two")
            text = (fallback / "RECOVERY.md").read_text(encoding="utf-8")
            self.assertIn("recovery-run:r1", text)
            self.assertIn("recovery-run:r2", text)
            self.assertEqual(report.read(), text)
            report.upsert_section(
                "live",
                recovery.render_run_markdown(
                    "live", status="in_progress", records=[]
                ),
            )
            self.assertEqual(report.mark_interrupted("live"), 0)

    def test_finalize_considers_pending_records_for_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            journal = recovery.RecoveryJournal(blocker / "rec", "r1")
            self.assertFalse(journal.start())
            self.assertFalse(
                journal.append(
                    {
                        "outcome": "degraded",
                        "human_review": True,
                        "event_id": "r1-0001",
                    }
                )
            )
            self.assertEqual(len(journal.pending), 1)
            manifest = journal.finalize("completed")
            self.assertEqual(manifest["status"], "partial")
            self.assertEqual(manifest["pending_events"], 1)

    def test_shared_fallback_directory_keeps_runs_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fallback = root / "fallback"
            b1 = root / "b1"
            b2 = root / "b2"
            b1.write_text("x", encoding="utf-8")
            b2.write_text("x", encoding="utf-8")
            j1 = recovery.RecoveryJournal(
                b1 / "rec", "r1", fallback_directory=fallback
            )
            j2 = recovery.RecoveryJournal(
                b2 / "rec", "r2", fallback_directory=fallback
            )
            j1.append({"code": "a"})
            j2.append({"code": "b"})
            self.assertEqual(
                [item["event_id"] for item in j1.records()], ["r1-0001"]
            )
            self.assertEqual(
                [item["event_id"] for item in j2.records()], ["r2-0001"]
            )

    def test_guard_work_keeps_original_failure_and_caller_code(self):
        controller = recovery.RecoveryController(run_id="r")

        def boom():
            raise RuntimeError("ORIGINAL_CAUSE")

        def bad_fallback(exc):
            raise ValueError("FALLBACK_CAUSE")

        result = controller.guard_work(
            "op", boom, code="CALLER_CODE", fallback=bad_fallback
        )
        rendered = json.dumps(result.record.to_dict())
        self.assertIn("ORIGINAL_CAUSE", rendered)
        self.assertIn("CALLER_CODE", rendered)
        self.assertIn("FALLBACK_CAUSE", rendered)

    def test_finalize_handles_infinite_summary_count(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(Path(directory) / "rec", "r")
            manifest = journal.finalize(
                "completed",
                summary={"outcomes": {"degraded": float("inf")}},
            )
            self.assertEqual(manifest["status"], "partial")

    def test_report_surrogate_body_becomes_report_write_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fallback = root / "fallback"
            fallback.mkdir()
            report = recovery.MarkdownReport(
                root / "RECOVERY.md", fallback_path=fallback / "RECOVERY.md"
            )
            with self.assertRaises(recovery.ReportWriteError):
                report.upsert_section("r1", "body \ud800")
            self.assertEqual(list(root.glob(".RECOVERY.md.tmp-*")), [])


class ModelRuntimeWaveTests(unittest.TestCase):
    """F22/F24/F26/F29/F30/F31: diagnostic and artifact redaction."""

    def test_error_messages_do_not_echo_credentials(self):
        secret = "SUPERSECRET123"
        cases = [
            lambda: model_runtime.agent_harness_choice("token=" + secret),
            lambda: model_runtime.resolve_agent_selection(
                harness="https://u:%s@h/v1" % secret, model="qwen38-27b"
            ),
            lambda: model_runtime.resolve_agent_selection(
                legacy_agent="token=" + secret
            ),
        ]
        for call in cases:
            with self.assertRaises((ValueError, model_runtime.ConfigError)) as caught:
                call()
            self.assertNotIn(secret, str(caught.exception))
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_REASONING_EFFORT": "token=" + secret}, clear=False
        ):
            with self.assertRaises(model_runtime.ConfigError) as caught:
                model_runtime.reasoning_effort_override()
            self.assertNotIn(secret, str(caught.exception))
        with mock.patch.object(model_runtime, "REJECT_ENDPOINT_CREDENTIALS", False):
            with self.assertRaises(model_runtime.ConfigError) as caught:
                model_runtime.resolve_agent_selection(
                    harness="gpt-codex",
                    model="https://user:%s@host/v1" % secret,
                )
            self.assertNotIn(secret, str(caught.exception))

    def test_prep_object_redacts_mappings_bytes_and_keys(self):
        from types import MappingProxyType

        secret = "SUPERSECRET123"
        mapping = MappingProxyType({"api_key": secret})
        self.assertNotIn(secret, repr(model_runtime.redact_prep_object(mapping)))
        self.assertNotIn(
            secret,
            repr(model_runtime.redact_prep_object({"h": ("api_key=" + secret).encode()})),
        )
        selection = model_runtime.AgentSelection(
            harness="dsh",
            model="m",
            prep_json={"x=https://u:%s@h" % secret: 1},
        )
        self.assertNotIn(secret, repr(selection))
        self.assertNotIn(secret, json.dumps(selection.to_record()))

    def test_to_record_rejects_unsupported_sentinel_raw_overrides(self):
        for harness in ("gpt-codex", "claude-code"):
            with self.subTest(harness=harness):
                selection = model_runtime.AgentSelection(
                    harness=harness, model="default"
                )
                with self.assertRaises(model_runtime.ConfigError):
                    selection.to_record(raw_model="https://user:pw@host/v1")
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.AgentSelection(
                harness="gpt-codex", model="default"
            ).to_record(raw_model="claude-opus")

    def test_provider_defaults_key_env_tracks_catalog_reload(self):
        original = model_runtime._MODEL_CATALOG_PATH
        document = json.loads(original.read_text(encoding="utf-8"))
        for entry in document["models"]:
            if entry["id"] == "dots3-note-prev":
                entry["api_key_env"] = "CUSTOM_DOTS_KEY"
            if entry["id"] == "qwen3.8-27b":
                entry["api_key_env"] = "CUSTOM_QWEN_KEY"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            model_runtime._MODEL_CATALOG_PATH = path
            try:
                model_runtime.reload_model_catalog()
                self.assertEqual(
                    model_runtime.model_fact("dots3-note-preview", "api_key_env"),
                    "CUSTOM_DOTS_KEY",
                )
                self.assertEqual(
                    model_runtime.API_PROVIDER_DEFAULTS["dots"]["key_env"],
                    "CUSTOM_DOTS_KEY",
                )
                self.assertEqual(
                    model_runtime.API_PROVIDER_DEFAULTS["qwen"]["key_env"],
                    "CUSTOM_QWEN_KEY",
                )
            finally:
                model_runtime._MODEL_CATALOG_PATH = original
                model_runtime.reload_model_catalog()

    def test_generated_yaml_does_not_leak_model_credentials(self):
        secret = "SUPERSECRET123"
        overlay = llm_retry.dots_dsh_overlay(
            model="api_key=" + secret,
            base_url="https://host/v1",
            context_window=1000,
            max_tokens=100,
        )
        self.assertNotIn(secret, overlay)
        self.assertNotIn(
            secret, llm_retry.compaction_basic_yaml(model="api_key=" + secret)
        )

    def test_malformed_policy_sections_are_rejected_not_silently_defaulted(self):
        for policy in ({"retry": []}, {"dots": "bad"}, {"compaction": 3}):
            policy = dict(policy, schema_version=1)
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    llm_retry._merge_policy(policy)
        self.assertEqual(
            llm_retry._merge_policy({"schema_version": 1, "retry": None})["retry"][
                "max_retries"
            ],
            10,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_policy.json"
            path.write_text(
                json.dumps({"schema_version": 1, "retry": []}), encoding="utf-8"
            )
            loaded = llm_retry.load_policy(path)
            self.assertEqual(
                loaded["retry"]["max_retries"],
                llm_retry.DEFAULT_POLICY["retry"]["max_retries"],
            )


class UtilityWaveTests(unittest.TestCase):
    """F17/F19/F20/F33/F34/F37-F41/F43: utility and checker fixes."""

    def test_chat_refusal_and_error_channels_are_unfinished(self):
        refusal = chat.classify_answer(
            {
                "finish_reason": "stop",
                "message": {"content": None, "refusal": "no"},
            },
            100,
        )
        self.assertEqual(refusal.kind, chat.ANSWER_UNFINISHED)
        self.assertTrue(refusal.message)
        error = chat.classify_answer(
            {
                "finish_reason": "stop",
                "message": {"content": "ok"},
                "error": {"message": "boom"},
            },
            100,
        )
        self.assertEqual(error.kind, chat.ANSWER_UNFINISHED)
        self.assertIn("boom", error.message)

    def test_dsh_failure_text_is_one_line(self):
        failure = dsh_events.classify_turn_end(
            {
                "type": "turn_end",
                "reason": {
                    "kind": "error",
                    "error": {"message": "line1\nline2\r\nline3"},
                },
            }
        )
        self.assertNotIn("\n", failure.message)
        self.assertNotIn("\n", failure.one_line())
        self.assertNotIn("\n", failure.detail.get("excerpt", ""))

    def test_save_durations_heals_unrelated_nan_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durations.json"
            path.write_text('{"a": [NaN], "b": [1.0]}', encoding="utf-8")
            testperf.save_durations(path, {"c": 2.0})
            document = json.loads(path.read_text(encoding="utf-8"))
            json.dumps(document, allow_nan=False)
            self.assertEqual(document["b"], [1.0])
            self.assertEqual(document["c"], [2.0])

    def test_scratch_root_tries_next_tmpfs_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            created = second / "tests-ok"
            calls = []

            def fake_mkdtemp(prefix, dir=None):
                calls.append(dir)
                if Path(dir) == first:
                    raise OSError("no space")
                return str(created)

            with mock.patch.object(
                testperf, "TMPFS_CANDIDATES", (str(first), str(second))
            ), mock.patch.object(
                testperf, "is_tmpfs", return_value=True
            ), mock.patch.object(
                testperf.shutil, "disk_usage", return_value=mock.Mock(free=10**12)
            ), mock.patch.object(
                testperf.tempfile, "mkdtemp", side_effect=fake_mkdtemp
            ):
                result, owned = testperf.scratch_root("NO_SUCH_ENV")
            self.assertEqual(result, created)
            self.assertTrue(owned)
            self.assertEqual(calls, [str(first), str(second)])

    def test_prep_proxy_closes_response_when_header_write_fails(self):
        from email.message import Message
        from agent_common import proxy as proxy_module

        class Response:
            closed = False
            headers = Message()
            status = 200

            def close(self):
                self.closed = True

        response = Response()

        class Opener:
            def open(self, request, timeout=None):
                return response

        handler = object.__new__(model_runtime._PrepProxyHandler)
        handler.server = mock.Mock(target_base="https://host/v1", target_query="", prep={})
        handler.path = "/v1/chat"
        handler.headers = Message()
        handler.wfile = io.BytesIO()
        handler.request_version = "HTTP/1.0"
        handler.requestline = "GET /v1/chat HTTP/1.0"
        handler._headers_buffer = []
        handler.command = "GET"
        handler.send_response = mock.Mock(side_effect=OSError("client gone"))
        with mock.patch.object(proxy_module, "_PREP_OPENER", Opener()):
            with self.assertRaises(OSError):
                handler._forward("GET")
        self.assertTrue(response.closed)

    def test_prep_proxy_reports_truncated_body_reason(self):
        from email.message import Message

        handler = object.__new__(model_runtime._PrepProxyHandler)
        handler.server = mock.Mock(target_base="https://host/v1", target_query="", prep={})
        handler.path = "/v1/chat"
        handler.headers = Message()
        handler.headers["Content-Length"] = "100"
        handler.rfile = io.BytesIO(b"")
        handler.wfile = io.BytesIO()
        handler.request_version = "HTTP/1.0"
        handler.requestline = "POST /v1/chat HTTP/1.0"
        handler._headers_buffer = []
        handler.command = "POST"
        handler.do_POST()
        output = handler.wfile.getvalue().decode("utf-8")
        self.assertIn("truncated request body", output)
        self.assertNotIn("invalid Content-Length header", output)

    def test_vocabulary_problem_fails_shared_checks(self):
        for module in (check_model_catalog, check_llm_policy):
            with self.subTest(module=module.__name__):
                output = io.StringIO()
                with mock.patch.object(
                    redaction, "VOCABULARY_PROBLEM", "damaged vocabulary"
                ), contextlib.redirect_stdout(output):
                    code = module.main()
                self.assertEqual(code, 1)
                self.assertIn("damaged vocabulary", output.getvalue())

    def test_model_catalog_requires_served_default_reasoning_level(self):
        document = json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )
        for entry in document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry.pop("default_reasoning_level", None)
                entry.pop("default_reasoning_evidence", None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            output = io.StringIO()
            with mock.patch.object(
                check_model_catalog, "CANONICAL", path
            ), mock.patch.object(
                check_model_catalog, "COPIES", []
            ), contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        self.assertEqual(code, 1)
        self.assertIn("missing default_reasoning_level", output.getvalue())

    def test_llm_policy_copies_reports_policy_digest(self):
        policy_digest = check_llm_policy.digest(check_llm_policy.CANONICAL_JSON)
        module_digest = check_llm_policy.digest(check_llm_policy.CANONICAL_MODULE)
        self.assertNotEqual(policy_digest[:16], module_digest[:16])
        with tempfile.TemporaryDirectory() as directory:
            copy_dir = Path(directory)
            (copy_dir / "llm_policy.json").write_bytes(
                check_llm_policy.CANONICAL_JSON.read_bytes()
            )
            (copy_dir / "llm_retry.py").write_bytes(
                check_llm_policy.CANONICAL_MODULE.read_bytes()
            )
            output = io.StringIO()
            with mock.patch.object(
                check_llm_policy, "COPIES", (copy_dir,)
            ), mock.patch.object(
                check_llm_policy.sys, "argv", ["check_llm_policy.py", "--copies"]
            ), contextlib.redirect_stdout(output):
                code = check_llm_policy.main()
        self.assertEqual(code, 0)
        self.assertIn(policy_digest[:16], output.getvalue())
        self.assertNotIn(module_digest[:16], output.getvalue())

    def test_test_growth_reports_non_utf8_module(self):
        import check_test_growth

        with tempfile.TemporaryDirectory() as directory:
            tests_dir = Path(directory) / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_bad.py").write_bytes(b"\xff\xfe\x00")
            stats = check_test_growth.measure(tests_dir)
            self.assertEqual(stats["modules"], 1)
            self.assertEqual(
                check_test_growth.unreadable_modules(tests_dir),
                ["test_bad.py"],
            )

    def test_conftest_docstring_describes_tests_suite(self):
        text = (
            Path(__file__).resolve().parents[1] / "conftest.py"
        ).read_text(encoding="utf-8")
        self.assertIn("tests/test_*.py", text)
        self.assertNotIn("top-level ``test_*.py`` set", text)


def _git_20261219(path: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


class EndpointWave20261219Tests(unittest.TestCase):
    def test_root_credential_is_removed_everywhere(self):
        for raw in ("api_key=SECRET", "api_key=SECRET/foo"):
            with self.subTest(raw=raw):
                self.assertNotIn("SECRET", endpoint.redact_endpoint_url(raw))
                safe, secret = endpoint.split_endpoint_credentials(raw)
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")
                with self.assertRaises(Exception) as caught:
                    endpoint.endpoint_base(raw)
                self.assertNotIn("SECRET", str(caught.exception))

    def test_plain_userinfo_still_exposes_query_secret(self):
        raw = "user@host/v1?api_key=SECRET"
        self.assertEqual(
            endpoint.endpoint_credentials(raw), "query parameter 'api_key'"
        )
        safe, secret = endpoint.split_endpoint_credentials(raw)
        self.assertEqual(secret, "SECRET")
        self.assertNotIn("SECRET", safe)

    def test_bare_url_userinfo_in_query_or_fragment_is_scrubbed(self):
        url = "https://host/v1#https://user:pw@evil/v1"
        self.assertTrue(endpoint.endpoint_credentials(url))
        safe, secret = endpoint.split_endpoint_credentials(url)
        self.assertEqual(secret, "pw")
        self.assertNotIn("pw", safe)
        self.assertNotIn("user:pw@", safe)
        self.assertNotIn("pw", recovery.redact_text(url))
        query_url = "https://host/v1?user:pw@evil/v1"
        self.assertTrue(endpoint.endpoint_credentials(query_url))
        safe, secret = endpoint.split_endpoint_credentials(query_url)
        self.assertEqual(secret, "pw")
        self.assertNotIn("pw", safe)

    def test_unreadable_encoded_secret_is_extracted_consistently(self):
        import urllib.parse

        encoded = "api_key=SECRET"
        for _ in range(70):
            encoded = urllib.parse.quote(encoded, safe="")
        http_query = endpoint.split_endpoint_credentials(
            "https://host/v1?api_key=" + encoded
        )[1]
        http_fragment = endpoint.split_endpoint_credentials(
            "https://host/v1#x=" + encoded
        )[1]
        non_http_query = endpoint.split_endpoint_credentials(
            "//host/v1?api_key=" + encoded
        )[1]
        for value in (http_query, http_fragment, non_http_query):
            self.assertTrue(value)
            self.assertNotEqual(value, "api_key")
        self.assertEqual(http_query, http_fragment)
        self.assertEqual(http_query, non_http_query)

    def test_credential_only_root_path_normalizes_to_host(self):
        raw = "https://host/api_key=SECRET"
        self.assertEqual(endpoint.split_endpoint_credentials(raw)[0], "https://host")
        self.assertEqual(endpoint.redact_endpoint_url(raw), "https://host")
        proxy = llm_retry.RetryProxy(raw)
        self.assertEqual(proxy.upstream_base, "https://host")
        self.assertEqual(proxy.target_path("/chat/completions"), "/chat/completions")
        self.assertEqual(llm_retry._overlay_base_url(raw), "https://host")

    def test_percent_encoded_delimiters_hide_no_credential(self):
        url = "https://host/v1?api_key%3DSECRET"
        self.assertTrue(endpoint.endpoint_credentials(url))
        safe, secret = endpoint.split_endpoint_credentials(url)
        self.assertEqual(secret, "SECRET")
        self.assertNotIn("SECRET", safe)
        self.assertNotIn("SECRET", recovery.redact_text(url))
        self.assertNotIn(
            "SECRET", model_runtime._normalized_patch_base_url(url)
        )
        with self.assertRaises(ValueError):
            llm_retry.RetryProxy(url)
        fragment = "https://host/v1#api_key%3DSECRET"
        safe, secret = endpoint.split_endpoint_credentials(fragment)
        self.assertEqual(secret, "SECRET")
        self.assertNotIn("SECRET", safe)
        self.assertNotIn("SECRET", recovery.redact_text(fragment))


class ModelRuntimeWave20261219Tests(unittest.TestCase):
    def test_caller_named_endpoint_key_wins_over_url_secret(self):
        with mock.patch.object(model_runtime, "REJECT_ENDPOINT_CREDENTIALS", False):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="https://u:pw@host/v1"
            )
            with mock.patch.dict(os.environ, {"OTHER_KEY": "EXPLICIT"}, clear=True):
                env = model_runtime.selection_env(
                    selection, endpoint_api_key_env="OTHER_KEY"
                )
                request_key = model_runtime._endpoint_request_key(
                    selection, endpoint_api_key_env="OTHER_KEY"
                )
        self.assertEqual(env, {"OTHER_KEY": "EXPLICIT"})
        self.assertEqual(request_key, "EXPLICIT")

    def test_provider_model_env_override_reaches_codex_and_record(self):
        for var, model, override in (
            ("PAPER_QWEN_MODEL", "qwen38-27b", "my-qwen"),
            ("PAPER_DOTS_MODEL", "dots3-note-preview", "my-dots-model"),
        ):
            with self.subTest(var=var):
                with mock.patch.dict(os.environ, {var: override}, clear=True):
                    selection = model_runtime.resolve_agent_selection(
                        harness="dsh", model=model
                    )
                    record = selection.to_record()
                    args = model_runtime.codex_provider_args(selection)
                    claude = model_runtime.claude_environment(selection)
                    patch = model_runtime.dsh_patch_text(selection)
                self.assertEqual(record["id"], override)
                self.assertIn('model="%s"' % override, args)
                self.assertEqual(claude["ANTHROPIC_MODEL"], override)
                self.assertIn('model: "%s"' % override, patch)

    def test_capacity_overrides_and_env_validate_on_every_route(self):
        for model, kwargs in (
            ("deepseek-flash", {"context_window_override": 0}),
            ("claude-opus", {"max_tokens_override": 0}),
            ("gpt-sol", {"context_window_override": -5}),
        ):
            with self.subTest(model=model):
                selection = model_runtime.resolve_agent_selection(
                    harness="dsh", model=model
                )
                with self.assertRaises(model_runtime.ConfigError):
                    model_runtime.dsh_patch_text(selection, **kwargs)
        with mock.patch.dict(
            os.environ, {"PAPER_QWEN_CONTEXT_WINDOW": "-1"}, clear=True
        ):
            codex = model_runtime.resolve_agent_selection(
                harness="gpt-codex", model="qwen38-27b"
            )
            with self.assertRaises(model_runtime.ConfigError):
                model_runtime.codex_provider_args(codex)

    def test_bytes_header_pair_value_is_redacted(self):
        rendered = model_runtime.redact_prep_object(
            {b"name": b"X-Api-Key", b"value": b"sk-live"}
        )
        self.assertNotIn("sk-live", repr(rendered))
        self.assertEqual(rendered.get("value"), "[REDACTED]")

    def test_generated_patch_and_overlay_config_values_are_redacted(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        self.assertNotIn(
            "pw",
            model_runtime.dsh_patch_text(
                selection, provider_override="https://u:pw@host/v1"
            ),
        )
        self.assertNotIn(
            "SECRET",
            model_runtime.dsh_patch_text(
                selection, endpoint_api_key_env="api_key=SECRET"
            ),
        )
        self.assertNotIn(
            "pw",
            llm_retry.compaction_basic_yaml(
                {
                    "dots": {"compaction_provider": "https://u:pw@host"},
                    "compaction": {"summarization_max_tokens": 100},
                },
                "",
                "m",
            ),
        )
        self.assertNotIn(
            "pw",
            llm_retry.dots_dsh_overlay(
                model="m",
                base_url="https://h/v1",
                context_window=100,
                max_tokens=10,
                provider="https://u:pw@host/v1",
            ),
        )
        self.assertNotIn(
            "SECRET",
            llm_retry.dots_dsh_overlay(
                model="m",
                base_url="https://h/v1",
                context_window=100,
                max_tokens=10,
                regular_api_key_env="api_key=SECRET",
            ),
        )


class LLMRetryWave20261219Tests(unittest.TestCase):
    def test_extreme_policy_values_do_not_overflow(self):
        policy = {
            "schema_version": 1,
            "retry": {
                "initial_delay_seconds": 1e308,
                "multiplier": 2,
                "max_delay_seconds": 1e308,
                "max_retries": 1,
                "jitter_ratio": 0,
                "retry_after_cap_seconds": 1e308,
            }
        }
        with self.assertRaises(ValueError):
            llm_retry._merge_policy(policy)
        for render in (
            lambda: llm_retry.retry_policy_yaml(policy),
            lambda: llm_retry.dots_dsh_overlay(
                policy,
                model="m",
                base_url="https://h/v1",
                context_window=100,
                max_tokens=10,
            ),
        ):
            with self.assertRaises((ValueError, model_runtime.ConfigError)):
                render()

    def test_unsupported_policy_schema_version_falls_back(self):
        document = json.loads(
            Path("agent_common/llm_policy.json").read_text(encoding="utf-8")
        )
        document["schema_version"] = 99
        document["retry"]["max_retries"] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            loaded = llm_retry.load_policy(path)
        self.assertEqual(
            loaded["retry"]["max_retries"],
            llm_retry.DEFAULT_POLICY["retry"]["max_retries"],
        )
        with self.assertRaises(ValueError):
            llm_retry._merge_policy(document)

    def test_upstream_response_and_error_bodies_are_bounded(self):
        class EndlessResponse:
            headers = {}

            def __init__(self):
                self.read_args = []

            def read(self, size=-1):
                self.read_args.append(size)
                if size is None or size < 0:
                    raise AssertionError("unbounded read")
                return b"x" * min(size, 64)

            def close(self):
                pass

        response = EndlessResponse()
        handler = object.__new__(llm_retry._RetryProxyHandler)
        handler._send_error = mock.Mock()
        handler._send = mock.Mock()
        with mock.patch.object(llm_retry, "MAX_RESPONSE_BODY_BYTES", 16):
            handler._relay(200, [], response)
        self.assertTrue(response.read_args)
        self.assertTrue(all(size > 0 for size in response.read_args))
        handler._send_error.assert_called_once()
        self.assertIn("larger", handler._send_error.call_args[0][1])

    def test_duplicate_provider_and_compaction_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            llm_retry.dots_dsh_overlay(
                model="m",
                base_url="https://h/v1",
                context_window=100,
                max_tokens=10,
                provider="dots-compaction",
            )


class RecoveryWave20261219Tests(unittest.TestCase):
    def test_credential_bearing_run_id_keeps_event_ids_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(directory, "api_key=SECRET")
            journal.start()
            journal.append(
                {
                    "event_id": "api_key=SECRET-0001",
                    "sequence": 1,
                    "outcome": "recorded",
                    "code": "X",
                }
            )
            journal.append(
                {
                    "event_id": "api_key=SECRET-0002",
                    "sequence": 2,
                    "outcome": "recorded",
                    "code": "X",
                }
            )
            records = journal.records()
            raw_lines = (Path(directory) / "recovery.jsonl").read_text(
                encoding="utf-8"
            )
            journal.append({"sequence": 3, "outcome": "recorded", "code": "Y"})
            journal.append({"sequence": 4, "outcome": "recorded", "code": "Z"})
            all_records = journal.records()
        self.assertEqual(len(records), 2)
        self.assertEqual(len({item["event_id"] for item in records}), 2)
        self.assertNotIn("SECRET", raw_lines)
        self.assertEqual(len(all_records), 4)
        self.assertEqual(
            len({item["event_id"] for item in all_records}), 4
        )

    def test_distinct_credential_run_ids_do_not_share_fallback_names(self):
        first = recovery.RecoveryJournal(
            "/tmp/a", "api_key=AAA", fallback_directory="/tmp/fb"
        )
        second = recovery.RecoveryJournal(
            "/tmp/b", "api_key=BBB", fallback_directory="/tmp/fb"
        )
        self.assertNotEqual(
            first._fallback_events_path().name,
            second._fallback_events_path().name,
        )
        self.assertNotIn("AAA", first._fallback_events_path().name)
        self.assertNotIn("BBB", second._fallback_events_path().name)

    def test_mark_interrupted_ignores_quoted_status_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            report = recovery.MarkdownReport(Path(directory) / "RECOVERY.md")
            report.upsert_section("old", "Status: **in_progress** quoted")
            report.upsert_section("done", "Status: **completed**\n\nStatus: **in_progress**")
            report.upsert_section("crashed", "Status: **in_progress**")
            report.upsert_section("active", "Status: **in_progress**")
            changed = report.mark_interrupted("active")
            text = report.read()
        self.assertEqual(changed, 1)
        old = text.split("<!-- recovery-run:done -->")[0]
        self.assertIn("Status: **in_progress** quoted", old)
        done = text.split("<!-- recovery-run:done -->")[1].split(
            "<!-- recovery-run:crashed -->"
        )[0]
        self.assertIn("Status: **completed**", done)
        self.assertIn("Status: **in_progress**", done)
        crashed = text.split("<!-- recovery-run:crashed -->")[1].split(
            "<!-- recovery-run:active -->"
        )[0]
        self.assertIn("Status: **INTERRUPTED**", crashed)
        active = text.split("<!-- recovery-run:active -->")[1]
        self.assertIn("Status: **in_progress**", active)

    def test_diagnostic_repr_does_not_expose_credentials(self):
        diagnostic = recovery.Diagnostic(
            recovery.TIER_ERROR,
            "X",
            "op",
            "api_key=SECRET",
            context={"api_key": "SECRET"},
        )
        self.assertNotIn("SECRET", repr(diagnostic))
        self.assertNotIn("SECRET", str(diagnostic))
        self.assertIn("<redacted>", diagnostic.formatted)
        self.assertEqual(
            json.dumps(diagnostic.record_context()), '{"api_key": "<redacted>"}'
        )

    def test_policy_errors_redact_run_id_and_filename(self):
        with self.assertRaises(Exception) as caught:
            recovery.RecoveryJournal("/tmp/x", "user:pw@host/run")
        self.assertNotIn("pw", str(caught.exception))
        with tempfile.TemporaryDirectory() as directory:
            report = recovery.MarkdownReport(Path(directory) / "RECOVERY.md")
            with self.assertRaises(Exception) as caught:
                report.upsert_section("user:pw@host/run", "body")
        self.assertNotIn("pw", str(caught.exception))

    def test_huge_event_id_suffix_does_not_crash_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "recovery.jsonl").write_text(
                '{"event_id":"r-' + "9" * 5000 + '","sequence":1}\n',
                encoding="utf-8",
            )
            journal = recovery.RecoveryJournal(directory, "r")
            self.assertEqual(journal.next_event_id(), "r-0002")


class UtilityWave20261219Tests(unittest.TestCase):
    def test_fail_closed_vocabulary_covers_plural_credentials(self):
        names, suffixes, problem = redaction.load_vocabulary(
            Path("/nonexistent/credential_names.json")
        )
        self.assertTrue(problem)
        canonical_names, canonical_suffixes, _ = redaction.load_vocabulary(
            Path("agent_common/credential_names.json")
        )
        for spelling in ("tokens", "secrets"):
            self.assertTrue(
                redaction.credential_key(
                    spelling, names=names, suffixes=suffixes
                )
            )
            self.assertTrue(
                redaction.credential_key(
                    spelling,
                    names=canonical_names,
                    suffixes=canonical_suffixes,
                )
            )

    def test_modified_manifest_in_submodule_marks_it_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inner = base / "inner"
            inner.mkdir()
            _git_20261219(inner, "init", "-q")
            (inner / "repo-commits.json").write_text("one\n", encoding="utf-8")
            _git_20261219(inner, "add", ".")
            _git_20261219(inner, "commit", "-q", "-m", "inner")
            root = base / "repo"
            root.mkdir()
            _git_20261219(root, "init", "-q")
            (root / "a.txt").write_text("a\n", encoding="utf-8")
            _git_20261219(root, "add", ".")
            _git_20261219(root, "commit", "-q", "-m", "outer")
            _git_20261219(
                root,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-q",
                str(inner),
                "sub",
            )
            _git_20261219(root, "commit", "-q", "-m", "add submodule")
            (root / "sub" / "repo-commits.json").write_text(
                "TWO\n", encoding="utf-8"
            )
            rows = {row["path"]: row for row in components.collect_components(root)}
        self.assertTrue(rows["sub"]["dirty"])

    def test_catalog_check_fails_when_runtime_is_missing_a_model(self):
        import check_model_catalog

        saved = dict(model_runtime.AGENT_MODELS)
        try:
            model_runtime.AGENT_MODELS.pop("gpt-sol", None)
            output = io.StringIO()
            with mock.patch.object(check_model_catalog, "COPIES", ()), \
                    contextlib.redirect_stdout(output):
                code = check_model_catalog.main()
        finally:
            model_runtime.AGENT_MODELS.clear()
            model_runtime.AGENT_MODELS.update(saved)
        self.assertEqual(code, 1)
        self.assertIn("gpt-6.1-sol", output.getvalue())

    def test_probe_stderr_redacts_free_text_assignments(self):
        import check_cross_repo_consistency

        rendered = check_cross_repo_consistency._redacted_text(
            "probe failed: api_key=SECRET at https://host/v1?x=abc_key=SECRET"
        )
        self.assertNotIn("SECRET", rendered)

    def test_mixed_duration_list_ignores_the_whole_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durations.json"
            path.write_text(
                json.dumps({"a": [1.0, "junk"], "b": [1, 2, 3, 4, 5, 6]}),
                encoding="utf-8",
            )
            loaded = testperf.load_durations(path)
        self.assertEqual(loaded, {"b": 3.5})

    def test_save_durations_trims_unmeasured_task_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durations.json"
            path.write_text(
                json.dumps({"b": [1, 2, 3, 4, 5, 6]}), encoding="utf-8"
            )
            testperf.save_durations(path, {"c": 1.0}, samples=3)
            document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document["b"], [4, 5, 6])
        self.assertEqual(document["c"], [1.0])

    def test_build_dsh_argv_ignores_empty_extra_args_string(self):
        self.assertEqual(
            agent_cli.build_dsh_argv(extra_args=""),
            ["dsh", "--profile", "headless", "--json"],
        )
        self.assertEqual(
            agent_cli.build_dsh_argv(extra_args="--foo"),
            ["dsh", "--profile", "headless", "--json", "--foo"],
        )


class _CheckerMixin:
    def run_catalog(self, document):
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


class CredentialRedactionWaveTests(unittest.TestCase):
    """F01/F02/F03/F04/F05/F06/F07/F09/F10."""

    def test_deep_encoded_query_and_fragment_fail_closed(self):
        encoded = "api_key=SECRET"
        for _ in range(80):
            encoded = urllib.parse.quote(encoded, safe="")
        for url in (
            "https://host/v1?" + encoded,
            "https://host/v1#" + encoded,
        ):
            with self.subTest(url=url[:25]):
                self.assertNotIn("SECRET", recovery.redact_text(url))
                self.assertNotIn("SECRET", redaction._redact_value_text(url))
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertNotIn("SECRET", safe)
                self.assertTrue(secret)
                description = endpoint.endpoint_credentials(url)
                self.assertNotIn("SECRET", description)
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.resolve_agent_selection(
                        harness="dsh", model=url
                    )
                self.assertNotIn("SECRET", str(caught.exception))

    def test_recovery_redact_text_decodes_encoded_assignments(self):
        for text in ("api_key%3DSECRET", "api_key%253DSECRET"):
            with self.subTest(text=text):
                redacted = recovery.redact_text(text)
                self.assertNotIn("SECRET", redacted)
                self.assertIn("<redacted>", redacted)

    def test_prep_redaction_bytes_header_pairs_sets_paths_and_collisions(self):
        for obj in (
            {"headers": [[b"Authorization", b"SECRETV"]]},
            {"headers": [(b"Authorization", b"SECRETV")]},
            ["X-Api-Key", b"SECRETV"],
        ):
            with self.subTest(obj=repr(obj)[:30]):
                self.assertNotIn(
                    "SECRETV", repr(model_runtime.redact_prep_object(obj))
                )
        for obj in (
            {"x": {"api_key=SECRET"}},
            {"x": frozenset({"api_key=SECRET"})},
            {"x": Path("/tmp/api_key=SECRET")},
        ):
            with self.subTest(obj=repr(obj)[:30]):
                self.assertNotIn(
                    "SECRET", repr(model_runtime.redact_prep_object(obj))
                )
        selection = model_runtime.AgentSelection(
            harness="dsh", model="qwen38-27b", prep_json={"x": {"api_key=SECRET"}}
        )
        self.assertNotIn("SECRET", repr(selection))
        self.assertEqual(
            model_runtime.redact_prep_object(
                {"api_key=ONE": "a", "api_key=TWO": "b"}
            ),
            {"api_key=<redacted>": "a", "api_key=<redacted> (2)": "b"},
        )
        self.assertEqual(
            len(model_runtime.redact_prep_object({b"api_key": b"ONE", "api_key": "TWO"})),
            2,
        )

    def test_recovery_redact_value_recognizes_header_pairs(self):
        for obj in (
            {"headers": {"name": "Authorization", "value": "SECRET"}},
            {"headers": [["Authorization", "SECRET"]]},
            {"headers": [("X-Api-Key", "SECRET")]},
            {b"name": b"Authorization", b"value": b"SECRET"},
        ):
            with self.subTest(obj=repr(obj)[:30]):
                self.assertNotIn("SECRET", repr(recovery.redact_value(obj)))

    def test_credential_word_hostnames_with_ports_are_preserved(self):
        for url in (
            "http:///auth:8080/v1",
            "//auth:8080/v1",
            "ftp://token:443/v1",
            "auth:8080/v1",
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertIn("auth:8080" if "auth" in url else "token:443", safe)
                self.assertEqual(secret, "")
                self.assertEqual(endpoint._safe_endpoint_text(url), url)

    def test_netloc_and_malformed_userinfo_credentials_are_scrubbed(self):
        for url in (
            "https://api_key=SECRET/v1",
            "https://api_key=SECRET:8080/v1",
        ):
            with self.subTest(url=url):
                self.assertNotIn("SECRET", endpoint.redact_endpoint_url(url))
                self.assertTrue(endpoint.endpoint_credentials(url))
                self.assertNotIn(
                    "SECRET", endpoint.endpoint_credentials(url)
                )
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertNotIn("SECRET", safe)
                self.assertIn("SECRET", secret)
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.resolve_agent_selection(
                        harness="dsh", model=url
                    )
                self.assertNotIn("SECRET", str(caught.exception))
        malformed = "https://user:pw?@host/v1"
        self.assertNotIn("pw", endpoint.redact_endpoint_url(malformed))
        self.assertNotIn("pw", endpoint.endpoint_credentials(malformed))
        with self.assertRaises(model_runtime.ConfigError) as caught:
            endpoint.endpoint_base(malformed)
        self.assertNotIn("pw", str(caught.exception))


class VocabularyAndCatalogWaveTests(_CheckerMixin, unittest.TestCase):
    """F13/F16/F17/F22/F23/F24/F44."""

    def test_vocabulary_schema_version_is_validated_when_present(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v.json"
            for version in (99, True, "1", 1.0, None):
                with self.subTest(version=version):
                    path.write_text(
                        json.dumps(
                            {
                                "schema_version": version,
                                "names": ["api_key"],
                                "suffixes": ["_key"],
                            }
                        ),
                        encoding="utf-8",
                    )
                    _names, _suffixes, problem = redaction.load_vocabulary(path)
                    self.assertTrue(problem)
            path.write_text(
                json.dumps({"names": ["api_key"], "suffixes": ["_key"]}),
                encoding="utf-8",
            )
            self.assertEqual(redaction.load_vocabulary(path)[2], "")
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "names": ["api_key"],
                        "suffixes": ["_key"],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(redaction.load_vocabulary(path)[2], "")

    def test_credential_key_doc_matches_vocabulary(self):
        self.assertTrue(redaction.credential_key("tokens"))
        self.assertFalse(redaction.credential_key("prompt_tokens"))
        doc = redaction.credential_key.__doc__ or ""
        self.assertNotIn("only the singular", doc)
        self.assertIn("tokens", doc)

    def test_catalog_rejects_credential_shaped_api_key_env(self):
        document = json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )
        for entry in document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["api_key_env"] = "api_key=SECRET"
        table = {
            "qwen38-27b": {
                "id": "qwen3.8-27b",
                "context_window": 1,
                "max_tokens": 1,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(model_runtime.ConfigError) as caught:
                catalog.overlay_catalog(table, path, missing_is_fatal=True)
            self.assertNotIn("SECRET", str(caught.exception))
        code, output = self.run_catalog(document)
        self.assertEqual(code, 1)
        self.assertIn("bad api_key_env", output)
        self.assertNotIn("SECRET", output)
        original = model_runtime.AGENT_MODELS["qwen38-27b"].get("api_key_env")
        model_runtime.AGENT_MODELS["qwen38-27b"]["api_key_env"] = "api_key=SECRET"
        try:
            for action in (
                lambda: model_runtime.dsh_patch_text(
                    model_runtime.resolve_agent_selection(
                        harness="dsh", model="qwen38-27b"
                    )
                ),
                lambda: model_runtime.codex_provider_args(
                    model_runtime.resolve_agent_selection(
                        harness="gpt-codex", model="qwen38-27b"
                    )
                ),
            ):
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    action()
                self.assertNotIn("SECRET", str(caught.exception))
        finally:
            model_runtime.AGENT_MODELS["qwen38-27b"]["api_key_env"] = original

    def test_checker_redacts_malformed_catalog_values(self):
        document = json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )
        for entry in document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["base_url"] = ["https://user:pw@host/v1"]
                entry["provider"] = ["api_key=SECRET"]
        code, output = self.run_catalog(document)
        self.assertEqual(code, 1)
        self.assertIn("bad base_url", output)
        self.assertIn("bad provider", output)
        self.assertNotIn("pw", output)
        self.assertNotIn("SECRET", output)

    def test_checker_redacts_remaining_malformed_catalog_diagnostics(self):
        document = json.loads(
            check_model_catalog.CANONICAL.read_text(encoding="utf-8")
        )
        document["updated_at"] = "api_key=SECRET"
        for entry in document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["context_window"] = "api_key=SECRET"
                entry["verified_at"] = "api_key=SECRET"
                entry["chat_max_tokens"] = "api_key=SECRET"
            if entry["id"] == "gpt-6.1-sol":
                entry["default_reasoning_level"] = "api_key=SECRET"
        code, output = self.run_catalog(document)
        self.assertEqual(code, 1)
        self.assertNotIn("SECRET", output)
        self.assertIn("bad updated_at", output)
        self.assertIn("bad context_window", output)
        self.assertIn("bad verified_at", output)
        self.assertIn("bad chat_max_tokens", output)
        self.assertIn("must not carry default_reasoning_level", output)

    def test_cross_repo_compares_sanitized_catalog_base_url(self):
        document = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for entry in document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["base_url"] = "https://user:pw@qwen.example/v1"
        catalogue = {entry["id"]: entry for entry in document["models"]}
        observed = {}
        for model_id, entry in catalogue.items():
            item = {
                "context_window": entry["context_window"],
                "max_tokens": entry["max_tokens"],
            }
            if entry.get("chat_max_tokens") is not None:
                item["chat_max_tokens"] = entry["chat_max_tokens"]
            for field in (
                "base_url",
                "default_reasoning_level",
                "provider",
                "api_key_env",
            ):
                if entry.get(field):
                    item[field] = entry[field]
            if model_id == "qwen3.8-27b":
                item["base_url"] = "https://qwen.example/v1"
            observed[model_id] = item
        output = io.StringIO()
        with mock.patch.object(
            check_cross_repo_consistency,
            "_read_catalogue",
            return_value=(catalogue, ""),
        ), mock.patch.object(
            check_cross_repo_consistency, "probe", return_value=observed
        ):
            with contextlib.redirect_stdout(output):
                code = check_cross_repo_consistency.main()
        self.assertEqual(code, 0, output.getvalue())
        self.assertNotIn("pw", output.getvalue())

    def test_readme_narrows_copy_hash_scope_to_actual_files(self):
        readme = (
            Path(__file__).resolve().parents[1] / "README.md"
        ).read_text(encoding="utf-8")
        self.assertNotIn(
            "hashes each submodule copy against the canonical\nfiles", readme
        )
        self.assertIn("model_catalog.json", readme)
        self.assertIn("llm_policy.json", readme)
        self.assertIn("llm_retry.py", readme)

    def test_selection_problem_uses_catalog_key_env(self):
        original_path = model_runtime._MODEL_CATALOG_PATH
        document = json.loads(original_path.read_text(encoding="utf-8"))
        for entry in document["models"]:
            if entry["id"] == "dots3-note-prev":
                entry["api_key_env"] = "CUSTOM_DOTS_KEY"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            model_runtime._MODEL_CATALOG_PATH = path
            try:
                model_runtime.reload_model_catalog()
                with mock.patch.dict(os.environ, {}, clear=True):
                    selection = model_runtime.resolve_agent_selection(
                        harness="dsh", model="dots3-note-preview"
                    )
                    problem = model_runtime.selection_problem(selection)
            finally:
                model_runtime._MODEL_CATALOG_PATH = original_path
                model_runtime.reload_model_catalog()
        self.assertIn("Export CUSTOM_DOTS_KEY", problem)
        self.assertNotIn("DOTS_API_KEY is not set", problem)

    def test_catalog_overlay_api_key_env_rejections_are_credential_free(self):
        base = json.loads(
            Path("agent_common/model_catalog.json").read_text(encoding="utf-8")
        )
        for bad in (" api_key=SECRET ", ["api_key=SECRET"], "API_KEY\n"):
            document = json.loads(json.dumps(base))
            for entry in document["models"]:
                if entry["id"] == "qwen3.8-27b":
                    entry["api_key_env"] = bad
            table = {
                "qwen38-27b": {
                    "id": "qwen3.8-27b",
                    "context_window": 1,
                    "max_tokens": 1,
                }
            }
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "c.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    catalog.overlay_catalog(table, path, missing_is_fatal=True)
                message = str(caught.exception)
                self.assertNotIn("SECRET", message)
                self.assertNotIn("API_KEY", message)
                self.assertIn("api_key_env must be a non-empty string", message)

    def test_runtime_api_key_env_regex_rejects_trailing_newline(self):
        original = model_runtime.AGENT_MODELS["qwen38-27b"].get("api_key_env")
        try:
            for value in ("API_KEY\n", "API_KEY\r", "API_KEY\x00"):
                model_runtime.AGENT_MODELS["qwen38-27b"]["api_key_env"] = value
                with self.subTest(value=value):
                    with self.assertRaises(model_runtime.ConfigError):
                        model_runtime._provider_family_settings(
                            model_runtime.resolve_agent_selection(
                                harness="dsh", model="qwen38-27b"
                            )
                        )
        finally:
            model_runtime.AGENT_MODELS["qwen38-27b"]["api_key_env"] = original


class ModelRuntimeAndPolicyWaveTests(unittest.TestCase):
    """F19/F26/F29/F30/F34/F35/F38/F39."""

    def test_effective_agent_model_redacts_harness(self):
        for argv in (
            ["dsh", "--harness", "api_key=SECRET", "--model", "gpt-sol"],
            ["dsh", "--endpoint", "https://host/v1", "--harness", "api_key=SECRET"],
        ):
            with self.subTest(argv=argv):
                record = model_runtime.effective_agent_model(argv)
                self.assertNotIn("SECRET", json.dumps(record))
                self.assertIn("redacted", record["harness"])

    def test_partial_merge_preserves_legacy_mapping_contract(self):
        merged = llm_retry._merge_policy({"retry": {"max_retries": 2}})
        self.assertEqual(merged["schema_version"], 1)
        self.assertEqual(merged["retry"]["max_retries"], 2)
        self.assertEqual(
            llm_retry._merge_policy({}),
            llm_retry._merge_policy({"schema_version": 1}, _require_schema=True),
        )
        for version in (None, True, "1", 2):
            with self.subTest(version=version), self.assertRaises(ValueError):
                llm_retry._merge_policy({"schema_version": version})

    def test_full_policy_requires_present_schema_version(self):
        for document in ({}, {"retry": {"max_retries": 2}}):
            with self.subTest(document=document):
                with self.assertRaises(ValueError):
                    llm_retry._merge_policy(document, _require_schema=True)
        self.assertEqual(
            llm_retry._merge_policy(
                {"schema_version": 1, "retry": {"max_retries": 2}},
                _require_schema=True,
            )["retry"]["max_retries"],
            2,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_policy.json"
            path.write_text(
                json.dumps({"retry": {"max_retries": 2}}), encoding="utf-8"
            )
            with mock.patch.object(llm_retry, "__file__", str(path.with_suffix(".py"))):
                loaded = llm_retry.load_policy()
        self.assertEqual(
            loaded["retry"]["max_retries"],
            llm_retry.DEFAULT_POLICY["retry"]["max_retries"],
        )

    def test_explicit_legacy_policy_preserves_empty_retry_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.json"
            policy = {"retry": {"max_retries": 2, "retryable_http_statuses": []}}
            path.write_text(json.dumps(policy), encoding="utf-8")
            loaded = llm_retry.load_policy(path)
            self.assertEqual(loaded["retry"]["max_retries"], 2)
            self.assertEqual(loaded["retry"]["retryable_http_statuses"], [])
            policy["schema_version"] = None
            path.write_text(json.dumps(policy), encoding="utf-8")
            self.assertEqual(llm_retry.load_policy(path), llm_retry.DEFAULT_POLICY)

    def test_retry_schedule_validates_document_schema_and_sections(self):
        for document in (
            {"schema_version": 99, "retry": {"max_retries": 2}},
            {"schema_version": True, "retry": {}},
            {"dots": "bad", "retry": {}},
            {"compaction": {"compaction_retries": "2"}, "retry": {}},
        ):
            with self.subTest(document=document):
                with self.assertRaises(ValueError):
                    llm_retry.RetrySchedule(document)
        self.assertEqual(
            llm_retry.RetrySchedule({"retry": {"max_retries": 2}}).max_retries,
            2,
        )

    def test_deep_prep_json_is_rejected_with_config_error(self):
        for builder in (
            lambda: model_runtime.parse_prep_json(
                json.dumps(self._nested(200))
            ),
            lambda: model_runtime.resolve_agent_selection(
                harness="dsh",
                model="https://host/v1",
                prep_json=self._nested(200),
            ),
        ):
            with self.assertRaises(model_runtime.ConfigError):
                builder()

    @staticmethod
    def _nested(depth):
        value = {}
        cursor = value
        for _ in range(depth):
            cursor["x"] = {}
            cursor = cursor["x"]
        return value

    def test_env_base_url_preserves_query_value_ending_in_slash(self):
        with mock.patch.dict(
            os.environ,
            {"PAPER_DOTS_BASE_URL": "https://gateway.example/v1?path=/"},
            clear=True,
        ):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="dots3-note-preview"
            )
            self.assertEqual(
                model_runtime._provider_family_settings(selection)["base_url"],
                "https://gateway.example/v1?path=/",
            )
            patch = model_runtime.dsh_patch_text(selection)
        self.assertIn('baseURL: "https://gateway.example/v1?path=/"', patch)
        with mock.patch.dict(
            os.environ,
            {"PAPER_QWEN_BASE_URL": "https://gateway.example/v1?next=/"},
            clear=True,
        ):
            codex = model_runtime.resolve_agent_selection(
                harness="gpt-codex", model="qwen38-27b"
            )
            args = model_runtime.codex_provider_args(codex)
        self.assertIn(
            'model_providers.qwen.base_url="https://gateway.example/v1?next=/"',
            args,
        )

    def test_capacity_overrides_validate_and_are_not_silently_ignored(self):
        for model in ("deepseek-flash", "gpt-sol", "claude-opus"):
            with self.subTest(model=model):
                selection = model_runtime.resolve_agent_selection(
                    harness="dsh", model=model
                )
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.dsh_patch_text(
                        selection, max_tokens_override=9999999
                    )
                self.assertIn("below the context window", str(caught.exception))
                with self.assertRaises(model_runtime.ConfigError):
                    model_runtime.dsh_patch_text(
                        selection, max_tokens_override=1000
                    )
        qwen = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        patch = model_runtime.dsh_patch_text(qwen, max_tokens_override=1000)
        self.assertIn("maxTokens: 1000", patch)

    def test_duplicate_compaction_provider_is_config_error_from_patch(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="dots3-note-preview"
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.dsh_patch_text(
                selection, provider_override="dots-compaction"
            )

    def test_empty_policy_mapping_uses_defaults_not_ambient_file(self):
        fake = llm_retry._copy(llm_retry.DEFAULT_POLICY)
        fake["retry"]["max_retries"] = 77
        with mock.patch.object(llm_retry, "load_policy", return_value=fake):
            rendered = llm_retry.retry_policy_yaml({})
            self.assertIn("maxRetries: 10", rendered)
            self.assertNotIn("maxRetries: 77", rendered)
            self.assertEqual(
                llm_retry.dots_compaction({})["compaction_provider"],
                llm_retry.DEFAULT_POLICY["dots"]["compaction_provider"],
            )
            summary = llm_retry.compaction_basic_yaml({}, "", "m")
            self.assertIn("compaction-basic", summary)
            overlay = llm_retry.dots_dsh_overlay(
                {},
                model="m",
                base_url="https://h/v1",
                context_window=100,
                max_tokens=10,
            )
            self.assertIn("compaction-basic", overlay)


class ProxyComponentRecoveryWaveTests(unittest.TestCase):
    """F31/F32/F33/F40/F43."""

    def test_deep_merge_rejects_cycles_and_depth_through_lists(self):
        cyclic_list = []
        cyclic_list.append(cyclic_list)
        cyclic_mapping = {}
        cyclic_mapping["self"] = cyclic_mapping
        deep = []
        cursor = deep
        for _ in range(100):
            child = []
            cursor.append(child)
            cursor = child
        for override in (
            {"a": cyclic_list},
            {"a": [cyclic_mapping]},
            {"a": deep},
        ):
            with self.subTest(override=repr(override)[:30]):
                with self.assertRaises(model_runtime.ConfigError):
                    proxy.deep_merge({}, override)

    def test_write_manifest_is_safe_under_concurrency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"path": ".", "commit": "a" * 40, "dirty": False}] * 50
            barrier = threading.Barrier(4)
            errors = []

            def worker(index):
                barrier.wait()
                for _ in range(20):
                    try:
                        components.write_manifest(
                            root, rows, copy_id="c%d" % index
                        )
                    except Exception as exc:  # pragma: no cover - the bug
                        errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=(index,))
                for index in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            parsed = json.loads((root / "repo-commits.json").read_text())
            self.assertIn(parsed["copy_id"], {"c0", "c1", "c2", "c3"})
            self.assertEqual(
                list(root.glob("repo-commits.json.*.tmp")),
                [],
            )

    def test_compaction_proxy_target_normalizes_chat_completions_path(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="dots3-note-preview"
        )
        target = proxy.compaction_proxy_target(
            selection, base_url_override="https://h/v1/chat/completions"
        )
        self.assertEqual(target, "https://h/v1")
        server, base = proxy.start_compaction_proxy(target)
        try:
            self.assertTrue(base)
            self.assertEqual(
                server.target_path("/chat/completions"),
                "/v1/chat/completions",
            )
        finally:
            if server is not None:
                server.stop()

    def test_start_normalizes_superseded_in_progress_spellings(self):
        for previous_status in (
            "in progress",
            "in-progress",
            "in_progress",
            "interrupted",
        ):
            with self.subTest(
                previous_status=previous_status
            ), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "run.json").write_text(
                    json.dumps(
                        {
                            "run_id": "run-a",
                            "status": previous_status,
                            "started_at": "t",
                        }
                    ),
                    encoding="utf-8",
                )
                recovery.RecoveryJournal(root, "run-a").start(
                    {"command": "second"}
                )
                superseded = json.loads(
                    (root / "run.superseded.json").read_text(encoding="utf-8")
                )
                self.assertEqual(superseded["status"], "interrupted")
                self.assertIn("superseded", superseded["status_detail"])

    def test_start_preserves_a_completed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = recovery.RecoveryJournal(root / "rec", "run-a")
            first.start({"command": "first"})
            first.finalize(
                "completed",
                summary={"events": 3},
                exit_code=0,
            )
            second = recovery.RecoveryJournal(root / "rec", "run-a")
            second.start({"command": "second"})
            superseded = json.loads(
                (root / "rec" / "run.superseded.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(superseded["status"], "completed")
            self.assertIn("superseded", superseded["status_detail"])
            self.assertEqual(superseded["summary"], {"events": 3})
            self.assertEqual(superseded["metadata"], {"command": "first"})
            live = json.loads(
                (root / "rec" / "run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(live["status"], "in_progress")

    def test_durations_path_rejects_path_traversal_namespaces(self):
        with mock.patch.dict(
            os.environ,
            {"HOME": "/home/user", "XDG_CACHE_HOME": ""},
            clear=True,
        ):
            for namespace in (
                "../evil",
                "/absolute",
                "a/b",
                "a\\b",
                ".",
                "..",
                "",
                "bad\x00name",
            ):
                with self.subTest(namespace=namespace):
                    with self.assertRaises(ValueError):
                        testperf.durations_path(namespace, "X")
            self.assertEqual(
                testperf.durations_path("gdp", "X"),
                Path("/home/user/.cache/paper-test-durations/gdp.json"),
            )



class VerifiedFindingsWave20261225Tests(unittest.TestCase):
    """Regression tests for the 25 verified 2026-12-25 findings."""

    def test_turn_end_string_error_is_classified_and_retryable(self):
        for error, kind in (
            ("transport failed", dsh_events.FAILURE_TRANSPORT),
            ("HTTP 503 service unavailable", dsh_events.FAILURE_CAPACITY),
            (123, dsh_events.FAILURE_UNKNOWN),
        ):
            with self.subTest(error=error):
                failure = dsh_events.classify_turn_end(
                    {
                        "type": "turn_end",
                        "status": "error",
                        "reason": {"kind": "error", "error": error},
                    }
                )
                self.assertEqual(failure.kind, kind)
                if isinstance(error, str):
                    self.assertIn(str(error), failure.message)
                self.assertEqual(failure.retryable, kind in dsh_events.RETRYABLE_FAILURES)

    def test_run_with_recovery_keeps_caller_omissions_without_fallback(self):
        controller = recovery.RecoveryController(run_id="r", logger=lambda line: None)
        diagnostic = recovery.Diagnostic(
            recovery.TIER_ERROR, "X", "op", "boom"
        )

        def fail(_attempt):
            raise RuntimeError("failed")

        result = controller.run_with_recovery(
            diagnostic,
            "retry",
            fail,
            max_attempts=1,
            omissions=["skipped the widget"],
            affected_outputs=["out.md"],
            validation="none",
        )
        self.assertEqual(result.record.outcome, "exhausted")
        self.assertEqual(result.record.omissions, ["skipped the widget"])
        self.assertNotIn("exhausted result without omissions", recovery.audit_gaps(result.record))

    def test_compaction_proxy_target_never_returns_raw_credentials(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="dots3-note-preview"
        )
        for raw in (
            "https://user:pw@[bad/v1",
            "ftp://user:pw@host/v1",
            "https://api_key=SECRET/v1",
            "https://api%5Fkey=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                target = proxy.compaction_proxy_target(
                    selection, base_url_override=raw
                )
                self.assertNotIn("pw", target)
                self.assertNotIn("SECRET", target)
                self.assertNotEqual(target, raw)

    def test_authority_credential_assignments_are_never_hostless(self):
        for raw in (
            "https://api_key=SECRET/v1",
            "https://api_key:SECRET/v1",
            "https://api_key=SECRET:8080/v1",
            "https://api%5Fkey=SECRET/v1",
            "https://api%5Fkey:SECRET/v1",
            "https://api_key%3ASECRET/v1",
        ):
            with self.subTest(raw=raw):
                self.assertTrue(endpoint.endpoint_credentials(raw))
                redacted = endpoint.redact_endpoint_url(raw)
                self.assertNotIn("SECRET", redacted)
                self.assertNotIn(":///", redacted)
                safe, secret = endpoint.split_endpoint_credentials(raw)
                self.assertNotIn("SECRET", safe)
                self.assertNotIn(":///", safe)
                if "api_key=SECRET:8080" in raw:
                    self.assertIn("SECRET:8080", secret)
                else:
                    self.assertIn("SECRET", secret)
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    endpoint.endpoint_base(raw)
                self.assertNotIn("SECRET", str(caught.exception))

    def test_percent_encoded_authority_keys_are_detected_everywhere(self):
        for raw in ("https://api%5Fkey:SECRET/v1", "https://api_key%3ASECRET/v1"):
            with self.subTest(raw=raw):
                self.assertEqual(
                    endpoint.endpoint_credentials(raw),
                    "authority carries a credential",
                )
                self.assertNotIn("SECRET", recovery.redact_text(raw))
                with self.assertRaises(ValueError):
                    llm_retry._overlay_base_url(raw)
                with self.assertRaises(ValueError):
                    llm_retry.RetryProxy(raw)

    def test_overlay_and_retry_proxy_reject_authority_credentials(self):
        for raw in (
            "https://api_key=SECRET/v1",
            "https://api%5Fkey=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as overlay_error:
                    llm_retry.dots_dsh_overlay(
                        model="m",
                        base_url=raw,
                        context_window=100,
                        max_tokens=10,
                    )
                self.assertNotIn("SECRET", str(overlay_error.exception))
                with self.assertRaises(ValueError) as proxy_error:
                    llm_retry.RetryProxy(raw)
                self.assertNotIn("SECRET", str(proxy_error.exception))

    def test_invalid_port_errors_do_not_echo_credential_spelling(self):
        for raw in (
            "https://host:SECRET/v1",
            "https://auth:SECRET/v1",
            "https://host:api_key=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as proxy_error:
                    llm_retry.RetryProxy(raw)
                self.assertNotIn("SECRET", str(proxy_error.exception))
                self.assertNotIn("SECRET", endpoint.redact_endpoint_url(raw))
                safe, _secret = endpoint.split_endpoint_credentials(raw)
                self.assertNotIn("SECRET", safe)
                with self.assertRaises(model_runtime.ConfigError) as endpoint_error:
                    endpoint.endpoint_base(raw)
                self.assertNotIn("SECRET", str(endpoint_error.exception))

    def test_three_starts_keep_every_superseded_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "rec"
            for index in (1, 2, 3):
                journal = recovery.RecoveryJournal(root, "run%d" % index)
                journal.start()
                journal.finalize("completed", summary={"index": index})
            superseded = sorted(
                json.loads(path.read_text(encoding="utf-8"))["run_id"]
                for path in root.glob("run.superseded*.json")
            )
            self.assertEqual(superseded, ["run1", "run2"])

    def test_identical_no_event_id_lines_in_same_file_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            line = '{"sequence": 1, "x": "a"}'
            (root / "recovery.jsonl").write_text(
                line + "\n" + line + "\n", encoding="utf-8"
            )
            journal = recovery.RecoveryJournal(root, "r")
            self.assertEqual(len(journal.records()), 2)

    def test_short_mixed_case_basic_token_is_redacted(self):
        self.assertEqual(recovery.redact_text("Basic dXNlcjpwYXNz"), "Basic <redacted>")
        self.assertEqual(recovery.redact_text("Bearer dXNlcjpwYXNz"), "Bearer <redacted>")
        for text in ("Basic abcdefgh", "Basic Authentication failed"):
            with self.subTest(text=text):
                self.assertEqual(recovery.redact_text(text), text)

    def test_backslash_escaped_url_credentials_are_redacted_everywhere(self):
        escaped = r"https:\/\/user:pw@host\/v1"
        for value in (
            recovery.redact_text("log " + escaped),
            endpoint.redact_endpoint_url(escaped),
            model_runtime._redacted_endpoint_text(escaped),
        ):
            self.assertNotIn("pw", value)
        safe, secret = endpoint.split_endpoint_credentials(escaped)
        self.assertEqual(safe, "https://host/v1")
        self.assertNotIn("pw", safe)
        self.assertEqual(secret, "pw")
        with self.assertRaises(ValueError) as caught:
            model_runtime.agent_model_choice(escaped)
        self.assertNotIn("pw", str(caught.exception))

    def test_bare_credential_query_and_fragment_parameters_are_removed(self):
        for raw, expected in (
            ("https://host/v1?api_key", "https://host/v1"),
            ("https://host/v1#api_key", "https://host/v1"),
        ):
            with self.subTest(raw=raw):
                safe, secret = endpoint.split_endpoint_credentials(raw)
                self.assertEqual(safe, expected)
                self.assertEqual(secret, "")
                self.assertTrue(endpoint.endpoint_credentials(raw))
        self.assertEqual(
            endpoint.split_endpoint_credentials("https://host/v1?flag"),
            ("https://host/v1?flag", ""),
        )

    def test_one_slash_url_preserves_its_scheme(self):
        raw = "http:/user:pw@host/v1"
        self.assertEqual(endpoint._safe_endpoint_text(raw), "http://host/v1")
        self.assertEqual(endpoint.redact_endpoint_url(raw), "http://host/v1")
        self.assertEqual(
            endpoint.split_endpoint_credentials(raw), ("http://host/v1", "pw")
        )
        self.assertEqual(endpoint.endpoint_base(raw), "http://host/v1")

    def test_padded_or_invalid_dots_policy_strings_are_rejected(self):
        for field, value in (
            ("regular_api_key_env", " DOTS_API_KEY "),
            ("compaction_api_key_env", "DOTS API"),
            ("compaction_provider", " dots "),
            ("compaction_provider_label", " label "),
            ("compaction_api_key_aliases", [" DOTS_KEY "]),
            ("compaction_api_key_aliases", ["bad:name"]),
        ):
            with self.subTest(field=field, value=value):
                policy = llm_retry.load_policy()
                policy["dots"][field] = value
                with self.assertRaises(ValueError):
                    llm_retry._merge_policy(policy)

    def test_content_length_requires_ascii_decimal_spelling(self):
        for raw in ("+5", "1_0", " 5 ", "-1", "5\n"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    llm_retry._declared_content_length(
                        {"Content-Length": raw}
                    )

                class Response:
                    headers = {"Content-Length": raw}

                self.assertIsNone(llm_retry._declared_response_length(Response()))
        self.assertEqual(
            llm_retry._declared_content_length({"Content-Length": "5"}), 5
        )

    def test_prep_proxy_rejects_invalid_upstream_content_length(self):
        class BadLength(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.send_response(200)
                self.send_header(
                    "Content-Length", "abc" if "bad" in self.path else "-1"
                )
                self.end_headers()
                self.wfile.write(b"hello")

        upstream = _start_server(BadLength)
        base, error = proxy.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            for path in ("/v1/badcl", "/v1/negcl"):
                with self.subTest(path=path):
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", int(base.split(":")[2].split("/")[0]), timeout=5
                    )
                    connection.request("GET", path)
                    response = connection.getresponse()
                    body = response.read()
                    connection.close()
                    self.assertEqual(response.status, 502)
                    self.assertIn(b"invalid Content-Length", body)
        finally:
            proxy.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_git_non_missing_oserror_becomes_config_error(self):
        from agent_common.errors import ConfigError

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                components.subprocess, "run", side_effect=PermissionError("denied")
            ):
                with self.assertRaises(Exception) as caught:
                    components.is_git_work_tree(Path(directory))
                self.assertIsInstance(caught.exception, ConfigError)

    def test_run_named_prefixes_cover_non_dated_spellings(self):
        import check_test_growth

        for name in (
            "test_fix_bugs_verified_new.py",
            "test_fix_bugs_verified_2026-12-25.py",
            "test_agent_common_fix_bugs_new.py",
        ):
            self.assertTrue(check_test_growth.is_run_named(Path(name)))
        self.assertFalse(
            check_test_growth.is_run_named(Path("test_fix_bugs_regressions.py"))
        )

    def test_readme_documents_off_omission_and_catalog_checker_contract(self):
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("except\n`none`/`off`, which disables effort selection", readme)
        self.assertNotIn("`check_model_catalog.py` pins it", readme)
        self.assertIn("it does not pin a particular level value", readme)

    def test_shared_query_sanitizer_preserves_spelling_across_modules(self):
        url = "https://h/v1?path=/&api_key=SECRET"
        self.assertEqual(model_runtime._non_secret_query(url), "path=/")
        self.assertEqual(llm_retry._overlay_base_url(url), "https://h/v1?path=/")
        self.assertEqual(
            endpoint.split_endpoint_credentials(url)[0], "https://h/v1?path=/"
        )
        self.assertEqual(
            redaction._sanitize_query(
                "path=/&api_key=SECRET", endpoint._credential_key
            ),
            "path=/",
        )
        base, error = proxy.start_prep_proxy("https://h/v1?path=/", {})
        self.assertEqual(error, "")
        try:
            servers = list(llm_retry._PROXY_REGISTRY.targets(kind="prep"))
            self.assertIn("path=/", [getattr(s, "target_query", "") for s in servers])
        finally:
            proxy.stop_prep_proxy(base)

    def test_hostile_repr_does_not_abort_diagnostic_records(self):
        class Hostile:
            def __repr__(self):
                raise RuntimeError("boom")

            def __str__(self):
                raise RuntimeError("boom")

        self.assertEqual(
            recovery.redact_value({"k": Hostile()}), {"k": "<unprintable>"}
        )
        self.assertEqual(
            recovery._json_safe({"k": Hostile()}), {"k": "<unprintable>"}
        )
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
            context={"k": Hostile()},
        )
        self.assertIn("<unprintable>", json.dumps(record.to_dict()))

    def test_api_md_documents_retry_effort_none_for_absent_effort(self):
        api = (Path(__file__).resolve().parents[1] / "API.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("or no effort level was supplied", api)
        self.assertIsNone(
            chat.classify_answer(
                {"finish_reason": "stop", "message": {"content": ""}}, 100
            ).retry_effort
        )

    def test_effective_agent_model_ignores_option_as_model_value(self):
        record = model_runtime.effective_agent_model(
            ["dsh", "--profile", "headless", "--model", "--json"]
        )
        self.assertIsNone(record["name"])
        self.assertEqual(record["source"], "dsh profile")

    def test_embedded_bearer_query_and_fragment_secret_is_extracted(self):
        for url, safe_expected in (
            (
                "https://h/v1?q=Bearer%20SECRET",
                "https://h/v1?q=Bearer+%3Credacted%3E",
            ),
            (
                "https://h/v1#q=Bearer%20SECRET",
                "https://h/v1#q=Bearer+%3Credacted%3E",
            ),
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(safe, safe_expected)
                self.assertEqual(secret, "Bearer SECRET")

    def test_one_slash_normalization_preserves_opaque_and_file_uris(self):
        for raw in (
            "mailto:/alice@example.com",
            "urn:/isbn:123",
            "file:/tmp/foo",
            "C:/foo/bar",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(endpoint.endpoint_credentials(raw), "")
                self.assertEqual(endpoint._safe_endpoint_text(raw), raw)
                self.assertEqual(endpoint.redact_endpoint_url(raw), raw)
                self.assertEqual(
                    endpoint.split_endpoint_credentials(raw), (raw, "")
                )

    def test_generic_url_redactor_masks_credential_shaped_invalid_ports(self):
        for raw in (
            "https://host:SECRET/v1",
            "https://auth:SECRET/v1",
            "https://host:api_key=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                self.assertNotIn("SECRET", recovery.redact_text(raw))
                self.assertNotIn(
                    "SECRET",
                    redaction._redact_value_text(
                        raw, endpoint._credential_key, endpoint._authorization_key
                    ),
                )
        for raw in ("https://host:8080/v1", "https://host:bad/v1"):
            with self.subTest(raw=raw):
                self.assertEqual(recovery.redact_text(raw), raw)


class VerifiedFindingsWave20261226Tests(unittest.TestCase):
    """Regression tests for the 23 verified 2026-12-26 findings."""

    def test_invalid_port_credential_scrubbed_for_every_scheme_form(self):
        for raw in (
            "ftp://host:SECRET/v1",
            "//host:SECRET/v1",
            "http:///host:SECRET/v1",
        ):
            with self.subTest(raw=raw):
                self.assertNotIn("SECRET", endpoint.redact_endpoint_url(raw))
                safe, secret = endpoint.split_endpoint_credentials(raw)
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")
                with self.assertRaises(Exception) as caught:
                    endpoint.endpoint_base(raw)
                self.assertNotIn("SECRET", str(caught.exception))
        for raw in ("ftp://host:bad/v1", "//auth:8080/v1", "https://auth:8080/v1"):
            with self.subTest(raw=raw):
                self.assertEqual(endpoint.redact_endpoint_url(raw), raw)
                self.assertEqual(endpoint.split_endpoint_credentials(raw), (raw, ""))

    def test_percent_encoded_userinfo_is_scrubbed_everywhere(self):
        raw = "https://user%3Apw%40host/v1"
        self.assertEqual(endpoint.endpoint_credentials(raw), "userinfo")
        self.assertEqual(endpoint.redact_endpoint_url(raw), "https://host/v1")
        self.assertEqual(endpoint.split_endpoint_credentials(raw), ("https://host/v1", "pw"))
        self.assertEqual(endpoint.endpoint_base(raw), "https://host/v1")
        self.assertNotIn("pw", endpoint.endpoint_credentials(raw))
        with self.assertRaises(ValueError) as caught:
            llm_retry.RetryProxy(raw)
        self.assertNotIn("pw", str(caught.exception))
        self.assertEqual(llm_retry._overlay_base_url(raw), "https://host/v1")
        with self.assertRaises(model_runtime.ConfigError) as caught:
            model_runtime.resolve_agent_selection(harness="dsh", model=raw)
        self.assertNotIn("pw", str(caught.exception))
        # Scheme-relative and malformed forms also extract the decoded secret.
        self.assertEqual(
            endpoint.split_endpoint_credentials("//user%3Apw%40host/v1"),
            ("//host/v1", "pw"),
        )

    def test_bearer_scheme_after_assignment_is_still_redacted(self):
        cases = (
            ("token=abc?q=Bearer SECRET", "SECRET"),
            ("api_key=abc?q=Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
            ("https://host/v1?auth=Bearer%20SECRET", "SECRET"),
        )
        for text, secret in cases:
            with self.subTest(text=text):
                redacted = recovery.redact_text(text)
                self.assertNotIn(secret, redacted)
                self.assertIn("<redacted>", redacted)
                self.assertNotIn(secret, endpoint._redact_free_text_credentials(text))

    def test_mixed_text_with_url_keeps_encoded_assignments_redacted(self):
        self.assertEqual(
            recovery.redact_text("token%3DSECRET https://host/v1"),
            "token=<redacted> https://host/v1",
        )
        for text in (
            "api_key%3DSECRET https://host/v1",
            "https://host/v1 token%253DSECRET",
            "mailto:/x token%3DSECRET",
            "x token%3DSECRET https://host/v1",
        ):
            with self.subTest(text=text):
                self.assertNotIn("SECRET", recovery.redact_text(text))
                self.assertNotIn(
                    "SECRET", endpoint._redact_free_text_credentials(text)
                )
        self.assertEqual(
            model_runtime.redact_prep_object(
                {"msg": "token%3DSECRET https://host/v1"}
            ),
            {"msg": "token=<redacted> https://host/v1"},
        )

    def test_bearer_token_after_url_query_assignment_is_redacted(self):
        for text, secret in (
            ("https://host/v1?api_key=abc?q=Bearer SECRET", "SECRET"),
            (
                "https://host/v1?api_key=abc?q=Basic dXNlcjpwYXNz",
                "dXNlcjpwYXNz",
            ),
        ):
            with self.subTest(text=text):
                redacted = recovery.redact_text(text)
                self.assertNotIn(secret, redacted)
                self.assertIn("<redacted>", redacted)
                self.assertNotIn(secret, endpoint._redact_free_text_credentials(text))

    def test_scheme_less_userinfo_invalid_port_is_redacted(self):
        redacted = recovery.redact_text("user:pass@host:SECRET")
        self.assertEqual(redacted, "user:<redacted>@<redacted>")
        self.assertNotIn("SECRET", redacted)
        self.assertNotIn("pass", redacted)
        self.assertEqual(
            recovery.redact_text("user:pass@host:8080/v1"),
            "user:<redacted>@host:8080/v1",
        )

    def test_split_query_component_drops_encoded_or_colon_credential(self):
        for raw, expected_secret in (
            ("https://host/v1?api%5Fkey%3DSECRET", "SECRET"),
            ("https://host/v1?api_key:SECRET", "SECRET"),
            ("https://host/v1?token%3Dabc", "abc"),
        ):
            with self.subTest(raw=raw):
                safe, secret = endpoint.split_endpoint_credentials(raw)
                self.assertEqual(secret, expected_secret)
                self.assertNotIn("SECRET", safe)
                self.assertNotIn("api_key", safe)
                self.assertNotIn("token", safe)
                self.assertEqual(endpoint.endpoint_credentials(safe), "")

    def test_placeholder_redacted_authority_is_never_used_as_host(self):
        base = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for entry in base["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["base_url"] = "https://api_key=SECRET/v1"
        table = {
            "qwen38-27b": {
                "id": "qwen3.8-27b",
                "context_window": 1,
                "max_tokens": 1,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaises(model_runtime.ConfigError) as caught:
                catalog.overlay_catalog(table, path, missing_is_fatal=True)
            self.assertNotIn("SECRET", str(caught.exception))
            self.assertIn("credential placeholder", str(caught.exception))
        self.assertTrue(endpoint._stored_endpoint_problem("https://<redacted>/v1"))
        for raw in ("https://host:SECRET/v1", "https://api_key=SECRET/v1"):
            with mock.patch.dict(
                os.environ, {"PAPER_QWEN_BASE_URL": raw}, clear=True
            ):
                selection = model_runtime.resolve_agent_selection(
                    harness="dsh", model="qwen38-27b"
                )
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime._provider_family_settings(selection)
                self.assertNotIn("SECRET", str(caught.exception))
                self.assertFalse(
                    "https://<redacted>/v1" in model_runtime.selection_problem(selection)
                )
        base_document = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for entry in base_document["models"]:
            if entry["id"] == "qwen3.8-27b":
                entry["base_url"] = "https://api_key=SECRET/v1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(base_document), encoding="utf-8")
            output = io.StringIO()
            with mock.patch.object(
                check_model_catalog, "CANONICAL", path
            ), mock.patch.object(check_model_catalog, "COPIES", []):
                with contextlib.redirect_stdout(output):
                    code = check_model_catalog.main()
        self.assertEqual(code, 1)
        self.assertIn("base_url", output.getvalue())
        self.assertNotIn("SECRET", output.getvalue())

    def test_catalog_checker_does_not_echo_credential_shaped_invalid_port(self):
        base = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for raw in ("https://host:SECRET/v1", "https://auth:SECRET/v1"):
            with self.subTest(raw=raw):
                document = json.loads(json.dumps(base))
                for entry in document["models"]:
                    if entry["id"] == "qwen3.8-27b":
                        entry["base_url"] = raw
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "model_catalog.json"
                    path.write_text(json.dumps(document), encoding="utf-8")
                    output = io.StringIO()
                    errors = io.StringIO()
                    with mock.patch.object(
                        check_model_catalog, "CANONICAL", path
                    ), mock.patch.object(check_model_catalog, "COPIES", []):
                        with contextlib.redirect_stdout(
                            output
                        ), contextlib.redirect_stderr(errors):
                            code = check_model_catalog.main()
                self.assertEqual(code, 1)
                self.assertIn("base_url", output.getvalue())
                self.assertNotIn("SECRET", output.getvalue())
                self.assertNotIn("SECRET", errors.getvalue())

    def test_overlay_catalog_validates_unreferenced_entries(self):
        document = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        for entry in document["models"]:
            if entry["id"] == "gpt-6.1-sol":
                entry["context_window"] = "not-an-int"
        table = {
            "qwen38-27b": {
                "id": "qwen3.8-27b",
                "context_window": 1,
                "max_tokens": 1,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(model_runtime.ConfigError) as caught:
                catalog.overlay_catalog(table, path, missing_is_fatal=True)
            self.assertIn("context_window", str(caught.exception))
        self.assertEqual(table["qwen38-27b"]["context_window"], 1)

    def test_percent_encoded_mapping_keys_are_redacted(self):
        obj = {
            "api%5Fkey": "SECRET",
            "db%2Epassword": "SECRET",
            "api%255Fkey": "SECRET",
            "api%2Dkey": "SECRET",
        }
        redacted = recovery.redact_value(obj)
        self.assertEqual(
            redacted,
            {
                "api%5Fkey": "<redacted>",
                "db%2Epassword": "<redacted>",
                "api%255Fkey": "<redacted>",
                "api%2Dkey": "<redacted>",
            },
        )
        prep = model_runtime.redact_prep_object(obj)
        self.assertEqual(set(prep), set(obj))
        self.assertTrue(all(value == "[REDACTED]" for value in prep.values()))
        self.assertTrue(redaction.credential_key("api%5Fkey"))

    def test_credential_word_host_ports_in_free_text_are_preserved(self):
        for text in (
            "https://auth:8080/v1",
            "https://host/v1/auth:8080/x",
            "auth:8080/v1",
        ):
            with self.subTest(text=text):
                self.assertEqual(recovery.redact_text(text), text)
                self.assertEqual(
                    endpoint._redact_free_text_credentials(text), text
                )
        self.assertNotIn("SECRET", recovery.redact_text("https://auth:SECRET/v1"))

    def test_effective_agent_model_accepts_equals_spellings(self):
        record = model_runtime.effective_agent_model(
            [
                "paper_model_agent.py",
                "--harness=dsh",
                "--model=dots3-note-preview",
            ]
        )
        self.assertEqual(record["name"], "dots3-note-preview")
        self.assertEqual(record["id"], "dots3-note-prev")
        self.assertEqual(record["harness"], "dsh")
        record = model_runtime.effective_agent_model(
            [
                "paper_model_agent.py",
                "--endpoint=https://h/v1",
                "--model-name=m",
                "--harness=dsh",
                "--api-key=SECRET",
            ]
        )
        self.assertEqual(record["name"], "m")
        self.assertEqual(record["endpoint"], "https://h/v1")
        self.assertEqual(record["harness"], "dsh")
        self.assertTrue(record["api_key_set"])
        self.assertNotIn("SECRET", json.dumps(record))
        self.assertEqual(
            model_runtime.effective_agent_model(
                ["dsh", "--profile", "headless", "--model=--json"]
            )["name"],
            "--json",
        )
        self.assertEqual(
            model_runtime.effective_agent_model(
                ["dsh", "--profile", "headless", "--model", "--json"]
            )["source"],
            "dsh profile",
        )

    def test_deepseek_catalog_key_env_reaches_every_route(self):
        original = model_runtime._MODEL_CATALOG_PATH
        document = json.loads(Path(original).read_text(encoding="utf-8"))
        for entry in document["models"]:
            if entry["id"] == "deepseek-flash":
                entry["api_key_env"] = "CUSTOM_DS_KEY"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            model_runtime._MODEL_CATALOG_PATH = path
            try:
                model_runtime.reload_model_catalog()
                self.assertEqual(
                    model_runtime.model_fact("deepseek-flash", "api_key_env"),
                    "CUSTOM_DS_KEY",
                )
                selection = model_runtime.resolve_agent_selection(
                    harness="dsh", model="deepseek-flash"
                )
                self.assertEqual(
                    model_runtime._provider_family_settings(selection)["api_key_env"],
                    "CUSTOM_DS_KEY",
                )
                with mock.patch.dict(
                    os.environ, {"CUSTOM_DS_KEY": "live"}, clear=True
                ):
                    self.assertEqual(
                        model_runtime.selection_env(selection),
                        {"CUSTOM_DS_KEY": "live"},
                    )
                    self.assertEqual(model_runtime.selection_problem(selection), "")
                    codex = model_runtime.resolve_agent_selection(
                        harness="gpt-codex", model="deepseek-flash"
                    )
                    self.assertEqual(
                        model_runtime.selection_problem(codex), ""
                    )
                    self.assertIn(
                        'model_providers.deepseek.env_key="CUSTOM_DS_KEY"',
                        model_runtime.codex_provider_args(codex),
                    )
                    claude = model_runtime.resolve_agent_selection(
                        harness="claude-code", model="deepseek-flash"
                    )
                    self.assertEqual(
                        model_runtime.claude_environment(claude)[
                            "ANTHROPIC_API_KEY"
                        ],
                        "live",
                    )
                with mock.patch.dict(os.environ, {}, clear=True):
                    problem = model_runtime.selection_problem(
                        model_runtime.resolve_agent_selection(
                            harness="gpt-codex", model="deepseek-flash"
                        )
                    )
                    self.assertIn("CUSTOM_DS_KEY is not set", problem)
                with mock.patch.dict(
                    os.environ, {"PAPER_DEEPSEEK_API_KEY": "B"}, clear=True
                ):
                    self.assertEqual(
                        model_runtime.selection_env(selection),
                        {"CUSTOM_DS_KEY": "B"},
                    )
            finally:
                model_runtime._MODEL_CATALOG_PATH = original
                model_runtime.reload_model_catalog()

    def test_cross_repo_check_accepts_omitted_optional_base_url(self):
        catalogue = {
            model_id: dict(entry)
            for model_id, entry in check_cross_repo_consistency.CATALOGUE.items()
        }
        defaults = {
            "qwen3.8-27b": "http://127.0.0.1:8000/v1",
            "dots3-note-prev": "https://note3-prev-api.askdiandian.com/v1",
        }
        for model_id in defaults:
            catalogue[model_id].pop("base_url", None)
        observed = {}
        for model_id, entry in catalogue.items():
            observation = {
                field: entry.get(field)
                for field in check_cross_repo_consistency.expected_fields(
                    model_id, catalogue
                )
            }
            if model_id in defaults:
                observation["base_url"] = defaults[model_id]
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

    def test_proxy_oversized_close_delimited_response_is_a_502(self):
        class OversizedCloseDelimited(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                try:
                    self.wfile.write(b"x" * 500)
                    self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True

        class SmallCloseDelimited(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"hello")
                self.wfile.flush()
                self.close_connection = True

        for handler, expected_status in (
            (OversizedCloseDelimited, 502),
            (SmallCloseDelimited, 200),
        ):
            with self.subTest(handler=handler.__name__):
                upstream = _start_server(handler)
                try:
                    with mock.patch.object(
                        proxy, "MAX_RESPONSE_BODY_BYTES", 100
                    ):
                        base, error = model_runtime.start_prep_proxy(
                            "http://127.0.0.1:%d/v1"
                            % upstream.server_address[1],
                            {},
                        )
                        self.assertEqual(error, "")
                        try:
                            host, port = base.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)
                            connection = http.client.HTTPConnection(
                                host, int(port), timeout=5
                            )
                            connection.request("GET", "/v1/models")
                            response = connection.getresponse()
                            body = response.read()
                            self.assertEqual(response.status, expected_status)
                            if expected_status == 502:
                                self.assertIn(b"larger than 100 bytes", body)
                            else:
                                self.assertEqual(body, b"hello")
                                self.assertEqual(
                                    response.getheader("Content-Length"), "5"
                                )
                            connection.close()
                        finally:
                            model_runtime.stop_prep_proxy(base)
                finally:
                    _stop_server(upstream)

    def test_policy_retryable_error_codes_classify_retryable(self):
        policy = json.loads(
            (Path(__file__).resolve().parents[1] / "agent_common" / "llm_policy.json").read_text(
                encoding="utf-8"
            )
        )
        for code in policy["retry"]["retryable_error_codes"]:
            with self.subTest(code=code):
                failure = dsh_events.classify_turn_end(
                    {
                        "type": "turn_end",
                        "reason": {
                            "kind": "error",
                            "code": code,
                            "error": {"message": ""},
                        },
                    }
                )
                self.assertIsNotNone(failure)
                self.assertIn(failure.kind, dsh_events.RETRYABLE_FAILURES)
                self.assertTrue(failure.retryable)
        for code, kind in (
            ("AUTH", dsh_events.FAILURE_AUTH),
            ("CONTEXT_LENGTH", dsh_events.FAILURE_CONTEXT_WINDOW),
        ):
            failure = dsh_events.classify_turn_end(
                {
                    "type": "turn_end",
                    "reason": {
                        "kind": "error",
                        "code": code,
                        "error": {"message": ""},
                    },
                }
            )
            self.assertEqual(failure.kind, kind)
            self.assertFalse(failure.retryable)

    def test_models_probe_does_not_echo_control_character_key(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="http://127.0.0.1:1/v1"
        )
        for key in ("SECRETKEY\nX: y", "abc\nX: y"):
            with self.subTest(key=key):
                _name, _context, error = model_runtime.resolve_endpoint_model(
                    selection, api_key=key
                )
                self.assertIn("/models listing failed", error)
                self.assertNotIn("SECRETKEY", error)
                self.assertNotIn("abc", error)
                self.assertNotIn("\n", error)
        # A lower-level exception that echoes a header value is also sanitized.
        with mock.patch.object(
            model_runtime.urllib.request,
            "build_opener",
            side_effect=ValueError(
                "Invalid header value b'Bearer SECRETKEY\\nX: y'"
            ),
        ):
            with self.assertRaises(model_runtime._EndpointProbeError) as caught:
                model_runtime._endpoint_catalog(
                    "https://host/v1", "SECRET-KEY"
                )
        self.assertNotIn("SECRET", str(caught.exception))
        self.assertNotIn("\n", str(caught.exception))

    def test_markdown_report_fallback_title_is_not_copied_to_primary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fallback = root / "fallback" / "RECOVERY.md"
            fallback.parent.mkdir()
            fallback.write_text(
                "# Recovery report (fallback)\n\nold fallback section\n",
                encoding="utf-8",
            )
            primary = root / "RECOVERY.md"
            report = recovery.MarkdownReport(
                primary, fallback_path=fallback, title="Recovery report"
            )
            # read() preserves the fallback's own heading for a later fallback
            # write; the primary copy gets the primary title in _write().
            self.assertTrue(
                report.read().startswith("# Recovery report (fallback)\n")
            )
            report.upsert_section("r1", "body")
            text = primary.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# Recovery report\n"))
            self.assertNotIn("(fallback)", text.splitlines()[0])
            self.assertIn("old fallback section", text)

    def test_superseded_status_is_canonical(self):
        self.assertEqual(recovery.normalize_status("superseded"), ("superseded", ""))
        self.assertEqual(
            recovery.normalize_status("superseded (new start)"),
            ("superseded", "superseded (new start)"),
        )
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(directory, "r")
            journal.start()
            manifest = journal.finalize("superseded")
            self.assertEqual(manifest["status"], "superseded")
            saved = json.loads(
                (Path(directory) / "run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["status"], "superseded")
            self.assertEqual(saved["status_detail"], "")

    def test_route_base_tolerance_rejects_credential_authorities(self):
        for raw in (
            "https://user:pw@api_key=SECRET/v1",
            "https://api_key=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime._normalized_route_base_url(raw)
                self.assertNotIn("pw", str(caught.exception))
                self.assertNotIn("SECRET", str(caught.exception))
        self.assertEqual(
            model_runtime._normalized_route_base_url(
                "https://user:pw@host/v1"
            ),
            "https://host/v1",
        )

    def test_short_mixed_case_basic_and_bearer_tokens_are_redacted(self):
        for text, token in (
            ("Basic YTpi", "YTpi"),
            ("Basic YWJj", "YWJj"),
            ("Bearer YTpi", "YTpi"),
        ):
            with self.subTest(text=text):
                redacted = recovery.redact_text(text)
                self.assertNotIn(token, redacted)
                self.assertIn("<redacted>", redacted)
        for prose in (
            "basic validation passed",
            "Basic Authentication failed",
            "the bearer token expired",
            "Bearer word",
        ):
            with self.subTest(prose=prose):
                self.assertEqual(recovery.redact_text(prose), prose)

    def test_journal_append_advances_sequence_from_event_id_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = recovery.RecoveryJournal(directory, "r")
            journal.start()
            self.assertTrue(journal.append({"event_id": "r-0003"}))
            self.assertEqual(journal.next_event_id(), "r-0004")
            self.assertTrue(journal.append({"event_id": "r-0007"}))
            self.assertEqual(journal.next_event_id(), "r-0008")

    def test_endpoint_credentials_reports_invalid_port_credential(self):
        for raw in (
            "https://host:SECRET/v1",
            "https://auth:SECRET/v1",
            "https://host:api_key=SECRET/v1",
        ):
            with self.subTest(raw=raw):
                description = endpoint.endpoint_credentials(raw)
                self.assertIn("credential", description)
                self.assertNotIn("SECRET", description)
        self.assertEqual(
            endpoint.endpoint_credentials("https://host:bad/v1"), ""
        )

    def test_recovery_summary_doc_matches_sorted_output(self):
        def record(outcome):
            return recovery.RecoveryRecord(
                run_id="r",
                event_id=outcome,
                timestamp="t",
                sequence=1,
                code="X",
                tier=2,
                operation="o",
                failure="f",
                recovery_action="a",
                outcome=outcome,
            )

        expected = (
            "3 recovery event(s): 1 degraded, 1 exhausted, 1 recovered; "
            "2 event(s) require human review."
        )
        self.assertEqual(
            recovery.recovery_summary_line(
                [record("recovered"), record("degraded"), record("exhausted")]
            ),
            expected,
        )
        doc = recovery.recovery_summary_line.__doc__ or ""
        self.assertIn(
            "1 degraded, 1 exhausted, 1 recovered", doc
        )

    def test_public_property_docstrings_are_covered(self):
        import inspect
        import tests.test_public_api_docs as docs_test
        from agent_common import model_runtime as model_module
        from agent_common import recovery as recovery_module

        for cls, names in (
            (
                model_module.AgentSelection,
                ("is_endpoint", "is_default", "is_legacy", "label"),
            ),
            (
                recovery_module.ThresholdExceeded,
                ("code", "tier"),
            ),
        ):
            for name in names:
                with self.subTest(cls=cls.__name__, name=name):
                    prop = vars(cls)[name]
                    doc = inspect.getdoc(prop) or ""
                    self.assertIn("Example", doc)
                    self.assertIn("Counterexample", doc)
                    self.assertGreaterEqual(len(doc), 120)
        documented = {
            name
            for module in docs_test.MODULES
            for name, _function in docs_test.public_functions(module)
        }
        self.assertIn("AgentSelection.is_endpoint", documented)
        self.assertIn("ThresholdExceeded.code", documented)
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )
        api = (Path(__file__).resolve().parents[1] / "API.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("public properties", readme)
        self.assertIn("public properties", api)


if __name__ == "__main__":
    unittest.main()
