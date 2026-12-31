"""Tests for the shared model-runtime catalog policy."""

from __future__ import annotations

import gzip
import http.client
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from agent_common import llm_retry, model_runtime


class CatalogPolicyTests(unittest.TestCase):
    def setUp(self):
        self._path = model_runtime._MODEL_CATALOG_PATH
        self._fatal = model_runtime.MISSING_CATALOG_IS_FATAL

    def tearDown(self):
        model_runtime._MODEL_CATALOG_PATH = self._path
        model_runtime.MISSING_CATALOG_IS_FATAL = self._fatal

    def test_reload_raises_for_a_missing_catalog_when_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            model_runtime._MODEL_CATALOG_PATH = Path(directory) / "missing.json"
            model_runtime.MISSING_CATALOG_IS_FATAL = True
            with self.assertRaises(model_runtime.ConfigError):
                model_runtime.reload_model_catalog()

    def test_reload_tolerates_a_missing_catalog_when_not_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            model_runtime._MODEL_CATALOG_PATH = Path(directory) / "missing.json"
            model_runtime.MISSING_CATALOG_IS_FATAL = False
            model_runtime.reload_model_catalog()


@mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": ""})
class DefaultReasoningLevelTests(unittest.TestCase):
    """The catalog's defaults are the one policy every harness reads."""

    def selection(self, model, harness="dsh"):
        return model_runtime.resolve_agent_selection(harness=harness, model=model)

    def test_the_catalog_records_the_documented_defaults(self):
        self.assertEqual(model_runtime.DEEPSEEK_DEFAULT_EFFORT, "high")
        self.assertEqual(model_runtime.DOTS_DEFAULT_EFFORT, "high")
        # medium: on a long manuscript this endpoint starves the answer, so both
        # consumers retry once at none -- the default is what a normal call gets.
        self.assertEqual(model_runtime.QWEN_DEFAULT_EFFORT, "medium")
        self.assertEqual(
            model_runtime.default_reasoning_level("deepseek-flash"), "high"
        )
        self.assertEqual(
            model_runtime.default_reasoning_level("dots3-note-preview"), "high"
        )
        self.assertEqual(
            model_runtime.default_reasoning_level("qwen38-27b"), "medium"
        )

    def test_the_catalog_facts_are_read_through_one_helper(self):
        # Context length, harness cap, chat cap and reasoning level come from
        # the catalog, so a consumer never hard-codes one of them.
        self.assertEqual(
            model_runtime.model_fact("qwen38-27b", "context_window"), 150000
        )
        self.assertEqual(model_runtime.model_fact("qwen38-27b", "max_tokens"), 32768)
        self.assertEqual(
            model_runtime.model_fact("qwen38-27b", "chat_max_tokens"),
            model_runtime.QWEN_CHAT_MAX_TOKENS,
        )
        self.assertEqual(
            model_runtime.model_fact("dots3-note-preview", "context_window"),
            model_runtime.DOTS_CONTEXT_WINDOW,
        )
        self.assertEqual(
            model_runtime.model_fact("dots3-note-preview", "chat_max_tokens"),
            model_runtime.DOTS_CHAT_MAX_TOKENS,
        )
        self.assertEqual(
            model_runtime.model_fact("deepseek-flash", "default_reasoning_level"),
            "high",
        )
        self.assertEqual(
            model_runtime.model_fact("unknown-model", "context_window", 7), 7
        )

    def test_a_model_that_keeps_its_own_default_has_no_catalog_level(self):
        # GPT and Claude entries deliberately omit the field; the generated
        # configuration must not substitute a literal for them.
        for model in ("gpt-sol", "gpt-terra", "claude-opus", "claude-sonnet"):
            self.assertIsNone(model_runtime.default_reasoning_level(model))
        self.assertIsNone(model_runtime.default_reasoning_level("default"))
        self.assertIsNone(model_runtime.default_reasoning_level("https://host/v1"))

    def test_the_dsh_patch_writes_the_catalog_level(self):
        deepseek = model_runtime.dsh_patch_text(self.selection("deepseek-flash"))
        self.assertIn('reasoningEffort: "high"', deepseek)
        dots = model_runtime.dsh_patch_text(self.selection("dots3-note-preview"))
        self.assertIn("              high: max", dots)
        self.assertIn('    reasoningEffort: "high"', dots)
        qwen = model_runtime.dsh_patch_text(self.selection("qwen38-27b"))
        self.assertIn('    reasoningEffort: "medium"', qwen)
        # "off" is declared too, and normalises from a "none" override.
        self.assertIn('"off":', qwen)

    def test_the_gpt_and_claude_patches_leave_the_effort_unset(self):
        for model in ("gpt-sol", "claude-sonnet"):
            patch = model_runtime.dsh_patch_text(self.selection(model))
            self.assertNotIn("reasoningEffort", patch)

    def test_the_codex_route_passes_the_same_defaults(self):
        deepseek = model_runtime.codex_provider_args(self.selection("deepseek-flash"))
        self.assertIn('model_reasoning_effort="high"', deepseek)
        dots = model_runtime.codex_provider_args(
            self.selection("dots3-note-preview")
        )
        self.assertIn('model_reasoning_effort="high"', dots)
        qwen = model_runtime.codex_provider_args(self.selection("qwen38-27b"))
        self.assertIn('model_reasoning_effort="medium"', qwen)
        self.assertEqual(
            model_runtime.codex_provider_args(self.selection("gpt-sol")),
            [
                "-c",
                'model_provider="openai"',
                "-c",
                'model="gpt-6.1-sol"',
            ],
        )

    def test_the_operator_override_still_wins(self):
        patch = model_runtime.dsh_patch_text(
            self.selection("deepseek-flash"), effort_override="low"
        )
        self.assertIn('reasoningEffort: "low"', patch)

    def test_claude_code_gets_the_deepseek_default_only(self):
        env = model_runtime.claude_environment(self.selection("deepseek-flash"))
        self.assertEqual(env["CLAUDE_CODE_EFFORT_LEVEL"], "high")
        # GPT and Claude keep their own effort: no override is exported.
        self.assertEqual(
            model_runtime.claude_environment(self.selection("claude-opus")), {}
        )
        self.assertEqual(
            model_runtime.claude_environment(self.selection("gpt-sol")), {}
        )

    def test_an_unknown_dots_effort_falls_back_to_the_default_level(self):
        overlay = llm_retry.dots_dsh_overlay(
            model="dots3-note-prev",
            base_url="https://note3-prev-api.askdiandian.com/v1",
            context_window=393000,
            max_tokens=65536,
            reasoning_effort="turbo",
        )
        # The overlay must never declare a level DSH's schema rejects; the API
        # has one thinking level, so the unknown spelling is the default.
        self.assertIn('    reasoningEffort: "high"', overlay)
        self.assertNotIn("turbo", overlay)

    def test_thinking_off_disables_dots_effort_selection(self):
        overlay = llm_retry.dots_dsh_overlay(
            model="dots3-note-prev",
            base_url="https://note3-prev-api.askdiandian.com/v1",
            context_window=393000,
            max_tokens=65536,
            reasoning_effort="none",
        )
        self.assertIn("reasoningEfforts: false", overlay)
        self.assertNotIn("    reasoningEffort: ", overlay)


class ReasoningEffortOverrideTests(unittest.TestCase):
    """The shared --reasoning-effort override reaches every family."""

    def selection(self, model, harness="dsh"):
        return model_runtime.resolve_agent_selection(harness=harness, model=model)

    def with_override(self, level):
        return mock.patch.dict(
            os.environ, {"PAPER_AGENT_REASONING_EFFORT": level}
        )

    def test_the_override_wins_and_maps_to_each_family(self):
        with self.with_override("medium"):
            self.assertEqual(model_runtime.reasoning_effort_override(), "medium")
            deepseek = model_runtime.dsh_patch_text(
                self.selection("deepseek-flash")
            )
            self.assertIn('reasoningEffort: "high"', deepseek)
            qwen = model_runtime.dsh_patch_text(self.selection("qwen38-27b"))
            self.assertIn('reasoningEffort: "medium"', qwen)
            dots = model_runtime.dsh_patch_text(
                self.selection("dots3-note-preview")
            )
            self.assertIn('reasoningEffort: "medium"', dots)
        with self.with_override("max"):
            qwen = model_runtime.dsh_patch_text(self.selection("qwen38-27b"))
            self.assertIn('reasoningEffort: "xhigh"', qwen)

    def test_off_is_expressed_by_every_route(self):
        with self.with_override("off"):
            deepseek = model_runtime.dsh_patch_text(
                self.selection("deepseek-flash")
            )
            self.assertIn('reasoningEffort: "off"', deepseek)
            qwen = model_runtime.dsh_patch_text(self.selection("qwen38-27b"))
            self.assertIn('reasoningEffort: "off"', qwen)
            self.assertIn('              "off":', qwen)
            dots = model_runtime.dsh_patch_text(
                self.selection("dots3-note-preview")
            )
            self.assertIn("reasoningEfforts: false", dots)
            self.assertNotIn('    reasoningEffort: "', dots)

    def test_gpt_and_claude_receive_the_override_on_every_route(self):
        with self.with_override("high"):
            gpt = model_runtime.dsh_patch_text(self.selection("gpt-sol"))
            self.assertIn('reasoningEffort: "high"', gpt)
            claude = model_runtime.dsh_patch_text(
                self.selection("claude-opus")
            )
            self.assertIn('reasoningEffort: "high"', claude)
            codex = model_runtime.codex_provider_args(
                self.selection("gpt-sol", harness="gpt-codex")
            )
            self.assertIn('model_reasoning_effort="high"', codex)
            env = model_runtime.claude_environment(
                self.selection("claude-opus", harness="claude-code")
            )
            self.assertEqual(env["CLAUDE_CODE_EFFORT_LEVEL"], "high")
            # A config-owned model still receives the codex level.
            owned = model_runtime.codex_provider_args(
                self.selection("default", harness="gpt-codex")
            )
            self.assertIn('model_reasoning_effort="high"', owned)

    def test_the_override_is_carried_in_the_child_environment(self):
        with self.with_override("low"):
            env = model_runtime.selection_env(
                self.selection("deepseek-flash")
            )
        self.assertEqual(env["PAPER_AGENT_REASONING_EFFORT"], "low")

    def test_none_is_off_and_an_unknown_level_is_an_error(self):
        with self.with_override("none"):
            self.assertEqual(model_runtime.reasoning_effort_override(), "off")
        with self.with_override("turbo"):
            with self.assertRaises(model_runtime.ConfigError):
                model_runtime.reasoning_effort_override()
            with self.assertRaises(model_runtime.ConfigError):
                model_runtime.normalize_reasoning_effort("deepseek-flash", "turbo")

    def test_normalization_is_the_one_translation_table(self):
        self.assertEqual(
            model_runtime.normalize_reasoning_effort("deepseek-flash", "medium"),
            "high",
        )
        self.assertEqual(
            model_runtime.normalize_reasoning_effort("qwen38-27b", "max"), "xhigh"
        )
        self.assertEqual(
            model_runtime.normalize_reasoning_effort("dots3-note-preview", "medium"),
            "medium",
        )
        self.assertEqual(
            model_runtime.normalize_reasoning_effort("gpt-sol", "xhigh"), "xhigh"
        )


class _RecordingTarget(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.server.seen_auth = self.headers.get("Authorization")
        self.server.hits = getattr(self.server, "hits", 0) + 1
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _RedirectingTarget(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.server.hits = getattr(self.server, "hits", 0) + 1
        self.send_response(302)
        self.send_header(
            "Location", "http://127.0.0.1:%d/landed" % self.server.target_port
        )
        self.send_header("Content-Length", "0")
        self.end_headers()


class _ChunkRecorder(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.server.called = True
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


class _GzipTarget(BaseHTTPRequestHandler):
    payload = b'{"hello":"world"}'

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = gzip.compress(self.payload)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _stop_server(server):
    server.shutdown()
    server.server_close()


def _host_port(base):
    parsed = urllib.parse.urlsplit(base)
    return parsed.hostname, parsed.port


class PrepProxyTests(unittest.TestCase):
    def test_stopping_an_unknown_base_url_is_a_noop(self):
        base, error = model_runtime.start_prep_proxy(
            "https://upstream.example/v1", {"temperature": 0}
        )
        self.assertEqual(error, "")
        try:
            model_runtime.stop_prep_proxy("http://127.0.0.1:1/v1")
            self.assertIn(base, model_runtime._PROXY_BY_BASE)
        finally:
            model_runtime.stop_prep_proxy(base)

    def test_a_redirect_is_refused_instead_of_forwarding_the_authorization(self):
        target = _start_server(_RecordingTarget)
        redirector = _start_server(_RedirectingTarget)
        redirector.target_port = target.server_address[1]
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % redirector.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            request = urllib.request.Request(
                base + "/v1/chat/completions",
                data=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer SECRET",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 502)
            self.assertIsNone(getattr(target, "seen_auth", None))
            self.assertEqual(getattr(target, "hits", 0), 0)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(target)
            _stop_server(redirector)

    def test_a_v1_path_with_a_query_is_not_prefixed_twice(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.server.path = self.path
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Recorder)
        upstream.path = None
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.request("GET", "/v1?x=1")
            response = connection.getresponse()
            response.read()
            connection.close()
            self.assertEqual(upstream.path, "/v1?x=1")
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_a_credential_query_in_the_client_request_is_refused(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.server.path = self.path
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Recorder)
        upstream.path = None
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.request("GET", "/v1/chat?api_key=SECRET")
            response = connection.getresponse()
            response.read()
            connection.close()
            self.assertEqual(response.status, 400)
            self.assertIsNone(upstream.path)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_an_embedded_credential_query_in_the_client_request_is_refused(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.server.path = self.path
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Recorder)
        upstream.path = None
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.request("GET", "/v1/chat?x=api_key%3DSECRET")
            response = connection.getresponse()
            response.read()
            connection.close()
            self.assertEqual(response.status, 400)
            self.assertIsNone(upstream.path)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_upstream_error_headers_are_forwarded(self):
        class RateLimited(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = b"{}"
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "7")
                self.send_header("X-RateLimit-Remaining", "0")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(RateLimited)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            request = urllib.request.Request(
                base + "/v1/chat/completions", data=b"{}", method="POST"
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 429)
            self.assertEqual(caught.exception.headers.get("Retry-After"), "7")
            self.assertEqual(
                caught.exception.headers.get("X-RateLimit-Remaining"), "0"
            )
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_a_truncated_upstream_error_body_becomes_a_structured_502(self):
        class TruncatedError(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(500)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"x")
                self.wfile.flush()
                self.close_connection = True

        upstream = _start_server(TruncatedError)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            request = urllib.request.Request(
                base + "/v1/chat/completions", data=b"{}", method="POST"
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 502)
            self.assertIn(b"could not read", caught.exception.read())
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_a_chunked_post_is_rejected_instead_of_forwarded_without_its_body(self):
        upstream = _start_server(_ChunkRecorder)
        upstream.called = False
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.putrequest("POST", "/v1/chat/completions")
            connection.putheader("Transfer-Encoding", "chunked")
            connection.endheaders()
            connection.send(b"5\r\nhello\r\n0\r\n\r\n")
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            response.read()
            connection.close()
            self.assertFalse(upstream.called)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_content_encoding_is_forwarded_with_the_encoded_body(self):
        upstream = _start_server(_GzipTarget)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read()
            self.assertEqual(response.getheader("Content-Encoding"), "gzip")
            self.assertEqual(gzip.decompress(body), _GzipTarget.payload)
            connection.close()
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)


class RedactionTests(unittest.TestCase):
    def test_an_endpoint_record_is_redacted_and_reports_api_key_set(self):
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_MODEL_API_KEY": "sk-live"}, clear=True
        ):
            record = model_runtime.effective_agent_model(
                [
                    "--endpoint",
                    "https://user:pw@host/v1?api_key=SECRET",
                    "--model-name",
                    "m",
                ]
            )
        self.assertEqual(record["endpoint"], "https://host/v1")
        self.assertTrue(record["api_key_set"])
        text = json.dumps(record)
        self.assertNotIn("pw", text)
        self.assertNotIn("SECRET", text)

    def test_an_endpoint_record_redacts_model_name_and_url_path_credentials(self):
        model_name = model_runtime.effective_agent_model(
            ["--endpoint", "https://host/v1", "--model-name", "api_key=SECRET"]
        )
        self.assertNotIn("SECRET", json.dumps(model_name))
        path_credential = model_runtime.effective_agent_model(
            [
                "--endpoint",
                "https://host/v1/api_key=SECRET",
                "--model-name",
                "m",
            ]
        )
        self.assertNotIn("SECRET", json.dumps(path_credential))

    def test_a_raw_endpoint_model_is_redacted_in_the_harness_record(self):
        record = model_runtime.effective_agent_model(
            [
                "dsh",
                "--harness",
                "dsh",
                "--model",
                "https://user:pw@host/v1?api_key=SECRET",
            ]
        )
        self.assertNotIn("pw", json.dumps(record))
        self.assertNotIn("SECRET", json.dumps(record))

    def test_the_query_splitter_and_validator_share_one_credential_table(self):
        for key in (
            "apikey",
            "api-key",
            "api_key",
            "x-api-key",
            "accessKeyId",
            "auth",
            "authorization",
            "passwd",
            "client_secret",
        ):
            url = "https://host/v1?%s=SECRET" % key
            with self.subTest(key=key):
                safe, secret = model_runtime.split_endpoint_credentials(url)
                self.assertEqual(secret, "SECRET")
                self.assertNotIn("SECRET", safe)
                self.assertTrue(model_runtime.endpoint_credentials(url))
        safe, secret = model_runtime.split_endpoint_credentials(
            "https://host/v1?model=qwen"
        )
        self.assertEqual(safe, "https://host/v1?model=qwen")
        self.assertEqual(secret, "")
        self.assertEqual(model_runtime.endpoint_credentials(safe), "")

    def test_qwen_and_dots_base_url_credentials_do_not_reach_artifacts(self):
        with mock.patch.dict(
            os.environ,
            {"PAPER_QWEN_BASE_URL": "https://user:secret@qwen.example/v1"},
            clear=True,
        ):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="qwen38-27b"
            )
            patch = model_runtime.dsh_patch_text(selection)
            argv = " ".join(model_runtime.codex_provider_args(selection))
            claude = model_runtime.claude_environment(selection)
            env = model_runtime.selection_env(selection)
        self.assertNotIn("secret", patch)
        self.assertNotIn("secret", argv)
        self.assertNotIn("secret", claude["ANTHROPIC_BASE_URL"])
        # The secret is moved to the key channel rather than dropped.
        self.assertEqual(env["PAPER_QWEN_API_KEY"], "secret")

        with mock.patch.dict(
            os.environ,
            {"PAPER_DOTS_BASE_URL": "https://user:secret@dots.example/v1"},
            clear=True,
        ):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="dots3-note-preview"
            )
            patch = model_runtime.dsh_patch_text(selection)
            claude = model_runtime.claude_environment(selection)
            env = model_runtime.selection_env(selection)
        self.assertNotIn("secret", patch)
        self.assertNotIn("secret", claude["ANTHROPIC_BASE_URL"])
        self.assertEqual(env["DOTS_API_KEY"], "secret")

    def test_endpoint_errors_do_not_echo_the_credential(self):
        for url in (
            "https://user:pw@host:bad/v1",
            "https://user:pw@/v1",
            "https://user:pw@host:99999/v1",
            "http://[::1",
            "https://user:pw@[bad/v1?api_key=SECRET",
        ):
            with self.subTest(url=url):
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.endpoint_base(url)
                self.assertNotIn("pw", str(caught.exception))
                self.assertNotIn("SECRET", str(caught.exception))

    def test_a_scheme_relative_malformed_base_url_does_not_reach_artifacts(self):
        with mock.patch.dict(
            os.environ,
            {"PAPER_QWEN_BASE_URL": "//user:pw@[bad/v1?api_key=SECRET"},
            clear=True,
        ):
            # F06: every route rejects the malformed base URL up front; the
            # old tolerance branch exported it to the Codex/Claude child even
            # though the DSH route already reported it as invalid.
            selections = {
                "claude-code": model_runtime.resolve_agent_selection(
                    harness="claude-code", model="qwen38-27b"
                ),
                "gpt-codex": model_runtime.resolve_agent_selection(
                    harness="gpt-codex", model="qwen38-27b"
                ),
                "dsh": model_runtime.resolve_agent_selection(
                    harness="dsh", model="qwen38-27b"
                ),
            }
            errors = []
            for harness, selection in selections.items():
                with self.assertRaises(
                    model_runtime.ConfigError
                ) as caught:
                    if harness == "claude-code":
                        model_runtime.claude_environment(selection)
                    elif harness == "gpt-codex":
                        model_runtime.codex_provider_args(selection)
                    else:
                        model_runtime.dsh_patch_text(selection)
                errors.append(str(caught.exception))
        for text in errors:
            self.assertNotIn("pw", text)
            self.assertNotIn("SECRET", text)

    def test_prep_redaction_covers_common_credential_names(self):
        redacted = model_runtime.redact_prep_object(
            {
                "auth": "A",
                "bearer": "B",
                "accessKeyId": "C",
                "access_key_id": "D",
                "api_key": {"value": "E"},
                "max_tokens": 5,
                "temperature": 0,
            }
        )
        for key in ("auth", "bearer", "accessKeyId", "access_key_id", "api_key"):
            self.assertEqual(redacted[key], "[REDACTED]")
        self.assertEqual(redacted["max_tokens"], 5)
        self.assertEqual(redacted["temperature"], 0)

    def test_the_selection_repr_never_prints_the_live_api_key(self):
        selection = model_runtime.AgentSelection(
            harness="dsh", model="qwen38-27b", api_key="sk-live"
        )
        self.assertNotIn("sk-live", repr(selection))
        self.assertTrue(selection.to_record()["api_key_set"])


class AliasHelperTests(unittest.TestCase):
    def test_helpers_resolve_aliases_before_looking_up_the_pair(self):
        self.assertTrue(
            model_runtime.agent_pair_supported("codex", "gpt-6.1-sol")
        )
        self.assertEqual(
            model_runtime.agent_harness_for_model("gpt-6.1-sol"), "gpt-codex"
        )
        self.assertEqual(model_runtime.agent_model_for_harness("codex"), "gpt-sol")
        self.assertEqual(
            model_runtime.pair_from_options(None, "gpt-6.1-sol"),
            ("gpt-codex", "gpt-sol"),
        )
        self.assertEqual(
            model_runtime.pair_from_options("codex", None),
            ("gpt-codex", "gpt-sol"),
        )
        self.assertEqual(
            model_runtime.pair_from_options(None, "opus"),
            ("claude-code", "claude-opus"),
        )


class SelectionProblemDryRunTests(unittest.TestCase):
    def test_dry_run_does_not_evaluate_an_invalid_operator_override(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_REASONING_EFFORT": "turbo"}, clear=True
        ):
            self.assertEqual(
                model_runtime.selection_problem(selection, dry_run=True), ""
            )
            # The documented contract is a diagnostic string: an invalid
            # override must not escape as an exception.
            problem = model_runtime.selection_problem(selection)
            self.assertIn("unknown reasoning effort", problem)


class CatalogReloadTests(unittest.TestCase):
    def setUp(self):
        self._path = model_runtime._MODEL_CATALOG_PATH

    def tearDown(self):
        model_runtime._MODEL_CATALOG_PATH = self._path
        model_runtime.reload_model_catalog()

    @staticmethod
    def _entry(catalog, model_id):
        return next(entry for entry in catalog["models"] if entry["id"] == model_id)

    def _write_catalog(self, mutate, reload=True):
        catalog = json.loads(self._path.read_text(encoding="utf-8"))
        mutate(catalog)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model_catalog.json"
        path.write_text(json.dumps(catalog), encoding="utf-8")
        model_runtime._MODEL_CATALOG_PATH = path
        if reload:
            model_runtime.reload_model_catalog()

    @mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": ""})
    def test_reload_refreshes_the_exported_constants_and_request_routes(self):
        def mutate(catalog):
            qwen = self._entry(catalog, "qwen3.8-27b")
            qwen["context_window"] = 123456
            qwen["max_tokens"] = 11111
            qwen["default_reasoning_level"] = "low"
            qwen["base_url"] = "https://user:pw@qwen.example/v1"

        self._write_catalog(mutate)
        self.assertEqual(model_runtime.QWEN_CONTEXT_WINDOW, 123456)
        self.assertEqual(model_runtime.QWEN_MAX_TOKENS, 11111)
        self.assertEqual(model_runtime.QWEN_DEFAULT_EFFORT, "low")
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        patch = model_runtime.dsh_patch_text(selection)
        self.assertIn("123456", patch)
        self.assertIn("11111", patch)
        self.assertIn('reasoningEffort: "low"', patch)
        self.assertNotIn("pw", patch)

    def test_a_failed_reload_leaves_the_previous_values_in_place(self):
        def mutate(catalog):
            # The invalid entry must be iterated *after* the changed one, or the
            # old per-model write loop would raise before writing anything and
            # this test could pass without the atomic update.
            self._entry(catalog, "deepseek-flash")["context_window"] = 777777
            self._entry(catalog, "dots3-note-prev")["max_tokens"] = 999999999

        self._write_catalog(mutate, reload=False)
        before = (
            model_runtime.AGENT_MODELS["deepseek-flash"]["context_window"],
            model_runtime.DEEPSEEK_CONTEXT_WINDOW,
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.reload_model_catalog()
        self.assertEqual(
            before,
            (
                model_runtime.AGENT_MODELS["deepseek-flash"]["context_window"],
                model_runtime.DEEPSEEK_CONTEXT_WINDOW,
            ),
        )

    def test_the_catalog_owns_base_url_provider_and_key_env(self):
        self.assertEqual(
            model_runtime.AGENT_MODELS["qwen38-27b"]["dsh_provider"], "qwen"
        )
        self.assertEqual(
            model_runtime.AGENT_MODELS["qwen38-27b"]["base_url"],
            model_runtime.QWEN_DEFAULT_BASE_URL,
        )
        self.assertEqual(
            model_runtime.AGENT_MODELS["dots3-note-preview"]["api_key_env"],
            "DOTS_API_KEY",
        )
        self.assertNotIn("base_url", llm_retry.DEFAULT_POLICY["dots"])
        self.assertNotIn("model", llm_retry.DEFAULT_POLICY["dots"])

    def test_a_catalog_key_env_reaches_patch_argv_and_environment(self):
        def mutate(catalog):
            qwen = self._entry(catalog, "qwen3.8-27b")
            qwen["base_url"] = "https://qwen.example/v1"
            qwen["api_key_env"] = "CUSTOM_QWEN_KEY"

        self._write_catalog(mutate)
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        patch = model_runtime.dsh_patch_text(selection)
        self.assertIn('baseURL: "https://qwen.example/v1"', patch)
        self.assertIn("apiKeyEnv: CUSTOM_QWEN_KEY", patch)
        argv = model_runtime.codex_provider_args(selection)
        self.assertIn('model_providers.qwen.env_key="CUSTOM_QWEN_KEY"', argv)
        self.assertIn(
            "CUSTOM_QWEN_KEY", model_runtime.selection_env(selection)
        )

    def test_a_catalog_dots_key_env_reaches_the_overlay_and_environment(self):
        def mutate(catalog):
            dots = self._entry(catalog, "dots3-note-prev")
            dots["api_key_env"] = "CUSTOM_DOTS_KEY"

        self._write_catalog(mutate)
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="dots3-note-preview"
        )
        with mock.patch.dict(
            os.environ, {"CUSTOM_DOTS_KEY": "dots-secret"}, clear=True
        ):
            patch = model_runtime.dsh_patch_text(selection)
            env = model_runtime.selection_env(selection)
        self.assertIn("apiKeyEnv: CUSTOM_DOTS_KEY", patch)
        self.assertEqual(env["CUSTOM_DOTS_KEY"], "dots-secret")

    def test_a_field_removed_from_the_catalog_does_not_survive_a_reload(self):
        def mutate(catalog):
            qwen = self._entry(catalog, "qwen3.8-27b")
            for key in ("base_url", "default_reasoning_level", "chat_max_tokens"):
                qwen.pop(key, None)

        self._write_catalog(mutate)
        qwen = model_runtime.AGENT_MODELS["qwen38-27b"]
        self.assertIsNone(qwen.get("base_url"))
        self.assertIsNone(qwen.get("default_reasoning_level"))
        self.assertIsNone(qwen.get("chat_max_tokens"))
        # The exported constant falls back to the harness cap instead of
        # raising KeyError for the removed optional field.
        self.assertEqual(
            model_runtime.QWEN_CHAT_MAX_TOKENS, model_runtime.QWEN_MAX_TOKENS
        )

    def test_a_duplicate_catalog_id_is_rejected(self):
        def mutate(catalog):
            duplicate = dict(self._entry(catalog, "deepseek-flash"))
            duplicate["context_window"] = 1000
            duplicate["max_tokens"] = 100
            duplicate["chat_max_tokens"] = 200
            catalog["models"].append(duplicate)

        self._write_catalog(mutate, reload=False)
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.reload_model_catalog()

    def test_a_catalog_provider_reaches_each_route_builder(self):
        def mutate(catalog):
            self._entry(catalog, "qwen3.8-27b")["provider"] = "qwen-renamed"
            self._entry(catalog, "dots3-note-prev")["provider"] = "dots-renamed"
            self._entry(catalog, "deepseek-flash")["provider"] = "deepseek-renamed"

        self._write_catalog(mutate)
        qwen = model_runtime.dsh_patch_text(
            model_runtime.resolve_agent_selection(harness="dsh", model="qwen38-27b")
        )
        self.assertIn("      qwen-renamed:", qwen)
        self.assertIn("    provider: qwen-renamed", qwen)
        dots = model_runtime.dsh_patch_text(
            model_runtime.resolve_agent_selection(
                harness="dsh", model="dots3-note-preview"
            )
        )
        self.assertIn("      dots-renamed:", dots)
        self.assertIn("    provider: dots-renamed", dots)
        deepseek = model_runtime.dsh_patch_text(
            model_runtime.resolve_agent_selection(
                harness="dsh", model="deepseek-flash"
            )
        )
        self.assertIn('    provider: "deepseek-renamed"', deepseek)


class EndpointCredentialDocTests(unittest.TestCase):
    def test_the_docstring_describes_redacted_records_not_a_leak(self):
        doc = model_runtime.endpoint_credentials.__doc__ or ""
        self.assertIn("redacted", doc)
        self.assertNotIn("would be written to the run", doc)


class SelectionReprRedactionTests(unittest.TestCase):
    def test_an_endpoint_repr_redacts_userinfo_and_query_credentials(self):
        previous = model_runtime.REJECT_ENDPOINT_CREDENTIALS
        model_runtime.REJECT_ENDPOINT_CREDENTIALS = False
        try:
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model="https://user:pw@host/v1?api_key=SECRET"
            )
        finally:
            model_runtime.REJECT_ENDPOINT_CREDENTIALS = previous
        text = repr(selection)
        self.assertNotIn("pw", text)
        self.assertNotIn("SECRET", text)
        self.assertIn("https://host/v1", text)

    def test_a_prep_credential_is_redacted_in_the_repr(self):
        selection = model_runtime.AgentSelection(
            harness="dsh",
            model="qwen38-27b",
            prep_json={"api_key": "sk-live", "max_tokens": 5},
        )
        text = repr(selection)
        self.assertNotIn("sk-live", text)
        self.assertIn("[REDACTED]", text)
        self.assertIn("max_tokens", text)

    def test_endpoint_base_strips_the_separator_slash(self):
        self.assertEqual(
            model_runtime.endpoint_base("https://host/v1//chat/completions"),
            "https://host/v1",
        )


class EndpointResolutionTests(unittest.TestCase):
    def test_a_named_model_returns_the_documented_empty_resolution(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        self.assertEqual(
            model_runtime.resolve_endpoint_model(selection), ("", None, "")
        )

    def test_an_infinite_context_length_is_ignored(self):
        self.assertIsNone(
            model_runtime._endpoint_context(
                [{"id": "m", "context_length": 1e400}], "m"
            )
        )

    def test_a_malformed_url_never_returns_its_credential(self):
        safe, secret = model_runtime.split_endpoint_credentials(
            "https://user:pw@[bad/v1?api_key=S"
        )
        self.assertNotIn("pw", safe)
        self.assertNotIn("api_key", safe)
        self.assertNotIn("S", safe)
        self.assertEqual(secret, "")

    def test_a_scheme_relative_or_scheme_less_url_never_returns_its_credential(self):
        for url in (
            "//user:pw@[bad/v1?api_key=SECRET",
            "user:pw@[bad/v1?api_key=SECRET",
        ):
            with self.subTest(url=url):
                safe, secret = model_runtime.split_endpoint_credentials(url)
                self.assertNotIn("pw", safe)
                self.assertNotIn("SECRET", safe)
                self.assertNotIn("api_key", safe)
                self.assertEqual(secret, "")

    def test_a_non_http_url_never_returns_its_credential(self):
        for url in (
            "ftp://user:pw@host/v1?api_key=SECRET",
            "//user:pw@host/v1?api_key=SECRET",
        ):
            with self.subTest(url=url):
                safe, _secret = model_runtime.split_endpoint_credentials(url)
                self.assertNotIn("pw", safe)
                self.assertNotIn("SECRET", safe)

    def test_a_failed_models_probe_is_an_error_not_a_default_model(self):
        class Unauthorized(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = _start_server(Unauthorized)
        try:
            base = "http://127.0.0.1:%d/v1" % server.server_address[1]
            selection = model_runtime.resolve_agent_selection(
                harness="dsh", model=base
            )
            model, context, error = model_runtime.resolve_endpoint_model(selection)
            self.assertEqual(model, "")
            self.assertIsNone(context)
            self.assertIn("401", error)
            self.assertNotEqual(model_runtime.selection_problem(selection), "")
        finally:
            _stop_server(server)

    def test_a_missing_models_route_is_not_a_probe_failure(self):
        for status in (404, 405):
            with self.subTest(status=status):

                class NoModelsRoute(BaseHTTPRequestHandler):
                    def log_message(self, *args):  # noqa: A003 - stdlib name
                        return

                    def do_GET(self):  # noqa: N802 - stdlib name
                        body = b'{"error":"no models route"}'
                        self.send_response(status)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def do_POST(self):  # noqa: N802 - stdlib name
                        self.rfile.read(
                            int(self.headers.get("Content-Length") or 0)
                        )
                        body = b'{"choices":[{"message":{"content":"ok"}}]}'
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                server = _start_server(NoModelsRoute)
                try:
                    base = "http://127.0.0.1:%d/v1" % server.server_address[1]
                    selection = model_runtime.resolve_agent_selection(
                        harness="dsh", model=base
                    )
                    self.assertEqual(
                        model_runtime.resolve_endpoint_model(selection),
                        ("default", None, ""),
                    )
                    self.assertEqual(
                        model_runtime.selection_problem(selection), ""
                    )
                    # The endpoint itself works; only the optional listing route
                    # is missing.
                    request = urllib.request.Request(
                        base + "/chat/completions",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        self.assertEqual(response.status, 200)
                finally:
                    _stop_server(server)

    def test_selection_problem_reports_an_ambiguous_endpoint_listing(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="https://h/v1"
        )
        with mock.patch.object(
            model_runtime, "_endpoint_catalog", return_value=[{"id": "a"}, {"id": "b"}]
        ):
            self.assertIn(
                "pass --agent-model-name",
                model_runtime.selection_problem(selection),
            )


class PatchTextOverrideTests(unittest.TestCase):
    def selection(self, model="qwen38-27b", harness="dsh"):
        return model_runtime.resolve_agent_selection(harness=harness, model=model)

    def test_a_credential_bearing_base_override_is_not_written(self):
        patch = model_runtime.dsh_patch_text(
            self.selection(),
            base_url_override="https://user:secret@qwen.example/v1",
        )
        self.assertNotIn("secret", patch)
        self.assertIn('baseURL: "https://qwen.example/v1"', patch)

    def test_a_chat_completions_override_is_normalized(self):
        for model in ("qwen38-27b", "dots3-note-preview"):
            with self.subTest(model=model):
                patch = model_runtime.dsh_patch_text(
                    self.selection(model),
                    base_url_override="https://qwen.example/v1/chat/completions",
                )
                self.assertIn('baseURL: "https://qwen.example/v1"', patch)
                self.assertNotIn("/chat/completions", patch)

    def test_provider_override_reaches_every_family(self):
        cases = {
            "qwen38-27b": "      gateway:\n",
            "dots3-note-preview": "      gateway:\n",
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                patch = model_runtime.dsh_patch_text(
                    self.selection(model), provider_override="gateway"
                )
                self.assertIn(expected, patch)
                self.assertIn("provider: gateway", patch)
        endpoint = model_runtime.dsh_patch_text(
            self.selection("https://h/v1"), provider_override="gateway"
        )
        self.assertIn("      gateway:\n", endpoint)
        self.assertIn("provider: gateway", endpoint)

    def test_the_default_sentinel_plus_a_raw_model_infers_the_provider(self):
        patch = model_runtime.dsh_patch_text(
            self.selection("default", "gpt-codex"), raw_model="gpt-6.1-sol"
        )
        self.assertIn('provider: "openai"', patch)
        self.assertIn('model: "gpt-6.1-sol"', patch)
        claude = model_runtime.dsh_patch_text(
            self.selection("default", "claude-code"), raw_model="claude-opus-5-5"
        )
        self.assertIn('provider: "anthropic"', claude)

    def test_invalid_capacity_overrides_are_rejected(self):
        for kwargs in (
            {"context_window_override": -5},
            {"context_window_override": 0},
            {"max_tokens_override": 0},
            {"context_window_override": 100, "max_tokens_override": 100},
            {"context_window_override": float("inf")},
            {"context_window_override": float("nan")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(model_runtime.ConfigError):
                    model_runtime.dsh_patch_text(self.selection(), **kwargs)


class ClaudeEffortTests(unittest.TestCase):
    def selection(self, model):
        return model_runtime.resolve_agent_selection(
            harness="claude-code", model=model
        )

    def test_an_explicit_qwen_or_dots_override_uses_claudes_vocabulary(self):
        for model in ("qwen38-27b", "dots3-note-preview"):
            for requested, expected in (
                ("max", "max"),
                ("high", "high"),
                ("xhigh", "max"),
                ("minimal", "low"),
            ):
                with self.subTest(model=model, requested=requested):
                    with mock.patch.dict(
                        os.environ,
                        {"PAPER_AGENT_REASONING_EFFORT": requested},
                        clear=True,
                    ):
                        env = model_runtime.claude_environment(self.selection(model))
                    self.assertEqual(env["CLAUDE_CODE_EFFORT_LEVEL"], expected)

    def test_an_off_override_does_not_emit_an_ignored_level(self):
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_REASONING_EFFORT": "off"}, clear=True
        ):
            env = model_runtime.claude_environment(self.selection("qwen38-27b"))
        self.assertNotIn("CLAUDE_CODE_EFFORT_LEVEL", env)

    def test_native_gpt_claude_and_default_use_claudes_vocabulary(self):
        cases = (
            ("default", "dsh"),
            ("claude-opus", "claude-code"),
            ("gpt-sol", "dsh"),
        )
        for model, harness in cases:
            for requested, expected in (
                ("minimal", "low"),
                ("xhigh", "max"),
                ("high", "high"),
            ):
                with self.subTest(model=model, requested=requested):
                    with mock.patch.dict(
                        os.environ,
                        {"PAPER_AGENT_REASONING_EFFORT": requested},
                        clear=True,
                    ):
                        selection = model_runtime.resolve_agent_selection(
                            harness=harness, model=model
                        )
                        env = model_runtime.claude_environment(selection)
                    self.assertEqual(env["CLAUDE_CODE_EFFORT_LEVEL"], expected)

    def test_off_omits_the_level_on_every_claude_code_route(self):
        for model, harness in (
            ("default", "dsh"),
            ("claude-opus", "claude-code"),
            ("gpt-sol", "dsh"),
            ("deepseek-flash", "claude-code"),
        ):
            with self.subTest(model=model):
                with mock.patch.dict(
                    os.environ,
                    {"PAPER_AGENT_REASONING_EFFORT": "off"},
                    clear=True,
                ):
                    selection = model_runtime.resolve_agent_selection(
                        harness=harness, model=model
                    )
                    env = model_runtime.claude_environment(selection)
                self.assertNotIn("CLAUDE_CODE_EFFORT_LEVEL", env)


class PrepProxyHeaderTests(unittest.TestCase):
    def test_an_invalid_target_is_rejected_before_binding(self):
        for target in ("", "not-a-url", "ftp://host/v1"):
            with self.subTest(target=target):
                base, error = model_runtime.start_prep_proxy(target, {})
                self.assertEqual(base, "")
                self.assertTrue(error)

    def test_hop_by_hop_and_proxy_headers_are_not_forwarded(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.server.headers = dict(self.headers)
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Recorder)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.putrequest("POST", "/v1/chat/completions")
            connection.putheader("Content-Length", "2")
            connection.putheader("Connection", "keep-alive")
            connection.putheader("Proxy-Connection", "keep-alive")
            connection.putheader("Keep-Alive", "timeout=5")
            connection.putheader("TE", "trailers")
            connection.putheader("Proxy-Authorization", "Basic SECRET")
            connection.endheaders()
            connection.send(b"{}")
            connection.getresponse().read()
            connection.close()
            forwarded = {key.lower() for key in upstream.headers}
            for name in (
                "proxy-connection",
                "keep-alive",
                "te",
                "proxy-authorization",
            ):
                self.assertNotIn(name, forwarded)
            # urllib adds its own Connection: close; the client's keep-alive
            # value must not survive.
            self.assertNotEqual(
                upstream.headers.get("Connection", "").lower(), "keep-alive"
            )
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_the_prep_proxy_emits_one_server_and_date_pair(self):
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Server", "upstream-server")
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Upstream)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.request("POST", "/v1/chat/completions", body=b"{}")
            response = connection.getresponse()
            response.read()
            names = [name.lower() for name, _ in response.getheaders()]
            self.assertEqual(names.count("server"), 1)
            self.assertEqual(names.count("date"), 1)
            connection.close()
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)

    def test_an_invalid_content_length_is_rejected(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.server.called = True
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = _start_server(Recorder)
        upstream.called = False
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            connection.putrequest("POST", "/v1/chat/completions")
            connection.putheader("Content-Length", "abc")
            connection.endheaders()
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            response.read()
            connection.close()
            self.assertFalse(upstream.called)
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)


class ProxyOwnershipTests(unittest.TestCase):
    def test_stop_compaction_proxy_only_stops_compaction_proxies(self):
        compaction, _ = model_runtime.start_compaction_proxy(
            "http://127.0.0.1:1/v1"
        )
        unrelated, _ = llm_retry.start_retry_proxy(
            "http://127.0.0.1:1/v2", name="unrelated"
        )
        self.assertIsNotNone(compaction)
        self.assertIsNotNone(unrelated)
        try:
            model_runtime.stop_compaction_proxy()
            self.assertNotIn(compaction, llm_retry._PROXY_REGISTRY)
            self.assertIn(unrelated, llm_retry._PROXY_REGISTRY)
        finally:
            llm_retry.stop_retry_proxy()

    def test_a_global_retry_stop_leaves_prep_proxies_running(self):
        base, error = model_runtime.start_prep_proxy(
            "https://upstream.example/v1", {"temperature": 0}
        )
        self.assertEqual(error, "")
        retry, _ = llm_retry.start_retry_proxy("http://127.0.0.1:1/v1")
        self.assertIsNotNone(retry)
        try:
            llm_retry.stop_retry_proxy()
            self.assertNotIn(retry, llm_retry._PROXY_REGISTRY)
            self.assertIn(base, model_runtime._PROXY_BY_BASE)
        finally:
            model_runtime.stop_prep_proxy(base)


class EndpointFragmentCredentialTests(unittest.TestCase):
    """A credential in a URL fragment is split out like a query credential.

    HTTP clients never send a fragment, so a fragment secret cannot authenticate
    a request; but the URL is written to the generated patch, the child argv and
    the run record, so leaving it there persists the secret.  ``F079`` in the
    paper-refine checkout found this after the patch had already been shipped to
    frozen roots.
    """

    def test_a_fragment_credential_is_split_out(self):
        safe, secret = model_runtime.split_endpoint_credentials(
            "https://gw/v1#api_key=SECRET"
        )
        self.assertEqual(safe, "https://gw/v1")
        self.assertEqual(secret, "SECRET")

    def test_a_fragment_credential_is_reported(self):
        self.assertEqual(
            model_runtime.endpoint_credentials("https://gw/v1#api_key=SECRET"),
            "fragment parameter 'api_key'",
        )

    def test_a_non_secret_fragment_survives(self):
        self.assertEqual(
            model_runtime.split_endpoint_credentials("https://gw/v1#section"),
            ("https://gw/v1#section", ""),
        )
        self.assertEqual(
            model_runtime.endpoint_credentials("https://gw/v1#section"), ""
        )

    def test_a_fragment_keeps_its_non_secret_pairs(self):
        safe, secret = model_runtime.split_endpoint_credentials(
            "https://gw/v1#model=x&token=S"
        )
        self.assertEqual(safe, "https://gw/v1#model=x")
        self.assertEqual(secret, "S")

    def test_a_fragment_credential_is_rejected_before_a_run(self):
        # Rejection is stronger than redaction: the operator is told to pass the
        # key separately instead of silently losing it.
        with self.assertRaises(model_runtime.ConfigError) as caught:
            model_runtime.resolve_agent_selection(
                harness="dsh", model="https://gw.example/v1#api_key=SECRET"
            )
        self.assertIn("fragment parameter", str(caught.exception))
        self.assertIn("--agent-model-api-key", str(caught.exception))


class SelectionRecordSchemaTests(unittest.TestCase):
    """``to_record`` is the one shape every consumer records.

    paper-refine and paper-refine-eval hand-assembled their own fields (one
    result recorded ``agent: qwen`` beside ``agent_harness: gpt-codex`` and
    ``agent_model: dots3-note-preview`` with empty ``model_name``/``endpoint``),
    so a reader could not tell which route ran.  Freezing the key set here makes
    a divergence a test failure instead of a data-quality surprise.
    """

    RECORD_KEYS = frozenset(
        {
            "harness",
            "model",
            "id",
            "legacy",
            "endpoint",
            "model_name",
            "api_key_set",
            "prep_keys",
        }
    )

    def record(self, **kwargs):
        selection = model_runtime.resolve_agent_selection(**kwargs)
        return selection.to_record()

    def test_the_record_has_exactly_the_frozen_keys(self):
        for kwargs in (
            {"harness": "dsh", "model": "deepseek-flash"},
            {"harness": "gpt-codex", "model": "gpt-sol"},
            {"harness": "dsh", "model": "dots3-note-preview"},
            {"harness": "dsh", "model": "https://gw.example/v1", "api_key": "k"},
        ):
            record = self.record(**kwargs)
            self.assertEqual(set(record), self.RECORD_KEYS, kwargs)
            self.assertTrue(record["harness"])
            self.assertTrue(record["model"])

    def test_the_record_is_json_safe_and_secret_free(self):
        record = self.record(
            harness="dsh", model="https://gw.example/v1", api_key="SECRET"
        )
        self.assertNotIn("SECRET", json.dumps(record))
        self.assertTrue(record["api_key_set"])
        self.assertIsNotNone(record["endpoint"])

    def test_an_endpoint_record_keeps_the_model_id_separate(self):
        record = self.record(
            harness="dsh", model="https://gw.example/v1", model_name="custom-7b"
        )
        self.assertEqual(record["model_name"], "custom-7b")
        self.assertEqual(record["endpoint"], "https://gw.example/v1")


class CodexEffortTranslationTests(unittest.TestCase):
    """Codex has no off/none spelling; every route must translate it.

    Only the qwen branch used to translate, so ``--reasoning-effort none`` on the
    GPT, Dots or config-owned route sent ``model_reasoning_effort="off"`` to a CLI
    that does not document it.
    """

    def args(self, model, harness="gpt-codex"):
        selection = model_runtime.resolve_agent_selection(
            harness=harness, model=model
        )
        return model_runtime.codex_provider_args(selection)

    def test_every_family_translates_off_to_the_lowest_level(self):
        with mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": "none"}):
            for model in ("dots3-note-preview", "qwen38-27b", "deepseek-flash"):
                args = self.args(model)
                self.assertIn('model_reasoning_effort="minimal"', args, model)
                self.assertNotIn('model_reasoning_effort="off"', args, model)

    def test_the_gpt_route_translates_an_off_override(self):
        with mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": "off"}):
            args = self.args("gpt-sol")
        self.assertIn('model_reasoning_effort="minimal"', args)

    def test_a_documented_level_is_passed_through(self):
        with mock.patch.dict(os.environ, {"PAPER_AGENT_REASONING_EFFORT": "high"}):
            args = self.args("dots3-note-preview")
        self.assertIn('model_reasoning_effort="high"', args)


class CatalogOverlayTests(unittest.TestCase):
    """The catalog overlay owns no state: the caller's table is the state.

    A malformed document raises the shared ``ConfigError``; a tolerated missing
    catalog returns ``None`` and changes nothing, which the caller must read as
    "keep your previous secrets", not as "no secrets".
    """

    def real_catalog(self):
        return Path(__file__).resolve().parents[1] / "agent_common" / "model_catalog.json"

    def table(self):
        """The runtime's table shape: one entry per catalog id, with its facts."""
        document = json.loads(self.real_catalog().read_text(encoding="utf-8"))
        return {
            entry["id"]: {
                "id": entry["id"],
                "context_window": 1,
                "max_tokens": 1,
                "chat_max_tokens": 2,
            }
            for entry in document["models"]
        }

    def test_a_valid_catalog_overlays_the_callers_table(self):
        from agent_common import catalog

        table = self.table()
        secrets = catalog.overlay_catalog(table, self.real_catalog(), missing_is_fatal=True)
        self.assertIsInstance(secrets, dict)
        qwen = next(entry for entry in table.values() if entry["id"] == "qwen3.8-27b")
        self.assertEqual(qwen["context_window"], 150000)

    def test_a_tolerated_missing_catalog_returns_none_and_changes_nothing(self):
        from agent_common import catalog

        table = self.table()
        before = json.loads(json.dumps(table))
        self.assertIsNone(
            catalog.overlay_catalog(
                table, Path("/nonexistent/model_catalog.json"), missing_is_fatal=False
            )
        )
        self.assertEqual(table, before)

    def test_a_fatal_missing_catalog_raises_the_shared_error(self):
        from agent_common import catalog

        with self.assertRaises(model_runtime.ConfigError):
            catalog.overlay_catalog(
                self.table(), Path("/nonexistent/model_catalog.json"),
                missing_is_fatal=True,
            )

    def test_a_table_entry_without_an_id_is_the_callers_error(self):
        from agent_common import catalog

        with self.assertRaises(model_runtime.ConfigError) as caught:
            catalog.overlay_catalog(
                {"broken": {"context_window": 1}}, self.real_catalog(),
                missing_is_fatal=True,
            )
        self.assertIn("model table entry", str(caught.exception))

    def test_a_malformed_document_raises_the_shared_error(self):
        from agent_common import catalog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_catalog.json"
            path.write_text(json.dumps({"schema_version": 2, "models": []}))
            with self.assertRaises(model_runtime.ConfigError):
                catalog.overlay_catalog(self.table(), path, missing_is_fatal=True)



class BareFileImportTests(unittest.TestCase):
    """The documented bare-file import (``sys.path`` + ``import model_runtime``) still works."""

    def test_a_bare_file_import_builds_the_runtime(self):
        import subprocess
        import sys

        package_dir = Path(__file__).resolve().parents[1] / "agent_common"
        code = (
            "import sys, json\n"
            "sys.path.insert(0, %r)\n"
            "import model_runtime as runtime\n"
            "print(json.dumps({\n"
            "  'level': runtime.default_reasoning_level('qwen3.8-27b'),\n"
            "  'error': runtime.ConfigError.__name__,\n"
            "}))\n" % str(package_dir)
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip())
        self.assertEqual(payload["level"], "medium")
        self.assertEqual(payload["error"], "ConfigError")


    def test_a_bare_file_import_shares_the_package_proxy_registry(self):
        import subprocess
        import sys

        package_dir = Path(__file__).resolve().parents[1] / "agent_common"
        code = (
            "import sys, json\n"
            "sys.path.insert(0, %r)\n"
            "import model_runtime as runtime\n"
            "import agent_common.llm_retry as package_retry\n"
            "proxy, base = runtime.start_compaction_proxy('http://127.0.0.1:1/v1')\n"
            "started = proxy is not None\n"
            "before = len(package_retry._PROXY_REGISTRY)\n"
            "runtime.stop_retry_proxy()\n"
            "print(json.dumps({\n"
            "  'same': runtime._SHARED_PROXY_REGISTRY is package_retry._PROXY_REGISTRY,\n"
            "  'retry_module': runtime.start_retry_proxy.__module__,\n"
            "  'started': started,\n"
            "  'before': before,\n"
            "  'after': len(package_retry._PROXY_REGISTRY),\n"
            "}))\n" % str(package_dir)
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip())
        self.assertTrue(payload["same"])
        self.assertEqual(payload["retry_module"], "agent_common.llm_retry")
        self.assertTrue(payload["started"])
        self.assertEqual(payload["before"], 1)
        self.assertEqual(payload["after"], 0)


class CatalogAnnotationTests(unittest.TestCase):
    def test_the_public_annotations_resolve(self):
        import typing

        from agent_common import catalog

        self.assertTrue(typing.get_type_hints(catalog.overlay_catalog))



class _Fixes20261215ModelRuntimeTests(unittest.TestCase):
    """Regression tests for the 2026-12-15 verified selection findings."""

    def test_config_owned_codex_accepts_an_unknown_raw_model(self):
        selection = model_runtime.resolve_agent_selection(legacy_agent="codex")
        self.assertEqual(
            model_runtime.selection_problem(selection, raw_model="o3-mini"), ""
        )
        dsh_selection = model_runtime.AgentSelection(harness="dsh", model=None)
        self.assertNotEqual(
            model_runtime.selection_problem(dsh_selection, raw_model="no-such"), ""
        )

    def test_selection_problem_rejects_cross_family_raw_model(self):
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="qwen38-27b"
        )
        self.assertNotEqual(
            model_runtime.selection_problem(
                selection, raw_model="deepseek-flash"
            ),
            "",
        )

    def test_raw_model_override_validates_the_harness_pair(self):
        selection = model_runtime.resolve_agent_selection(legacy_agent="codex")
        self.assertNotEqual(
            model_runtime.selection_problem(selection, raw_model="claude-opus"),
            "",
        )
        with self.assertRaises(model_runtime.ConfigError):
            model_runtime.dsh_patch_text(selection, raw_model="claude-opus")

    def test_selection_problem_endpoint_checks_capacities(self):
        with mock.patch.dict(
            os.environ, {"PAPER_AGENT_MAX_TOKENS": "-5"}, clear=True
        ):
            selection = model_runtime.resolve_agent_selection(
                harness="dsh",
                model="https://127.0.0.1:1/v1",
                model_name="m",
            )
            problem = model_runtime.selection_problem(selection)
        self.assertIn("max tokens must be positive", problem)

    def test_endpoint_context_requires_an_exact_integer(self):
        for value in (True, "10", 10.9, 1e400):
            with self.subTest(value=value):
                self.assertIsNone(
                    model_runtime._endpoint_context(
                        [{"id": "x", "context_length": value}], "x"
                    )
                )
        self.assertEqual(
            model_runtime._endpoint_context(
                [{"id": "x", "context_length": 10}], "x"
            ),
            10,
        )

    def test_module_docstring_names_the_sibling_imports(self):
        doc = model_runtime.__doc__ or ""
        self.assertNotIn("leaf module", doc)
        for name in ("proxy", "catalog", "endpoint", "errors", "redaction", "llm_retry"):
            self.assertIn(name, doc)


class _VerifiedModelRuntimeFixes20261227Tests(unittest.TestCase):
    """Regression cases for the 2026-12-27 verified model-runtime findings."""

    def test_raw_endpoint_override_ignores_the_named_family_env(self):
        selection = model_runtime.AgentSelection(
            harness="dsh", model="qwen38-27b"
        )
        with mock.patch.dict(
            os.environ, {"PAPER_QWEN_BASE_URL": "not-a-url"}, clear=True
        ):
            patch = model_runtime.dsh_patch_text(
                selection, raw_model="https://other.example/v1"
            )
        self.assertIn("other.example", patch)

    def test_query_named_endpoint_model_probes_context_like_model_name(self):
        query_selection = model_runtime.AgentSelection(
            harness="dsh", model="https://host/v1?model=x"
        )
        named_selection = model_runtime.AgentSelection(
            harness="dsh", model="https://host/v1", model_name="x"
        )
        with mock.patch.object(
            model_runtime,
            "_endpoint_catalog",
            return_value=[{"id": "x", "context_length": 200000}],
        ):
            query_result = model_runtime.resolve_endpoint_model(query_selection)
            named_result = model_runtime.resolve_endpoint_model(named_selection)
        self.assertEqual(query_result[0], "x")
        self.assertEqual(query_result[1], 200000)
        self.assertEqual(query_result, named_result)

    def test_compaction_proxy_target_rejects_credential_overrides(self):
        from agent_common import proxy

        selection = model_runtime.AgentSelection(
            harness="dsh", model="dots3-note-preview"
        )
        for raw in (
            "https://user:pw@host/v1",
            "https://host/v1?api_key=SECRET",
            "https://host/v1/api_key=SECRET",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    proxy.compaction_proxy_target(
                        selection, base_url_override=raw
                    ),
                    "",
                )
        self.assertEqual(
            proxy.compaction_proxy_target(
                selection,
                base_url_override="https://h/v1/chat/completions",
            ),
            "https://h/v1",
        )

    def test_base_url_override_is_rejected_on_routes_that_ignore_it(self):
        for model in ("gpt-sol", "claude-opus", "deepseek-flash"):
            with self.subTest(model=model):
                selection = model_runtime.resolve_agent_selection(
                    harness="dsh", model=model
                )
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.dsh_patch_text(
                        selection,
                        base_url_override="https://proxy.example/v1",
                    )
                self.assertIn("base_url_override", str(caught.exception))

    def test_prep_json_rejects_non_string_object_keys(self):
        for value in ({1: "x"}, {"outer": {2: "x"}}):
            with self.subTest(value=value):
                with self.assertRaises(model_runtime.ConfigError):
                    model_runtime.parse_prep_json(value)
        self.assertEqual(
            model_runtime.parse_prep_json({"temperature": 0}),
            {"temperature": 0},
        )

    def test_chunked_upstream_response_streams_before_eof(self):
        import time

        release = threading.Event()

        class SlowChunked(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                self.rfile.read(
                    int(self.headers.get("Content-Length") or 0)
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"6\r\ndata: \r\n")
                self.wfile.flush()
                try:
                    release.wait(timeout=4.0)
                    self.wfile.write(b"5\r\nhello\r\n0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        upstream = _start_server(SlowChunked)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {}
        )
        self.assertEqual(error, "")
        try:
            host, port = _host_port(base)
            connection = http.client.HTTPConnection(host, port, timeout=2.0)
            started = time.monotonic()
            connection.request(
                "POST", "/v1/chat/completions", body=b"{}"
            )
            response = connection.getresponse()
            first = response.read1(6)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 1.5)
            self.assertEqual(first, b"data: ")
            release.set()
            self.assertEqual(response.read(), b"hello")
            connection.close()
        finally:
            release.set()
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)


class _RepairCatalogMetadataParityTests(unittest.TestCase):
    """Regression cases for the 2026-12-28 repair round (R03)."""

    def test_overlay_rejects_missing_checker_required_metadata(self):
        from agent_common import catalog

        source = (
            Path(__file__).resolve().parents[1]
            / "agent_common"
            / "model_catalog.json"
        )
        base = json.loads(source.read_text(encoding="utf-8"))
        table = {
            entry["id"]: {"id": entry["id"], "context_window": 1, "max_tokens": 1}
            for entry in base["models"]
        }
        mutations = (
            ("missing source", lambda entry: entry.pop("source", None)),
            ("empty source", lambda entry: entry.__setitem__("source", [])),
            ("missing name", lambda entry: entry.pop("name", None)),
            ("blank name", lambda entry: entry.__setitem__("name", " ")),
            (
                "missing verified_at",
                lambda entry: entry.pop("verified_at", None),
            ),
            (
                "bad verified_at",
                lambda entry: entry.__setitem__("verified_at", "not-a-date"),
            ),
        )
        for label, mutate in mutations:
            document = json.loads(json.dumps(base))
            for entry in document["models"]:
                if entry["id"] == "qwen3.8-27b":
                    mutate(entry)
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model_catalog.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(model_runtime.ConfigError):
                    catalog.overlay_catalog(
                        {key: dict(value) for key, value in table.items()},
                        path,
                        missing_is_fatal=True,
                    )


class CatalogIdValidationTests(unittest.TestCase):
    def test_unreferenced_ids_must_be_nonempty_strings(self):
        from agent_common import catalog

        canonical = Path(catalog.__file__).with_name("model_catalog.json")
        for bad in (12, ""):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                data = json.loads(canonical.read_text())
                data["models"][0]["id"] = bad
                path = Path(directory) / "models.json"
                path.write_text(json.dumps(data))
                with self.assertRaises(model_runtime.ConfigError):
                    catalog.overlay_catalog({}, path, missing_is_fatal=True)


class CatalogContainerValidationTests(unittest.TestCase):
    def test_models_container_must_be_list(self):
        from agent_common import catalog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps({"schema_version": 1, "updated_at": "2026-01-01", "models": {}}))
            with self.assertRaises(model_runtime.ConfigError):
                catalog.overlay_catalog({}, path, missing_is_fatal=True)


class CatalogDateValidationTests(unittest.TestCase):
    def test_updated_at_matches_checker_date_contract(self):
        from agent_common import catalog

        for bad in ("not-a-date", None, 20261231):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "models.json"
                path.write_text(json.dumps({"schema_version": 1, "updated_at": bad, "models": []}))
                with self.assertRaises(model_runtime.ConfigError):
                    catalog.overlay_catalog({}, path, missing_is_fatal=True)


class CatalogRouteRedactionTests(unittest.TestCase):
    def test_malformed_route_diagnostics_mask_credentials(self):
        from agent_common import catalog

        canonical = Path(catalog.__file__).with_name("model_catalog.json")
        for field, value in (("base_url", {"api_key": "FAKE_SECRET"}),
                             ("provider", "api_key=FAKE_SECRET "),
                             ("provider", {"api_key": "FAKE_SECRET"})):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                data = json.loads(canonical.read_text())
                data["models"][0][field] = value
                path = Path(directory) / "catalog.json"
                path.write_text(json.dumps(data))
                with self.assertRaises(model_runtime.ConfigError) as error:
                    catalog.overlay_catalog({}, path, missing_is_fatal=True)
                self.assertIn(field, str(error.exception))
                self.assertNotIn("FAKE_SECRET", str(error.exception))


class ModelsListingIdTests(unittest.TestCase):
    def test_invalid_listing_id_fails_resolution(self):
        import io

        for bad_id in ({"bad": 1}, 12, "", None):
            with self.subTest(bad_id=bad_id):
                response = io.BytesIO(json.dumps({"data": [{"id": bad_id}]}).encode())
                with mock.patch.object(urllib.request, "build_opener") as opener:
                    opener.return_value.open.return_value = response
                    selection = model_runtime.resolve_agent_selection(
                        harness="dsh", model="https://endpoint.example/v1")
                    model, context, error = model_runtime.resolve_endpoint_model(selection)
                self.assertEqual(model, "")
                self.assertIsNone(context)
                self.assertIn("invalid model id", error)


class ChunkedResponseTruncationTests(unittest.TestCase):
    def test_chunked_response_must_finish_with_verified_terminator(self):
        class Chunked(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"3\r\nabc\r\n")
                if self.path.endswith("complete"):
                    self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True

        upstream = _start_server(Chunked)
        base, error = model_runtime.start_prep_proxy(
            "http://127.0.0.1:%d/v1" % upstream.server_address[1], {})
        self.assertEqual(error, "")
        try:
            for path in ("/v1/truncated", "/v1/complete"):
                with self.subTest(path=path):
                    host, port = _host_port(base)
                    connection = http.client.HTTPConnection(host, port, timeout=5)
                    try:
                        connection.request("GET", path)
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        if path.endswith("truncated"):
                            with self.assertRaises(http.client.IncompleteRead):
                                response.read()
                        else:
                            self.assertEqual(response.read(), b"abc")
                    finally:
                        connection.close()
        finally:
            model_runtime.stop_prep_proxy(base)
            _stop_server(upstream)


class MixedCaseCookieForwardingTests(unittest.TestCase):
    def test_both_proxies_combine_cookie_header_names_case_insensitively(self):
        class Recorder(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.server.cookies = self.headers.get_all("Cookie")
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        upstream = _start_server(Recorder)
        target = "http://127.0.0.1:%d/v1" % upstream.server_address[1]
        prep_base, error = model_runtime.start_prep_proxy(target, {})
        self.assertEqual(error, "")
        retry = llm_retry.RetryProxy(target)
        retry_base = retry.start()
        try:
            for base in (prep_base, retry_base):
                with self.subTest(base=base):
                    host, port = _host_port(base)
                    connection = http.client.HTTPConnection(host, port, timeout=5)
                    try:
                        connection.putrequest("POST", "/v1/chat")
                        connection.putheader("Content-Length", "2")
                        connection.putheader("Cookie", "a=1")
                        connection.putheader("cookie", "b=2")
                        connection.endheaders(b"{}")
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        response.read()
                        self.assertEqual(upstream.cookies, ["a=1; b=2"])
                    finally:
                        connection.close()
        finally:
            model_runtime.stop_prep_proxy(prep_base)
            retry.stop()
            _stop_server(upstream)

if __name__ == "__main__":
    unittest.main()
