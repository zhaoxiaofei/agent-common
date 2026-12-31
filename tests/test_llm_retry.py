"""Tests for the shared retry policy and the loopback retrying proxy."""

from __future__ import annotations

import http.client
import json
import re
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from agent_common.llm_retry import (
    DEFAULT_POLICY,
    RetryProxy,
    RetrySchedule,
    _forwardable_request_headers,
    _forwardable_response_headers,
    default_log,
    dots_dsh_overlay,
    load_policy,
)


class ScheduleTests(unittest.TestCase):
    def test_the_documented_schedule_starts_at_ten_and_caps_at_one_hour(self):
        schedule = RetrySchedule(load_policy())
        self.assertEqual(
            [int(delay) for delay in schedule.delays()],
            [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 3600],
        )

    def test_only_transient_codes_and_statuses_are_retryable(self):
        schedule = RetrySchedule(load_policy())
        self.assertTrue(schedule.status_is_retryable(429))
        self.assertTrue(schedule.status_is_retryable(503))
        self.assertFalse(schedule.status_is_retryable(400))
        self.assertTrue(schedule.code_is_retryable("RATE_LIMIT"))
        self.assertFalse(schedule.code_is_retryable("INVALID_REQUEST"))

    def test_retry_after_is_honoured_up_to_the_cap(self):
        schedule = RetrySchedule(load_policy())
        self.assertEqual(schedule.delay(3, retry_after=7), 7)
        self.assertEqual(schedule.delay(3, retry_after=999999), 3600)

    def test_a_missing_policy_file_falls_back_to_the_defaults(self):
        policy = load_policy("/nonexistent/llm_policy.json")
        self.assertEqual(policy["retry"]["max_delay_seconds"], 3600)
        self.assertEqual(policy["retry"]["max_retries"], 10)


class ScheduleValidationTests(unittest.TestCase):
    def test_the_documented_examples_are_the_jitter_free_schedule(self):
        schedule = RetrySchedule(load_policy())
        self.assertEqual(schedule.delay(1, jitter=False), 10)
        self.assertEqual(schedule.delay(3, jitter=False), 40)
        self.assertIn("jitter=False", RetrySchedule.delay.__doc__)

    def test_a_directly_constructed_schedule_rejects_bad_delays(self):
        for retry in (
            {"initial_delay_seconds": -1, "max_delay_seconds": 2, "max_retries": 2},
            {
                "initial_delay_seconds": float("nan"),
                "max_delay_seconds": 2,
                "max_retries": 2,
            },
            {
                "initial_delay_seconds": 1,
                "max_delay_seconds": 2,
                "max_retries": 2,
                "jitter_ratio": -1,
            },
        ):
            with self.subTest(retry=retry):
                with self.assertRaises(ValueError):
                    RetrySchedule({"retry": retry})

    def test_validation_preserves_the_constructors_optional_defaults(self):
        schedule = RetrySchedule(
            {
                "retry": {
                    "initial_delay_seconds": 1,
                    "max_delay_seconds": 2,
                    "max_retries": 2,
                }
            }
        )
        self.assertEqual(schedule.jitter_ratio, 0.0)
        self.assertEqual(schedule.retry_after_cap_seconds, 2)
        self.assertEqual(schedule.retryable_statuses, frozenset())
        self.assertEqual(schedule.retryable_codes, frozenset())

    def test_a_large_retry_number_caps_instead_of_overflowing(self):
        schedule = RetrySchedule(load_policy())
        delay = schedule.delay(100000, jitter=False)
        self.assertEqual(delay, schedule.max_delay_seconds)


class ProxyTargetTests(unittest.TestCase):
    def test_a_base_query_is_preserved_on_every_forwarded_path(self):
        proxy = RetryProxy("https://host/v1?api-version=2024")
        self.assertEqual(proxy.target_path("/chat"), "/v1/chat?api-version=2024")
        self.assertEqual(
            proxy.target_path("/v1/chat?x=1"), "/v1/chat?x=1&api-version=2024"
        )

    def test_an_already_prefixed_path_with_a_query_is_not_prefixed_twice(self):
        proxy = RetryProxy("http://host/v1")
        self.assertEqual(proxy.target_path("/v1?x=1"), "/v1?x=1")
        self.assertEqual(proxy.target_path("/v1/chat?x=1"), "/v1/chat?x=1")

    def test_a_query_value_ending_in_a_slash_is_preserved(self):
        for base, expected in (
            ("https://host/v1?path=/", "/v1/chat?path=/"),
            ("https://host/v1?api-version=2024/", "/v1/chat?api-version=2024/"),
        ):
            with self.subTest(base=base):
                proxy = RetryProxy(base)
                self.assertEqual(proxy.upstream_base, base)
                self.assertEqual(proxy.target_path("/chat"), expected)

    def test_a_credential_bearing_client_query_is_refused(self):
        proxy = RetryProxy("https://host/v1")
        for target in (
            "/v1/chat?api_key=SECRET",
            "/v1/chat?x=1&tokens=SECRET",
            "/v1/chat?x=1;password=SECRET",
        ):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    proxy.target_path(target)
        self.assertEqual(proxy.target_path("/v1/chat?x=1"), "/v1/chat?x=1")

    def test_userinfo_and_fragment_are_rejected_instead_of_dropped(self):
        for url in (
            "https://user:secret@host/v1",
            "https://host/v1#fragment",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    RetryProxy(url)


class HopByHopHeaderTests(unittest.TestCase):
    def test_connection_named_request_headers_are_not_forwarded(self):
        forwarded = _forwardable_request_headers(
            {
                "Connection": "X-Secret, keep-alive",
                "X-Secret": "SECRET",
                "Authorization": "Bearer live",
                "Content-Type": "application/json",
            }
        )
        self.assertNotIn("X-Secret", forwarded)
        self.assertNotIn("Connection", forwarded)
        self.assertEqual(forwarded["Authorization"], "Bearer live")
        self.assertEqual(forwarded["Content-Type"], "application/json")

    def test_connection_named_response_headers_are_not_relayed(self):
        forwarded = _forwardable_response_headers(
            [
                ("Connection", "X-Secret"),
                ("X-Secret", "SECRET"),
                ("Content-Type", "application/json"),
            ]
        )
        self.assertNotIn(("X-Secret", "SECRET"), forwarded)
        self.assertNotIn(("Connection", "X-Secret"), forwarded)
        self.assertIn(("Content-Type", "application/json"), forwarded)


class OpenFailureTests(unittest.TestCase):
    def test_a_failed_request_closes_the_connection(self):
        closed = []

        class FakeConnection:
            def __init__(self, *args, **kwargs):
                pass

            def request(self, *args, **kwargs):
                raise OSError("connect refused")

            def close(self):
                closed.append(True)

        proxy = RetryProxy("http://127.0.0.1:1/v1")
        with mock.patch.object(http.client, "HTTPConnection", FakeConnection):
            with self.assertRaises(OSError):
                proxy.open("POST", "/v1/chat", {}, b"{}")
        self.assertTrue(closed)


class SuccessCloseTests(unittest.TestCase):
    def test_the_success_path_closes_the_response_and_connection(self):
        class FakeResponse:
            def __init__(self):
                self.payload = [b"ok"]
                self.closed = False

            def read(self, size=-1):
                return self.payload.pop(0) if self.payload else b""

            def close(self):
                self.closed = True

        class FakeConnection:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        response = FakeResponse()
        connection = FakeConnection()
        proxy = RetryProxy("http://127.0.0.1:1/v1")
        proxy.open = mock.Mock(return_value=(200, [], response, connection))
        base = proxy.start()
        try:
            with urllib.request.urlopen(base + "/v1/chat", timeout=5) as reply:
                self.assertEqual(reply.status, 200)
                self.assertEqual(reply.read(), b"ok")
        finally:
            proxy.stop()
        self.assertTrue(response.closed)
        self.assertTrue(connection.closed)


class _CountingUpstream(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.server.hits = getattr(self.server, "hits", 0) + 1
        payload = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class InvalidContentLengthTests(unittest.TestCase):
    def test_an_invalid_content_length_is_rejected_before_forwarding(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _CountingUpstream)
        upstream.hits = 0
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = RetryProxy("http://127.0.0.1:%d/v1" % upstream.server_address[1])
        base = proxy.start()
        try:
            parsed = urllib.parse.urlsplit(base)
            connection = http.client.HTTPConnection(
                parsed.hostname, parsed.port, timeout=5
            )
            connection.putrequest("POST", "/v1/chat/completions")
            connection.putheader("Content-Length", "abc")
            connection.endheaders()
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            response.read()
            connection.close()
            self.assertEqual(upstream.hits, 0)
        finally:
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()


class _DuplicateHeaderUpstream(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.send_header("Server", "upstream-server")
        self.send_header("Date", "Thu, 01 Jan 1970 00:00:00 GMT")
        self.end_headers()
        self.wfile.write(b"{}")


class DuplicateResponseHeaderTests(unittest.TestCase):
    def test_the_retry_proxy_emits_one_server_and_date_pair(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _DuplicateHeaderUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = RetryProxy("http://127.0.0.1:%d/v1" % upstream.server_address[1])
        base = proxy.start()
        try:
            parsed = urllib.parse.urlsplit(base)
            connection = http.client.HTTPConnection(
                parsed.hostname, parsed.port, timeout=5
            )
            connection.request("POST", "/v1/chat", body=b"{}")
            response = connection.getresponse()
            response.read()
            names = [name.lower() for name, _ in response.getheaders()]
            self.assertEqual(names.count("server"), 1)
            self.assertEqual(names.count("date"), 1)
            connection.close()
        finally:
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()


class _SlowErrorBody(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        # Promise a body, send the headers, then stall past the proxy timeout.
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.flush()
        time.sleep(0.6)


class ErrorBodyTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SlowErrorBody)
        threading.Thread(
            target=self.upstream.serve_forever, daemon=True
        ).start()
        policy = json.loads(json.dumps(DEFAULT_POLICY))
        policy["retry"].update(
            {
                "initial_delay_seconds": 0.01,
                "max_delay_seconds": 0.02,
                "max_retries": 1,
                "jitter_ratio": 0.0,
            }
        )
        self.logs = []
        self.proxy = RetryProxy(
            "http://127.0.0.1:%d/v1" % self.upstream.server_address[1],
            RetrySchedule(policy),
            timeout=0.2,
            log=self.logs.append,
        )
        self.base = self.proxy.start()

    def tearDown(self):
        self.proxy.stop()
        self.upstream.shutdown()
        self.upstream.server_close()

    def test_a_timeout_while_reading_a_retryable_body_is_retried(self):
        request = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=b'{"model":"m"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=5)
        # The structured last response reaches the client; the handler did not
        # die with a RemoteDisconnected.
        self.assertEqual(caught.exception.code, 503)
        self.assertTrue(
            any("body read failed" in line for line in self.logs), self.logs
        )


class RedirectRefusalTests(unittest.TestCase):
    def test_a_redirect_is_refused_and_location_is_not_relayed(self):
        class Target(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.server.hits = getattr(self.server, "hits", 0) + 1
                body = b"landed"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class Redirector(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
                return

            def do_GET(self):  # noqa: N802 - stdlib name
                self.send_response(302)
                self.send_header(
                    "Location",
                    "http://127.0.0.1:%d/landed" % self.server.target_port,
                )
                self.send_header("Content-Length", "0")
                self.end_headers()

        target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
        target.hits = 0
        redirector = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        redirector.target_port = target.server_address[1]
        for server in (target, redirector):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        proxy = RetryProxy(
            "http://127.0.0.1:%d/v1" % redirector.server_address[1]
        )
        base = proxy.start()
        try:
            request = urllib.request.Request(
                base + "/v1/chat",
                headers={"Authorization": "Bearer SECRET"},
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 502)
            self.assertIsNone(caught.exception.headers.get("Location"))
            self.assertEqual(target.hits, 0)
        finally:
            proxy.stop()
            for server in (target, redirector):
                server.shutdown()
                server.server_close()


class TruncatedSuccessBodyTests(unittest.TestCase):
    def test_the_upstream_content_length_is_preserved(self):
        class Truncated(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
                return

            def do_POST(self):  # noqa: N802 - stdlib name
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"x")
                self.wfile.flush()
                self.close_connection = True

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Truncated)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = RetryProxy("http://127.0.0.1:%d/v1" % upstream.server_address[1])
        base = proxy.start()
        try:
            parsed = urllib.parse.urlsplit(base)
            connection = http.client.HTTPConnection(
                parsed.hostname, parsed.port, timeout=5
            )
            connection.request("POST", "/v1/chat", body=b"{}")
            response = connection.getresponse()
            # The relay buffers the body before writing the response line, so
            # an IncompleteRead becomes a typed 502 instead of a short 200.
            self.assertEqual(response.status, 502)
            response.read()
            connection.close()
        finally:
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()


class MalformedPolicyFallbackTests(unittest.TestCase):
    def write_policy(self, document):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "llm_policy.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_an_infinite_numeric_value_falls_back_instead_of_raising(self):
        # JSON 1e400 parses as inf; int(inf) raises OverflowError, which used to
        # escape load_policy's documented fallback.
        policy = load_policy(self.write_policy({"retry": {"max_retries": 1e400}}))
        self.assertEqual(policy["retry"]["max_retries"], 10)
        self.assertEqual(policy["retry"]["max_delay_seconds"], 3600)

    def test_a_malformed_dots_section_falls_back_to_the_defaults(self):
        for dots in (
            {"regular_api_key_env": ["DOTS_API_KEY"]},
            {"compaction_api_key_env": 1474},
            {"compaction_provider": ""},
            {"compaction_api_key_aliases": "DOTS_API_KEY_1474"},
        ):
            with self.subTest(dots=dots):
                policy = load_policy(self.write_policy({"dots": dots}))
                self.assertEqual(
                    policy["dots"]["regular_api_key_env"], "DOTS_API_KEY"
                )
                self.assertEqual(
                    policy["dots"]["compaction_api_key_env"],
                    "DOTS_API_KEY_1474",
                )


class LoggingTests(unittest.TestCase):
    def test_a_raising_callback_does_not_escape_the_retry_proxy(self):
        proxy = RetryProxy(
            "https://api.example/v1",
            log=lambda _message: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        proxy.log("retry 1/10 in 10s")  # must not raise

    def test_a_closed_stderr_does_not_escape_default_log(self):
        class ClosedStderr:
            def write(self, _message):
                raise ValueError("I/O operation on closed file")

            def flush(self):
                raise ValueError("I/O operation on closed file")

        with mock.patch("sys.stderr", ClosedStderr()):
            default_log("retry 1/10 in 10s")  # must not raise


class _Upstream(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
        return

    def do_POST(self):  # noqa: N802 - stdlib name
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        self.server.hits += 1  # type: ignore[attr-defined]
        if self.server.hits < 3:  # type: ignore[attr-defined]
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"tpm"}')
            return
        payload = json.dumps({"ok": True, "body": json.loads(body)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        self.upstream.hits = 0
        threading.Thread(
            target=self.upstream.serve_forever, daemon=True
        ).start()
        policy = json.loads(json.dumps(DEFAULT_POLICY))
        policy["retry"].update(
            {
                "initial_delay_seconds": 0.01,
                "max_delay_seconds": 0.05,
                "max_retries": 4,
                "jitter_ratio": 0.0,
            }
        )
        self.proxy = RetryProxy(
            "http://127.0.0.1:%d/v1" % self.upstream.server_address[1],
            RetrySchedule(policy),
        )
        self.base = self.proxy.start()

    def tearDown(self):
        self.proxy.stop()
        self.upstream.shutdown()
        self.upstream.server_close()

    def test_a_429_is_retried_and_the_same_body_reaches_upstream(self):
        request = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=b'{"model":"m"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            self.assertEqual(response.status, 200)
            body = json.loads(response.read())
        self.assertTrue(body["ok"])
        self.assertEqual(self.upstream.hits, 3)


class DshOverlayIdleBoundTests(unittest.TestCase):
    """The Dots overlay's watchdog covers the whole retry ladder (F068).

    A jittered retry sleeps up to ``1 + jitter_ratio`` times the configured
    delay, and every attempt can additionally spend its own upstream timeout
    before the next sleep starts.  A bound that covers only the nominal sleeps
    aborts a retry sequence the proxy would still have completed.
    """

    def test_the_idle_bound_covers_jitter_and_per_attempt_time(self):
        schedule = RetrySchedule(load_policy())
        needed_ms = int(
            (
                sum(schedule.delays()) * (1.0 + schedule.jitter_ratio)
                + (schedule.max_retries + 1) * 600.0
            )
            * 1000
        )
        overlay = dots_dsh_overlay(
            model="dots3-note-prev",
            base_url="https://note3-prev-api.askdiandian.com/v1",
            context_window=393000,
            max_tokens=65536,
        )
        match = re.search(r"streamIdleTimeoutMs:\s*(\d+)", overlay)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), needed_ms)

    def test_the_idle_bound_covers_a_retry_after_cap_above_max_delay(self):
        # A ``Retry-After`` hint may sleep up to ``retry_after_cap_seconds``,
        # which can exceed ``max_delay_seconds``.  The old bound used only the
        # exponential schedule, so it under-sized the watchdog.
        policy = {
            "retry": {
                "initial_delay_seconds": 10,
                "multiplier": 2,
                "max_delay_seconds": 20,
                "max_retries": 2,
                "jitter_ratio": 0.1,
                "retry_after_cap_seconds": 3600,
                "retryable_http_statuses": [429],
                "retryable_error_codes": ["RATE_LIMIT"],
            },
            "compaction": {"compaction_stream_idle_timeout_ms": 0},
        }
        schedule = RetrySchedule(policy)
        per_retry = schedule.delay(1, retry_after=3600, jitter=False)
        self.assertEqual(per_retry, 3600.0)
        needed_ms = int(
            (
                per_retry * schedule.max_retries * (1.0 + schedule.jitter_ratio)
                + (schedule.max_retries + 1) * 600.0
            )
            * 1000
        )
        overlay = dots_dsh_overlay(
            policy,
            model="dots3-note-prev",
            base_url="https://note3-prev-api.askdiandian.com/v1",
            context_window=393000,
            max_tokens=65536,
        )
        match = re.search(r"streamIdleTimeoutMs:\s*(\d+)", overlay)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), needed_ms)

    def test_an_explicit_longer_idle_override_still_wins(self):
        overlay = dots_dsh_overlay(
            model="dots3-note-prev",
            base_url="https://note3-prev-api.askdiandian.com/v1",
            context_window=393000,
            max_tokens=65536,
            stream_idle_timeout_ms=99_000_000,
        )
        match = re.search(r"streamIdleTimeoutMs:\s*(\d+)", overlay)
        self.assertIsNotNone(match)
        self.assertEqual(int(match.group(1)), 99_000_000)



class _Fixes20261215RetryProxyTests(unittest.TestCase):
    """Regression tests for the 2026-12-15 verified retry/proxy findings."""

    def test_deeply_encoded_dot_segments_are_rejected_by_both_proxies(self):
        from agent_common import llm_retry, proxy

        encoded = "%2e%2e"
        for _ in range(9):
            encoded = encoded.replace("%", "%25")
        for module in (llm_retry, proxy):
            with self.subTest(module=module.__name__):
                with self.assertRaises(ValueError):
                    module._reject_dot_segments("/" + encoded + "/admin")
        self.assertIs(proxy._reject_dot_segments, llm_retry._reject_dot_segments)

    def test_deep_merge_guards_missing_base_keys(self):
        from agent_common import proxy
        from agent_common.errors import ConfigError

        first = {}
        second = {"a": first}
        first["b"] = second
        with self.assertRaises(ConfigError):
            proxy.deep_merge({}, first)
        deep = {}
        cursor = deep
        for _ in range(100):
            cursor["k"] = {}
            cursor = cursor["k"]
        with self.assertRaises(ConfigError):
            proxy.deep_merge({}, deep)

    def test_prep_proxy_target_query_keeps_semicolon_parameters_separate(self):
        from agent_common import llm_retry, proxy

        base, error = proxy.start_prep_proxy(
            "https://example.com/v1?a=1;b=2", {"x": 1}
        )
        self.assertEqual(error, "")
        try:
            servers = list(llm_retry._PROXY_REGISTRY.targets(kind="prep"))
            queries = [getattr(server, "target_query", None) for server in servers]
        finally:
            if base:
                proxy.stop_prep_proxy(base)
        self.assertIn("a=1&b=2", queries)

    def test_overlay_rejects_non_integer_capacities(self):
        for context_window, max_tokens in (
            (10, True),
            (10.9, 5),
            ("10", "5"),
        ):
            with self.subTest(context_window=context_window, max_tokens=max_tokens):
                with self.assertRaises(ValueError):
                    dots_dsh_overlay(
                        model="m",
                        base_url="https://host/v1",
                        context_window=context_window,
                        max_tokens=max_tokens,
                    )

    def test_retry_schedule_rejects_falsy_non_mapping_retry(self):
        for value in ([], "", 0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetrySchedule({"retry": value})
        self.assertEqual(RetrySchedule({"retry": None}).max_retries, 10)

    def test_proxy_module_doc_example_has_the_right_arity(self):
        from agent_common import proxy

        doc = proxy.__doc__ or ""
        self.assertIn('start_prep_proxy("https://host/v1"', doc)
        self.assertNotIn("start_prep_proxy(selection)", doc)

class DuplicateContentLengthTests(unittest.TestCase):
    def test_conflicting_or_blank_lengths_rejected_before_read(self):
        import io
        from email.message import Message
        from agent_common.llm_retry import _read_request_body

        for values in (("3", "5"), ("",), ("3", ""), ("3", "bad")):
            with self.subTest(values=values):
                headers = Message()
                for value in values:
                    headers["Content-Length"] = value
                body = io.BytesIO(b"abcde")
                with self.assertRaises(ValueError):
                    _read_request_body(body, headers)
                self.assertEqual(body.tell(), 0)
        headers = Message()
        headers["Content-Length"] = "3"
        headers["content-length"] = "3"
        self.assertEqual(_read_request_body(io.BytesIO(b"abc"), headers), b"abc")


class MultipleTransferEncodingTests(unittest.TestCase):
    def test_any_transfer_encoding_is_unsupported(self):
        from email.message import Message
        from agent_common.llm_retry import _request_is_chunked

        for values in (("identity", "chunked"), ("gzip",), ("",), ("CHUNKED",)):
            with self.subTest(values=values):
                headers = Message()
                headers["Content-Length"] = "3"
                for value in values:
                    headers["Transfer-Encoding"] = value
                self.assertTrue(_request_is_chunked(headers))
        self.assertFalse(_request_is_chunked({"Content-Length": "3"}))


class FragmentRequestTargetTests(unittest.TestCase):
    def test_fragments_are_rejected_by_both_proxies(self):
        from types import SimpleNamespace
        from agent_common.proxy import _PrepProxyHandler

        retry = RetryProxy("https://host/v1")
        prep = object.__new__(_PrepProxyHandler)
        prep.server = SimpleNamespace(target_base="https://host/v1", target_query="")
        for target in ("/chat#api_key=FAKE_SECRET", "/chat?x=1#fragment", "/chat#"):
            for make_target in (retry.target_path, lambda path: prep._target()):
                with self.subTest(target=target, make_target=make_target):
                    prep.path = target
                    with self.assertRaises(ValueError) as caught:
                        make_target(target)
                    self.assertNotIn("FAKE_SECRET", str(caught.exception))


class RetryProxyHostValidationTests(unittest.TestCase):
    def test_host_whitespace_is_rejected_at_construction(self):
        for host in ("bad host", "bad\u00a0host"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError) as error:
                    RetryProxy("http://" + host + "/v1")
                self.assertIn("invalid host", str(error.exception))
        self.assertEqual(RetryProxy("http://localhost:8080/v1").upstream_base,
                         "http://localhost:8080/v1")


if __name__ == "__main__":
    unittest.main()
