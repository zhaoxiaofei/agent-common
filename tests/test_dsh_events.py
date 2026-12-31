"""Tests for the shared dsh --json event parsing."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from agent_common import dsh_events
from agent_common.dsh_events import (
    line_turn_end_failed,
    parse_event,
    turn_end_error,
    turn_end_failed,
)


class ParseEventTests(unittest.TestCase):
    def test_a_json_object_line_parses_from_bytes_and_text(self):
        line = b'{"type":"status","phase":"turn_end","status":"ok"}'
        self.assertEqual(parse_event(line)["status"], "ok")
        self.assertEqual(parse_event(line.decode())["status"], "ok")

    def test_non_event_lines_do_not_parse(self):
        for line in (b"", b"not json", b"[1,2]", b'"text"'):
            self.assertIsNone(parse_event(line))


class TurnEndTests(unittest.TestCase):
    def test_the_old_turn_end_shape(self):
        self.assertIs(turn_end_failed({"type": "turn_end", "status": "ok"}), False)
        self.assertIs(turn_end_failed({"type": "turn_end", "status": "error"}), True)
        self.assertIs(
            turn_end_failed({"type": "turn_end", "status": "cancelled"}), True
        )

    def test_the_current_status_phase_shape(self):
        event = {
            "type": "status",
            "phase": "turn_end",
            "reason": {"kind": "completed"},
        }
        self.assertIs(turn_end_failed(event), False)
        event["reason"] = {"kind": "error"}
        self.assertIs(turn_end_failed(event), True)

    def test_success_requires_positive_evidence(self):
        # A turn-end with no status/kind cannot be assumed successful, and a
        # non-success kind wins over a stale status=ok.
        self.assertIs(turn_end_failed({"type": "turn_end"}), True)
        self.assertIs(
            turn_end_failed({"type": "turn_end", "status": "ok", "kind": "cancelled"}),
            True,
        )
        self.assertIs(
            turn_end_failed(
                {
                    "type": "status",
                    "phase": "turn_end",
                    "status": "ok",
                    "reason": {"kind": "cancelled"},
                }
            ),
            True,
        )
        self.assertIs(
            turn_end_failed(
                {"type": "turn_end", "status": "ok", "kind": "completed"}
            ),
            False,
        )

    def test_non_turn_end_events_are_none(self):
        self.assertIsNone(turn_end_failed({"type": "text"}))
        self.assertIsNone(line_turn_end_failed(b"not json"))
        self.assertIsNone(line_turn_end_failed(b'{"type":"text"}'))

    def test_no_turn_end_event_is_not_success(self):
        # Callers treat a missing turn_end separately; None is not False.
        self.assertIsNone(line_turn_end_failed(b'{"type":"session"}'))


class TurnEndErrorTests(unittest.TestCase):
    def test_error_message_prefers_the_error_object(self):
        self.assertEqual(
            turn_end_error({"kind": "error", "error": {"message": "boom"}}), "boom"
        )
        self.assertEqual(
            turn_end_error({"kind": "error", "error": {"code": "E1"}}), "E1"
        )

    def test_string_error_and_reason_message_are_used(self):
        self.assertEqual(turn_end_error({"kind": "error", "error": "bad"}), "bad")
        self.assertEqual(turn_end_error({"kind": "error", "message": "why"}), "why")

    def test_non_error_reason_is_empty(self):
        self.assertEqual(turn_end_error({"kind": "completed"}), "")
        self.assertEqual(turn_end_error(None), "")

    def test_every_failure_kind_produces_a_diagnostic(self):
        # ``failed`` is in FAILURE_KINDS, so turn_end_error must agree with
        # turn_end_failed about the same event.
        self.assertEqual(turn_end_error({"kind": "failed", "message": "why"}), "why")
        self.assertEqual(
            turn_end_error({"kind": "Failed"}),
            "turn ended with an error",
        )


class FailureClassificationTests(unittest.TestCase):
    """A failure is classified and redacted before it is stored."""

    def event(self, message, code="TRANSPORT", kind="error"):
        return {
            "type": "turn_end",
            "reason": {"kind": kind, "code": code, "error": {"message": message}},
        }

    def test_transport_is_retryable(self):
        failure = dsh_events.classify_turn_end(
            self.event("DeepSeek Messages transport failed")
        )
        self.assertEqual(failure.kind, dsh_events.FAILURE_TRANSPORT)
        self.assertTrue(failure.retryable)

    def test_rate_limit_and_timeout_are_retryable(self):
        for message, kind in (
            ("429 Too Many Requests", dsh_events.FAILURE_RATE_LIMIT),
            ("quota exceeded", dsh_events.FAILURE_RATE_LIMIT),
            ("request timed out", dsh_events.FAILURE_TIMEOUT),
        ):
            failure = dsh_events.classify_turn_end(self.event(message, code=""))
            self.assertEqual(failure.kind, kind, message)
            self.assertTrue(failure.retryable, message)

    def test_auth_and_context_window_are_not_retryable(self):
        auth = dsh_events.classify_turn_end(
            self.event("401 invalid api key", code="AUTH")
        )
        self.assertEqual(auth.kind, dsh_events.FAILURE_AUTH)
        self.assertFalse(auth.retryable)
        context = dsh_events.classify_turn_end(
            self.event("maximum context length is 8192 tokens", code="")
        )
        self.assertEqual(context.kind, dsh_events.FAILURE_CONTEXT_WINDOW)
        self.assertFalse(context.retryable)

    def test_bare_auth_status_with_provider_credential_message(self):
        for status in (401, 403):
            with self.subTest(status=status):
                failure = dsh_events.classify_turn_end(
                    self.event(f"{status} invalid api key", code="AUTH")
                )
                self.assertEqual(failure.detail.get("status"), status)
                self.assertEqual(failure.kind, dsh_events.FAILURE_AUTH)
                self.assertFalse(failure.retryable)
        incidental = dsh_events.classify_turn_end(
            self.event("401 invalid citation key", code="")
        )
        self.assertNotIn("status", incidental.detail)

    def test_an_unclassified_failure_is_not_retryable_by_default(self):
        failure = dsh_events.classify_turn_end(
            self.event("something odd happened", code="")
        )
        self.assertEqual(failure.kind, dsh_events.FAILURE_UNKNOWN)
        self.assertFalse(failure.retryable)

    def test_a_successful_turn_has_no_failure(self):
        self.assertIsNone(
            dsh_events.classify_turn_end({"type": "turn_end", "status": "ok"})
        )
        self.assertIsNone(dsh_events.classify_turn_end({"type": "text"}))

    def test_a_credential_in_the_message_is_redacted(self):
        failure = dsh_events.classify_turn_end(
            self.event(
                "transport failed for https://user:pw@api.example/v1?api_key=S"
            )
        )
        self.assertNotIn("pw@", failure.message)
        self.assertNotIn("api_key=S", failure.message)
        self.assertNotIn("pw@", failure.as_record()["excerpt"])

    def test_a_credential_in_the_code_is_redacted(self):
        failure = dsh_events.classify_turn_end(
            {
                "type": "turn_end",
                "reason": {
                    "kind": "error",
                    "code": "https://user:pw@host/v1",
                    "error": {"message": "boom"},
                },
            }
        )
        self.assertNotIn("pw@", failure.code)
        self.assertNotIn("pw@", failure.one_line())
        self.assertNotIn("pw@", json.dumps(failure.as_record()))

    def test_the_status_code_survives(self):
        failure = dsh_events.classify_turn_end(
            self.event("upstream returned HTTP 503", code="")
        )
        self.assertEqual(failure.detail.get("status"), 503)
        self.assertEqual(failure.kind, dsh_events.FAILURE_CAPACITY)

    def test_the_record_is_json_safe(self):
        failure = dsh_events.classify_turn_end(self.event("boom", code=""))
        json.dumps(failure.as_record())
        self.assertIn("not retryable", failure.one_line())


class StatusExtractionTests(unittest.TestCase):
    """Only a real HTTP status is a status."""

    def failure(self, message):
        return dsh_events.classify_turn_end(
            {"type": "turn_end", "reason": {"kind": "error", "error": {"message": message}}}
        )

    def test_an_ordinary_number_is_not_a_status(self):
        for message in ("max_tokens=512 truncated", "line 450 of the file"):
            self.assertIsNone(self.failure(message).detail.get("status"), message)

    def test_a_contextual_status_is_extracted(self):
        self.assertEqual(self.failure("HTTP 503 from upstream").detail["status"], 503)
        self.assertEqual(self.failure("status code 401").detail["status"], 401)

    def test_a_bare_canonical_code_is_a_status(self):
        self.assertEqual(self.failure("429 Too Many Requests").detail["status"], 429)

    def test_a_numeric_substring_does_not_classify_as_auth(self):
        # "1401" contains "401"; the substring rule made a retryable failure
        # look like a non-retryable authentication failure.
        failure = self.failure("trace id 1401 internal")
        self.assertNotEqual(failure.kind, dsh_events.FAILURE_AUTH)
        self.assertIsNone(failure.detail.get("status"))

    def test_a_500_is_capacity(self):
        failure = self.failure("HTTP 500 internal server error")
        self.assertEqual(failure.kind, dsh_events.FAILURE_CAPACITY)
        self.assertTrue(failure.retryable)



class BareFileRedactionTests(unittest.TestCase):
    """A bare-file import must not silently degrade the failure-message redaction."""

    def test_a_bare_file_load_redacts_a_credential_assignment(self):
        import importlib.util
        import sys

        path = Path(__file__).resolve().parents[1] / "agent_common" / "dsh_events.py"
        spec = importlib.util.spec_from_file_location("bare_dsh_events", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["bare_dsh_events"] = module
        try:
            spec.loader.exec_module(module)
            failure = module.classify_turn_end(
                {
                    "type": "turn_end",
                    "status": "error",
                    "message": "transport failed for https://h/v1 and api_key=SECRET2",
                }
            )
        finally:
            sys.modules.pop("bare_dsh_events", None)
        self.assertNotIn("SECRET2", failure.detail.get("excerpt") or "")
        self.assertNotIn("SECRET2", failure.message)



class _Fixes20261215AgentFailureDocTests(unittest.TestCase):
    """Regression test for the 2026-12-15 verified one_line docstring finding."""

    def test_one_line_docstring_example_matches_implementation(self):
        doc = dsh_events.AgentFailure.one_line.__doc__ or ""
        example = dsh_events.AgentFailure("transport", "TRANSPORT", "msg", True).one_line()
        self.assertEqual(example, "transport (TRANSPORT); retryable; msg")
        self.assertIn("transport (TRANSPORT); retryable;", doc)
        self.assertNotIn("transport (TRANSPORT, retryable)", doc)


class _VerifiedDshEventFixes20261227Tests(unittest.TestCase):
    """Regression cases for the 2026-12-27 verified dsh-event findings."""

    def test_primitive_failure_reason_is_classified_and_preserved(self):
        failure = dsh_events.classify_turn_end(
            {
                "type": "turn_end",
                "status": "error",
                "reason": "HTTP 503 service unavailable",
            }
        )
        self.assertEqual(failure.kind, dsh_events.FAILURE_CAPACITY)
        self.assertTrue(failure.retryable)
        self.assertIn("HTTP 503", failure.message)
        timeout = dsh_events.classify_turn_end(
            {
                "type": "turn_end",
                "status": "error",
                "reason": "transport timeout",
            }
        )
        self.assertTrue(timeout.retryable)
        self.assertEqual(dsh_events.turn_end_error("boom"), "boom")
        self.assertEqual(dsh_events.turn_end_error(None), "")

    def test_one_line_strips_c1_controls(self):
        self.assertEqual(dsh_events._one_line("a\u0085b"), "a b")


class _RepairDshEventFixes20261228Tests(unittest.TestCase):
    """Regression cases for the 2026-12-28 repair round (R02)."""

    def test_falsy_non_mapping_reasons_have_no_error_message(self):
        for reason in (None, False, 0, [], {}):
            with self.subTest(reason=reason):
                self.assertEqual(turn_end_error(reason), "")
        self.assertEqual(turn_end_error("boom"), "boom")

class ContradictoryTurnEndTests(unittest.TestCase):
    def test_every_explicit_failure_marker_wins(self):
        for fields in ({"status": "ok", "reason": "connection reset"},
                       {"status": "ok", "error": {"message": "failed"}},
                       {"status": False, "kind": "completed"},
                       {"status": "ok", "reason": {"kind": False}}):
            with self.subTest(fields=fields):
                self.assertTrue(turn_end_failed({"type": "turn_end", **fields}))
        for reason in (None, False, 0, [], {}):
            self.assertFalse(turn_end_failed({"type": "turn_end", "status": "ok",
                                              "reason": reason}))


class IncidentalHttpNumberTests(unittest.TestCase):
    def test_versioned_http_status_line_is_explicit_context(self):
        for status, message in (
            (503, "HTTP/1.1 503 Service Unavailable"),
            (409, "HTTP/2 409 Conflict"),
        ):
            with self.subTest(message=message):
                failure = dsh_events.classify_turn_end(
                    {"type": "turn_end", "reason": {"kind": "error", "message": message}}
                )
                self.assertEqual(failure.detail.get("status"), status)
                self.assertTrue(failure.retryable)

    def test_token_count_does_not_override_transport_code(self):
        event = {"type": "turn_end", "reason": {"kind": "error", "code": "TRANSPORT",
                 "error": {"message": "connection reset, max_tokens=401"}}}
        failure = dsh_events.classify_turn_end(event)
        self.assertEqual(failure.kind, dsh_events.FAILURE_TRANSPORT)
        self.assertTrue(failure.retryable)
        self.assertNotIn("status", failure.detail)


class RetryStatusPolicyTests(unittest.TestCase):
    def test_failure_statuses_follow_retry_schedule(self):
        from agent_common.llm_retry import RetrySchedule

        schedule = RetrySchedule()
        for status in (409, 425, 400, 401, 500, 501, 503):
            with self.subTest(status=status):
                failure = dsh_events.classify_turn_end({"type": "turn_end",
                    "reason": {"kind": "error", "error": {"message": f"HTTP {status}"}}})
                self.assertEqual(failure.retryable, schedule.status_is_retryable(status))
                if status in (409, 425):
                    self.assertEqual(failure.kind, dsh_events.FAILURE_TRANSPORT)


if __name__ == "__main__":
    unittest.main()
