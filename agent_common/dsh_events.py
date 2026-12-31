"""Parsing helpers for the ``dsh --json`` event stream.

Both GDP (``gdp.runner``) and the paper-refine adapters consume this stream.
The accepted event shapes and the success allowlist live here so one checkout
cannot quietly accept a different terminal state than the other.
"""

from __future__ import annotations

import json
from http import HTTPStatus
import re as _re
import sys as _sys
from typing import Any, Mapping, Optional

#: Turn-end statuses that mean the turn completed.  This is an allowlist: a
#: cancelled, interrupted, aborted or future non-success status is incomplete.
SUCCESS_STATUSES = frozenset(
    {"ok", "success", "succeeded", "completed", "complete", "done", "finished"}
)

#: Reason kinds that are unambiguously failures.
FAILURE_KINDS = frozenset({"error", "failed"})

_LINE_BREAK_RE = _re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def _one_line(text: Any) -> str:
    """Collapse control characters and line breaks into single spaces."""
    return _LINE_BREAK_RE.sub(" ", str(text)).strip()


def parse_event(line: Any) -> Optional[dict]:
    """The JSON object on one NDJSON line, or ``None`` for a non-event line.

    Example:
        ``parse_event(b'{"type":"status","phase":"turn_end"}')`` returns the dict.

    Counterexample:
        A JSON array or a plain text line returns ``None``; "not an event" must not
        be treated as a completed turn.
    """
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError:
            return None
    else:
        text = str(line or "")
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        event = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        # A deeply nested line makes the decoder raise RecursionError, which is
        # not a ValueError; a malformed line is still "not an event".
        return None
    return event if isinstance(event, dict) else None


def is_turn_end(event: Any) -> bool:
    """Whether ``event`` is one of the two turn-end shapes dsh has emitted.

    Example:
        Both ``{"type":"turn_end"}`` and
        ``{"type":"status","phase":"turn_end"}`` return ``True``.

    Counterexample:
        A ``text`` or ``session`` event returns ``False``; this is a turn-end
        check, not a generic JSON-event check.
    """
    if not isinstance(event, Mapping):
        return False
    phase = str(event.get("phase") or "").lower()
    return event.get("type") == "turn_end" or (
        event.get("type") == "status" and phase == "turn_end"
    )


def turn_end_failed(event: Any) -> Optional[bool]:
    """``True``/``False`` for a turn-end event, ``None`` for every other event.

    Example:
        A turn-end with ``status="error"`` or ``reason.kind="error"`` returns
        ``True``; an ``ok`` turn returns ``False``.

    Counterexample:
        A non-turn-end event returns ``None``, not ``False``; callers must handle
        the three-valued result.
    """
    if not is_turn_end(event):
        return None
    assert isinstance(event, Mapping)
    reason = event.get("reason")
    markers = [event[key] for key in ("status", "kind") if key in event]
    if isinstance(reason, Mapping):
        markers.extend(reason[key] for key in ("status", "kind") if key in reason)
    if event.get("error") or turn_end_error(reason):
        return True
    # Every present status/kind must affirm success, including explicitly
    # false or empty fields. Falsy absent reasons carry no failure evidence.
    return not markers or any(
        str(marker).lower() not in SUCCESS_STATUSES for marker in markers
    )


def line_turn_end_failed(line: Any) -> Optional[bool]:
    """``turn_end_failed`` for one raw NDJSON line.

    Example:
        ``line_turn_end_failed(b'{"type":"turn_end","status":"ok"}')`` returns
        ``False``.

    Counterexample:
        A malformed or truncated line returns ``None``; an unparsable completion
        must not become a success.
    """
    event = parse_event(line)
    if event is None:
        return None
    return turn_end_failed(event)


def turn_end_error(reason: Any) -> str:
    """Message of a dsh turn-end reason that describes an error, else ``""``.

    Example:
        ``turn_end_error({"kind":"error","error":{"message":"boom"}}) == "boom"``.

    Counterexample:
        A non-failure reason such as ``{"kind":"completed"}`` returns ``""``; the
        caller adds its own fallback text.
    """
    if reason is None:
        return ""
    if not isinstance(reason, Mapping):
        # A primitive reason on a failed turn (``{"status": "error",
        # "reason": "HTTP 503 ..."}``) is the error message; dropping it lost
        # both the diagnosis and the retry classification.  A falsy primitive
        # (``False``, ``0``, ``[]``) carries no message.
        if not reason:
            return ""
        return str(reason).strip()
    kind = str(reason.get("kind") or "").strip().lower()
    # A success kind (or no kind and no error payload) has no error message.  A
    # cancelled/aborted/interrupted reason is a failure too: turn_end_failed
    # already treats every explicit non-success kind as one.
    if not kind and not reason.get("error"):
        return ""
    if kind in SUCCESS_STATUSES and not reason.get("error"):
        return ""
    error = reason.get("error")
    if isinstance(error, Mapping):
        text = str(error.get("message") or error.get("code") or "")
    elif error:
        text = str(error)
    else:
        text = ""
    return text or str(reason.get("message") or "") or "turn ended with an error"


#: Failure classes a dsh turn reports.  The class is what a retry decision is
#: made on: "the turn failed" alone cannot distinguish a dropped connection
#: (retry now) from a rejected API key (retrying forever will not help).
FAILURE_TRANSPORT = "transport"
FAILURE_RATE_LIMIT = "rate_limit"
FAILURE_TIMEOUT = "timeout"
FAILURE_AUTH = "auth"
FAILURE_CONTEXT_WINDOW = "context_window"
FAILURE_CAPACITY = "capacity"
FAILURE_UNKNOWN = "unknown"

#: Classes for which a bounded retry is the right response.  ``unknown`` is not
#: in this set: an unclassified failure is retried only if the caller decides to,
#: and that decision is recorded rather than assumed.
RETRYABLE_FAILURES = frozenset(
    {FAILURE_TRANSPORT, FAILURE_RATE_LIMIT, FAILURE_TIMEOUT, FAILURE_CAPACITY}
)

_URL_IN_TEXT = _re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]+")
#: An HTTP status is only taken from "HTTP 5xx" / "status 429" context, or from
#: a bare canonical code.  A bare ``[45]\d\d`` matched ordinary numbers --
#: ``max_tokens=512`` became "status 512" and was persisted in the record.
_STATUS_WITH_CONTEXT = _re.compile(
    r"(?i)\b(?:http(?:/\d+(?:\.\d+)?\s+|(?:\s*error)?[\s/]*)"
    r"|status(?:\s+code)?[\s:=]*)([45]\d\d)\b"
)
_STATUS_BARE = _re.compile(r"([45]\d\d)(?:\s+(.+))?")
#: Codes that are unambiguously an HTTP status when they appear bare.
_CANONICAL_STATUS_CODES = frozenset(
    {400, 401, 402, 403, 404, 405, 408, 409, 410, 413, 415, 422, 429,
     425, 500, 501, 502, 503, 504, 505, 529}
)
_RATE_LIMIT_WORDS = ("rate limit", "rate_limit", "too many requests", "quota",
                     "resource_exhausted", "resource exhausted")
_TIMEOUT_WORDS = ("timeout", "timed out", "etimedout", "deadline_exceeded",
                  "deadline exceeded")
_AUTH_WORDS = ("unauthorized", "invalid api key", "invalid_api_key",
               "authentication", "permission denied", "forbidden")
_CONTEXT_WORDS = ("maximum context", "context length", "context_length",
                  "too many tokens", "context window")
_CAPACITY_WORDS = ("overloaded", "capacity", "service unavailable", "server error")
_TRANSPORT_WORDS = ("transport", "connection reset", "econnreset", "econnrefused",
                    "socket", "network", "broken pipe", "epipe", "tls")

#: Provider/policy error codes mapped to the shared failure classes.  The
#: retryable codes are the canonical ``llm_policy.json`` list; bare ``SERVER``
#: and ``EMPTY_RESPONSE`` have no prose keyword that would otherwise match.
_CODE_CLASSES = {
    "RATE_LIMIT": FAILURE_RATE_LIMIT,
    "QUOTA": FAILURE_RATE_LIMIT,
    "SERVER": FAILURE_CAPACITY,
    "TIMEOUT": FAILURE_TIMEOUT,
    "TRANSPORT": FAILURE_TRANSPORT,
    "EMPTY_RESPONSE": FAILURE_TRANSPORT,
    "AUTH": FAILURE_AUTH,
    "UNAUTHORIZED": FAILURE_AUTH,
    "INVALID_API_KEY": FAILURE_AUTH,
    "CONTEXT_LENGTH": FAILURE_CONTEXT_WINDOW,
    "CONTEXT_WINDOW": FAILURE_CONTEXT_WINDOW,
}


def _extract_status(text: str) -> Optional[int]:
    """The HTTP status a failure message names, or ``None``.

    A number is only a status when the message says so ("HTTP 503", "status
    429") or when it is a canonical bare code; ``max_tokens=512`` and ``line
    450`` are not statuses.
    """
    match = _STATUS_WITH_CONTEXT.search(text)
    if match:
        return int(match.group(1))
    candidate = _STATUS_BARE.fullmatch(text.strip())
    if candidate:
        code = int(candidate.group(1))
        if code in _CANONICAL_STATUS_CODES:
            phrase = candidate.group(2)
            if not phrase:
                return code
            lowered = phrase.casefold()
            # Providers also use credential-specific prose after a bare 401/403.
            if code in (401, 403) and any(
                lowered == word or lowered.startswith((word + " ", word + ":", word + " -"))
                for word in _AUTH_WORDS
            ):
                return code
            try:
                standard = HTTPStatus(code).phrase.casefold()
                if (
                    lowered == standard
                    or lowered.startswith((standard + " ", standard + ":", standard + " -"))
                    or lowered == "upstream error"
                    or lowered.startswith("upstream error:")
                ):
                    return code
            except ValueError:
                pass
    return None


class AgentFailure:
    """One classified agent-turn failure.

    ``kind`` is one of the ``FAILURE_*`` constants, ``code`` is the provider's own
    code/marker when the stream carried one, ``message`` is a self-contained
    one-line explanation, ``retryable`` says whether a bounded retry can help,
    and ``detail`` carries whatever the stream exposed (``status``, ``url``,
    ``excerpt``) so a journal reader does not need the raw JSONL.

    Example:
        ``classify_turn_end(event).kind == "transport"`` for a turn that ended
        with ``reason.code == "TRANSPORT"``; ``.retryable`` is then ``True``.

    Counterexample:
        ``retryable`` follows the canonical HTTP retry policy when a status
        is known, and the failure-class policy otherwise. An HTTP 401
        authentication failure is never retryable.
    """

    __slots__ = ("kind", "code", "message", "retryable", "detail")

    def __init__(self, kind, code, message, retryable, detail=None):
        self.kind = kind
        self.code = code
        self.message = message
        self.retryable = retryable
        self.detail = dict(detail or {})

    def one_line(self) -> str:
        """A self-contained one-line summary for a log, journal or report.

        Example:
            ``AgentFailure("transport", "TRANSPORT", "dsh: TRANSPORT: ...",
            True).one_line()`` returns
            ``"transport (TRANSPORT); retryable; dsh: TRANSPORT: ..."``.

        Counterexample:
            Do not log ``message`` alone; the class and the retry decision are the
            parts a later reader needs to judge what happened.
        """
        status = self.detail.get("status")
        parts = [self.kind]
        if self.code:
            parts.append(str(self.code))
        head = "%s (%s)" % (parts[0], ", ".join(parts[1:])) if len(parts) > 1 else parts[0]
        return "%s; %s%s; %s" % (
            head,
            "retryable" if self.retryable else "not retryable",
            ", status %s" % status if status else "",
            self.message or "no message",
        )

    def as_record(self) -> dict:
        """The failure as a JSON-safe dict for a recovery record.

        Example:
            ``failure.as_record()["kind"]`` is the class name.

        Counterexample:
            Do not store only ``kind``: the status and the excerpt are what make a
            later diagnosis possible without the original stream.
        """
        record = {
            "kind": self.kind,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        record.update(self.detail)
        return record

    def __repr__(self) -> str:
        return "AgentFailure(kind=%r, retryable=%r)" % (self.kind, self.retryable)


#: What an explicit HTTP status means for the retry decision.
_STATUS_CLASSES = {
    401: FAILURE_AUTH,
    403: FAILURE_AUTH,
    429: FAILURE_RATE_LIMIT,
    408: FAILURE_TIMEOUT,
    409: FAILURE_TRANSPORT,
    425: FAILURE_TRANSPORT,
    529: FAILURE_CAPACITY,
}


def _classify_text(text: str, status: Optional[int] = None) -> str:
    lowered = text.lower()
    if status is not None:
        if status in _STATUS_CLASSES:
            return _STATUS_CLASSES[status]
        if 500 <= status < 600:
            return FAILURE_CAPACITY
        if status in (400, 413, 422) and any(
            word in lowered for word in _CONTEXT_WORDS
        ):
            return FAILURE_CONTEXT_WINDOW
    # The text decides when no status was named.  Numbers are not consulted
    # here: a substring match on "401" classified "trace id 1401" as a
    # non-retryable auth failure.
    if any(word in lowered for word in _RATE_LIMIT_WORDS):
        return FAILURE_RATE_LIMIT
    if any(word in lowered for word in _TIMEOUT_WORDS):
        return FAILURE_TIMEOUT
    if any(word in lowered for word in _CONTEXT_WORDS):
        return FAILURE_CONTEXT_WINDOW
    if any(word in lowered for word in _AUTH_WORDS):
        return FAILURE_AUTH
    if any(word in lowered for word in _TRANSPORT_WORDS):
        return FAILURE_TRANSPORT
    if any(word in lowered for word in _CAPACITY_WORDS):
        return FAILURE_CAPACITY
    return FAILURE_UNKNOWN


def classify_turn_end(event: Any) -> Optional[AgentFailure]:
    """Classify a failing turn-end event, or ``None`` when the turn succeeded.

    The ``dsh`` stream reports a failure as ``reason.kind``/``reason.code``/
    ``reason.error.message``; the message is the only place the underlying
    transport or provider error survives, so its status code and URL are
    extracted here (the URL is redacted) instead of being thrown away.

    Example:
        An event whose reason is ``{"kind": "error", "code": "TRANSPORT",
        "error": {"message": "DeepSeek Messages transport failed"}}`` classifies as
        ``FAILURE_TRANSPORT`` with ``retryable=True``.

    Counterexample:
        A successful turn-end returns ``None``, not a failure with kind
        ``unknown``; "no failure" and "unclassified failure" must not look alike.
    """
    if not is_turn_end(event):
        return None
    if turn_end_failed(event) is not True:
        return None
    reason = event.get("reason")
    code = ""
    text = ""
    if isinstance(reason, Mapping):
        code = str(reason.get("code") or "").strip()
        error = reason.get("error")
        if isinstance(error, Mapping):
            text = str(error.get("message") or "")
            code = code or str(error.get("code") or "").strip()
        elif error:
            # ``turn_end_error`` already accepts a primitive error payload
            # (for example the transport error as a plain string); dropping it
            # here classified a retryable failure as an unknown one.
            text = str(error)
        text = text or str(reason.get("message") or "")
    elif reason:
        # ``turn_end_failed`` already treated a failing top-level primitive
        # reason as a failure; keep its text for classification and persistence.
        text = turn_end_error(reason)
    error = event.get("error")
    if isinstance(error, Mapping):
        code = code or str(error.get("code") or "").strip()
        text = text or str(error.get("message") or "")
    elif error:
        text = text or str(error)
    text = text or str(event.get("message") or "")
    status = _extract_status(text) or _extract_status(code)
    kind = _classify_text(" ".join([code, text]), status)
    if kind == FAILURE_UNKNOWN and status is None:
        kind = _CODE_CLASSES.get(code.strip().upper(), FAILURE_UNKNOWN)
    # The message is copied into journals and reports, so it must be redacted
    # before it is stored: an endpoint URL inside a transport error carries the
    # same secret the request did.  ``recovery.redact_text`` is the one text
    # redactor; it is imported lazily so a bare-file import still works.  The code
    # reaches the same records through as_record()/one_line(), so it gets the same
    # treatment; classification still uses the raw text.
    safe_text = _redact_message(text)
    safe_code = _redact_message(code)
    detail = {}
    if status is not None:
        detail["status"] = status
    url = _URL_IN_TEXT.search(text)
    if url:
        # Use the same free-text redactor as the message: the path can carry a
        # credential assignment too, which the URL-only stripper left intact.
        detail["url"] = _redact_message(url.group(0))
    if safe_text:
        detail["excerpt"] = safe_text[:400]
    return AgentFailure(
        kind,
        safe_code,
        safe_text or "the turn ended with an error and no message",
        _status_is_retryable(status) if status is not None else kind in RETRYABLE_FAILURES,
        detail,
    )


def _status_is_retryable(status: int) -> bool:
    if __package__:
        from .llm_retry import RetrySchedule
    else:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "_agent_common_llm_retry", Path(__file__).with_name("llm_retry.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        RetrySchedule = module.RetrySchedule
    return RetrySchedule().status_is_retryable(status)


def _redact_message(text: str) -> str:
    """Redact credentials from a failure message before it is persisted."""
    if not text:
        return ""
    try:
        if __package__:
            from . import recovery as _recovery
        else:
            # Bare-file import: load the sibling by path.  A plain ``import recovery`` binds
            # any unrelated module of that name on sys.path (or raises), and the fallback
            # below only strips URL userinfo/query -- ``api_key=SECRET`` was persisted.
            import importlib.util as _ilu
            import pathlib as _pl

            _spec = _ilu.spec_from_file_location(
                "_agent_common_recovery", _pl.Path(__file__).with_name("recovery.py")
            )
            _recovery = _ilu.module_from_spec(_spec)
            # ``dataclasses`` resolves a class's module through ``sys.modules``; recovery.py
            # has dataclasses, so the half-built module must be registered before it runs.
            _sys.modules.setdefault("_agent_common_recovery", _recovery)
            _spec.loader.exec_module(_recovery)
        return _one_line(_recovery.redact_text(text))
    except Exception:  # pragma: no cover - redaction must never lose the failure
        return _one_line(_redact_urls(text))


def _redact_urls(text: str) -> str:
    """Fallback redaction: drop the userinfo and query of every URL in ``text``."""
    return _URL_IN_TEXT.sub(lambda match: _redact_url(match.group(0)), text)


def _redact_url(text: str) -> str:
    """Drop the userinfo and query of a URL that appears in a failure message."""
    try:
        import urllib.parse as _parse
    except ImportError:  # pragma: no cover - stdlib always present
        return text
    try:
        parsed = _parse.urlsplit(text)
    except ValueError:
        return text
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return _parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
