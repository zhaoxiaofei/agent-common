"""Shared severity tiers, recovery records and the ``--fail-tier`` failure policy.

This module is the single source of truth for the diagnostic contract used by
``generic-debug-pipeline`` and ``paper-refine``:

* a fixed, ordered five-tier severity taxonomy (``DEBUG`` .. ``CRITICAL``);
* stable diagnostic codes rendered as ``TIER-<NAME>-<CODE>: <message>``;
* recovery records that state what failed, what recovery did, and what the
  output now contains (or omits);
* an incremental JSONL journal whose fallback keeps records when the primary
  audit destination is unavailable;
* the strict ``diagnostic_rank > configured_fail_tier_rank`` policy.  The
  highest tier (``CRITICAL``) is the default, so no diagnostic is above the
  threshold and every diagnostic follows recovery instead of terminating.

Severity describes impact, never recoverability.  Every tier has a recovery
routine; no tier is inherently unrecoverable.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if __package__:  # imported as agent_common.<module>: the normal path
    from . import redaction as _redaction
else:  # imported as a bare file, outside the package: load the sibling by path
    # A plain ``import redaction`` would bind any unrelated module of that name
    # that happens to be on sys.path, so the sibling file is loaded explicitly.
    import importlib.util as _ilu
    import pathlib as _pl

    _spec = _ilu.spec_from_file_location(
        "_agent_common_redaction", _pl.Path(__file__).with_name("redaction.py")
    )
    _redaction = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_redaction)


try:  # POSIX advisory locking; the in-process lock still covers non-POSIX hosts.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Ordered severity taxonomy
# ---------------------------------------------------------------------------

TIER_DEBUG = 0
TIER_INFO = 1
TIER_WARNING = 2
TIER_ERROR = 3
TIER_CRITICAL = 4

TIER_NAMES = {
    TIER_DEBUG: "DEBUG",
    TIER_INFO: "INFO",
    TIER_WARNING: "WARNING",
    TIER_ERROR: "ERROR",
    TIER_CRITICAL: "CRITICAL",
}
TIER_RANKS = {name: rank for rank, name in TIER_NAMES.items()}

#: The default threshold: nothing exceeds CRITICAL, so the default run is
#: ``always-continue`` and only recovery routines act on diagnostics.
DEFAULT_FAIL_TIER = TIER_CRITICAL

#: Exit status used when a diagnostic is strictly above the configured fail
#: tier.  It is distinct from usage (2), internal/unexpected (3) and SIGINT
#: (130) so an operator (and a test) can tell a deliberate threshold stop from
#: an ordinary failure.
THRESHOLD_EXIT_CODE = 6

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$")

#: Credential-looking names, normalised by lowercasing and dropping every
#: non-alphanumeric character.  The vocabulary is shared data
#: (``credential_names.json``) and the predicate lives in
#: :mod:`agent_common.redaction`, so a secret cannot be masked in one path and
#: written to a journal in another.  Generation counters (``max_tokens``,
#: ``prompt_tokens``, ...) are *not* credentials and stay readable: their
#: compact spelling is absent from the vocabulary and they match no suffix.
#: Names that are a credential in a URL but a COUNTER in a record: a payload
#: field ``{"tokens": 5}`` is usage, not a secret, and masking it made recovery
#: records unreadable.  The URL paths keep the full vocabulary (0.9.0 dropped
#: ``tokens`` everywhere, which stopped ``?tokens=SECRET`` being split out of an
#: endpoint -- the drift this module set out to remove, in the other direction).
_RECORD_COUNTER_NAMES = frozenset({"tokens"})
#: The URL/query/free-text vocabulary keeps ``tokens``: ``?tokens=SECRET`` is a credential in
#: a URL even though ``{"tokens": 5}`` is a usage counter in a record.
_CREDENTIAL_KEY_NAMES = frozenset(_redaction.CREDENTIAL_KEY_NAMES)
_RECORD_CREDENTIAL_KEY_NAMES = _CREDENTIAL_KEY_NAMES - _RECORD_COUNTER_NAMES
_CREDENTIAL_KEY_SUFFIXES = _redaction.CREDENTIAL_KEY_SUFFIXES


def _credential_key(name: Any) -> bool:
    """Whether a URL/query/free-text key looks like it carries a credential."""
    return _redaction.credential_key(
        name, names=_CREDENTIAL_KEY_NAMES, suffixes=_CREDENTIAL_KEY_SUFFIXES
    )


def _record_credential_key(name: Any) -> bool:
    """Whether a mapping key in a record looks like a credential.

    ``{"tokens": 5}`` is a usage counter, not a secret, so record keys use the reduced
    vocabulary; text and URL paths use the full one.
    """
    return _redaction.credential_key(
        name, names=_RECORD_CREDENTIAL_KEY_NAMES, suffixes=_CREDENTIAL_KEY_SUFFIXES
    )


#: The key/separator of a credential assignment in free text (``token=...``,
#: ``"api_key": "..."`` or ``Authorization: Bearer ...``).  The shared matcher
#: lives in :mod:`agent_common.redaction`; these names stay importable wrappers.
_ASSIGNMENT_KEY_RE = _redaction._ASSIGNMENT_KEY_RE
_ASSIGNMENT_VALUE_RE = _redaction._ASSIGNMENT_VALUE_RE
_AUTHORIZATION_VALUE_RE = _redaction._AUTHORIZATION_VALUE_RE
_URL_RE = _redaction._URL_RE
_BEARER_RE = _redaction._BEARER_TOKEN_RE


def _authorization_key(key: Any) -> bool:
    """Whether a key names an ``Authorization`` header (including suffixes)."""
    return _redaction._authorization_key(key)


def _redact_query_component(component: str) -> str:
    """Mask credential-named values in a query or fragment string."""
    return _redaction._redact_query_component(
        component, _credential_key, _authorization_key
    )


def _credential_query_or_fragment(text: str) -> bool:
    """Whether a scheme-less value carries a credential-named query/fragment."""
    return _redaction._credential_query_or_fragment(text, _credential_key)


def _looks_url_shaped(text: str) -> bool:
    """Whether masking userinfo on ``text`` cannot mangle ordinary prose."""
    return _redaction._looks_like_url(text, _credential_key)


def _redact_url(text: str) -> str:
    """Mask URL userinfo, path credentials and credential query/fragments."""
    return _redaction._redact_url_text(text, _credential_key, _authorization_key)


def _redact_assignment_value(value: str) -> str:
    """Mask a scalar assignment value, preserving surrounding quotes."""
    return _redaction._redact_assignment_value(value)


def _redact_assignments(text: str) -> str:
    """Mask credential assignments, including ones nested inside a value."""
    return _redaction._redact_text_assignments(
        text, _credential_key, _authorization_key
    )


def _redact_cli_flags(text: str) -> str:
    return _redaction._redact_cli_flags(text, _credential_key, _authorization_key)


def _redact_bearer(match: "re.Match[str]") -> str:
    """Mask a credential-shaped Bearer/Basic token, not ordinary prose."""
    return _redaction._redact_bearer_token(match, _credential_key)


#: Outcomes a recovery record may state.  They are deliberately distinct so a
#: reader can tell "continued unchanged" from "degraded with omissions".
OUTCOMES = (
    "recorded",      # informational diagnostic; recorded and continued
    "retried",       # a bounded attempt failed; another attempt follows
    "recovered",     # recovery succeeded and the operation continued
    "continued",     # operation continued; diagnostic noted
    "degraded",      # fallback/substitution used; output is partial
    "skipped",       # affected item was skipped; output is incomplete
    "paused",        # no progress possible; waiting for intervention
    "exhausted",     # every attempt failed; no fallback applied
    "failed",        # recovery itself failed; work is incomplete
    "terminated",    # diagnostic above the configured fail tier
)


#: Canonical run statuses.  A caller may still pass free text ("interrupted
#: (operator)" appears in real journals); the original is preserved in
#: ``status_detail`` and the machine-readable ``status`` becomes the canonical
#: family, so a reader no longer has to string-match prose to find interrupted
#: runs.
RUN_STATUSES = (
    "in_progress",
    "completed",
    "partial",
    "failed",
    "blocked",
    "interrupted",
    # A run the fail-tier threshold stopped: it did not fail on its own, but it
    # did not reach its end either. `paper-refine` records it for `--fail-tier`
    # terminations; without it here the report said "unknown", which claims the
    # reporter learned nothing.
    "terminated",
    # Finished, but not cleanly enough to call `completed`: `paper-refine`'s
    # non-certified verdict (for example `decide` with no completed round). It
    # was the operator's one signal that the run was degraded rather than
    # blocked, and it must not collapse into `unknown`.
    "degraded",
    # A fallback journal/report replaced by a later authoritative run is
    # finalized by paper-refine as ``superseded``; it is a real terminal status,
    # not an unknown one.
    "superseded",
    "start_failed",
    "unknown",
)

#: Outcomes that need no human review: the run continued on its own.
NO_REVIEW_OUTCOMES = frozenset({"recorded", "continued", "retried", "recovered"})


def normalize_status(value: Any) -> Tuple[str, str]:
    """Split a run status into ``(canonical status, free-text detail)``.

    A canonical spelling keeps an empty detail; an ``interrupted ...`` variant
    collapses to ``interrupted`` with the original text as the detail; anything
    else becomes ``unknown`` with the original text preserved.  An unrecognised
    status is *not* recorded as ``failed``: that would assert a failure nobody
    observed, and it turned a report line such as "completed with warnings" into
    "failed".

    Example:
        ``normalize_status("interrupted (operator)") ==
        ("interrupted", "interrupted (operator)")``.

    Counterexample:
        ``normalize_status("Completed")`` returns ``("completed", "")``; the
        canonical spelling is lowercase and the detail is only for a variant.
        A reader that needs "did this run succeed" must test ``== "completed"``,
        because ``unknown`` is neither a success nor a failure.
    """
    text = str(value or "").strip()
    lowered = text.lower()
    if not lowered:
        return ("unknown", "no status was recorded")
    if lowered in RUN_STATUSES:
        return (lowered, "")
    if lowered in ("in progress", "in-progress"):
        # The human spelling of the canonical id. `paper-refine` passed
        # "IN PROGRESS" to the renderer, so the live section said `unknown`
        # and `mark_interrupted` had nothing to look for.
        return ("in_progress", "")
    if lowered.startswith("interrupted"):
        return ("interrupted", text)
    # A canonical family followed by a parenthesised note -- `paper-refine`'s
    # `partial (not every configured round is complete)` -- IS that family, with
    # the note kept as the detail. Falling through to `unknown` threw away a
    # status the caller had stated precisely.
    for name in RUN_STATUSES:
        if lowered.startswith(name + " ("):
            return (name, text)
    return ("unknown", text)


def review_required(outcome: Any, code: str = "") -> bool:
    """Whether a human must review a recovery record.

    Derived from the consequence, by exclusion: a record whose outcome let the
    run continue (``recorded``/``continued``/``retried``/``recovered``) needs no
    review; every other outcome -- including one this module has never seen --
    does.  The diagnostic code is accepted for a caller that wants to add its
    own policy but is not consulted here.

    Example:
        ``review_required("degraded") is True`` and
        ``review_required("retried") is False``.

    Counterexample:
        ``review_required("recovered")`` is ``False`` but does not mean every
        check ran; a skipped check carries its own ``CHECKS_SKIPPED`` record.
    """
    _ = code
    return str(outcome or "").strip().lower() not in NO_REVIEW_OUTCOMES


def _summary_needs_review(summary: Optional[Mapping[str, Any]]) -> bool:
    """Whether a recorded run summary states that human review is required."""
    if not isinstance(summary, Mapping):
        return False
    if summary.get("review_codes"):
        return True
    outcomes = summary.get("outcomes")
    if isinstance(outcomes, Mapping):
        for outcome, count in outcomes.items():
            try:
                positive = int(count) > 0
            except (TypeError, ValueError, OverflowError):
                positive = bool(count)
            if positive and review_required(outcome):
                return True
    return False


def _records_need_review(records: Iterable[Any]) -> bool:
    """Whether any recovery record (object or journal dict) needs review."""
    for item in records or ():
        if item is None:
            continue
        if isinstance(item, Mapping):
            if item.get("human_review"):
                return True
            outcome = item.get("outcome")
            if outcome is not None and (
                review_required(outcome)
                or (str(outcome).strip().lower() == "recovered" and item.get("omissions"))
            ):
                return True
            continue
        needs = getattr(item, "needs_review", None)
        if callable(needs):
            needs = needs()
        if needs:
            return True
        outcome = getattr(item, "outcome", None)
        if outcome is not None and review_required(outcome):
            return True
    return False


def _reconcile_run_status(
    canonical_status: str,
    status_detail: str,
    needs_review: bool,
) -> Tuple[str, str]:
    """Never report a review-requiring recovery run as ``completed``.

    The caller's detail is preserved (with an explanatory suffix when the
    contradiction is resolved), so an audit reader can see both the recorded
    claim and why the canonical status was downgraded.  Clean and
    retried-only runs keep ``completed``.
    """
    if canonical_status == "completed" and needs_review:
        detail = status_detail or "recorded status was completed"
        return (
            "partial",
            "%s; recovery events require human review" % detail,
        )
    return canonical_status, status_detail


def audit_gaps(record: Any) -> List[str]:
    """The required audit fields ``record`` leaves empty, as short sentences.

    A degraded record without omissions, affected outputs or a validation line
    is not auditable: a reader cannot tell what was skipped or what was checked.
    The renderer prints these gaps, and the schema test asserts that the
    documented call path produces none.

    Example:
        A degraded record with no omissions yields
        ``["degraded result without omissions"]``.

    Counterexample:
        A ``retried`` record is not expected to name omissions: the retry is the
        outcome, and only ``recovery_action`` is required of it.
    """
    outcome = str(getattr(record, "outcome", "") or "").strip().lower()
    gaps: List[str] = []
    if outcome == "recovered" and getattr(record, "omissions", ()):
        gaps.append("recovered result with omissions")
    if outcome in {"degraded", "exhausted", "failed", "terminated"}:
        if not list(getattr(record, "omissions", ()) or ()):
            gaps.append("%s result without omissions" % outcome)
        if not list(getattr(record, "affected_outputs", ()) or ()):
            gaps.append("%s result without affected outputs" % outcome)
        if not str(getattr(record, "validation", "") or "").strip():
            gaps.append("%s result without a validation line" % outcome)
    if outcome == "skipped" and not list(getattr(record, "omissions", ()) or ()):
        gaps.append("skipped result without omissions")
    if not str(getattr(record, "recovery_action", "") or "").strip():
        gaps.append("no recovery action recorded")
    if review_required(outcome) and not getattr(record, "human_review", False):
        gaps.append("a review-required outcome is not flagged for review")
    return gaps


class RecoveryPolicyError(ValueError):
    """A diagnostic, record or fail-tier value violated the shared contract.

    Example: ``parse_fail_tier("SEVERE")`` raises this because ``SEVERE`` is
    not a tier name or a rank from 0 to 4.

    Counterexample: catching this error and substituting ``CRITICAL`` silently
    would hide a typo and change the configured policy; report a usage error.
    """


class FailTierError(RecoveryPolicyError):
    """A ``--fail-tier`` value is not a supported name or integer rank.

    Example: ``parse_fail_tier("error")`` returns rank 3.

    Counterexample: ``parse_fail_tier("5")`` raises instead of clamping to
    CRITICAL, because silently substituting another threshold is forbidden.
    """


class ThresholdExceeded(Exception):
    """A diagnostic was strictly above the configured fail tier.

    ``emit`` raises this only after the diagnostic and recovery record have
    been persisted, so a caller can perform cleanup in a ``finally`` block and
    then terminate with :data:`THRESHOLD_EXIT_CODE`.

    Example: with ``--fail-tier WARNING`` an ``ERROR`` diagnostic raises this
    exception and identifies the code, severity, threshold and operation.

    Counterexample: an ``ERROR`` diagnostic under the default ``CRITICAL``
    threshold does not raise; it must follow its recovery routine.
    """

    def __init__(self, diagnostic: "Diagnostic", threshold: int, exit_code: int = THRESHOLD_EXIT_CODE):
        self.diagnostic = diagnostic
        self.threshold = threshold
        self.exit_code = exit_code
        super().__init__(threshold_failure_message(diagnostic, threshold))

    @property
    def code(self) -> str:
        """The diagnostic code of the threshold-crossing diagnostic.

        Example: when ``Diagnostic(TIER_ERROR, "GIT_COMMIT_FAILED", ...)``
        crosses the configured fail tier, the raised exception's ``code`` is
        ``"GIT_COMMIT_FAILED"``.

        Counterexample: do not parse ``code`` from the exception message; it
        returns the original diagnostic's code unchanged so a catch block can
        branch on it without string matching.
        """
        return self.diagnostic.code

    @property
    def tier(self) -> int:
        """The integer severity rank (0..4) of the triggering diagnostic.

        Example: a ``TIER_ERROR`` diagnostic that raises this exception reports
        ``tier == 3``, matching its :data:`TIER_ERROR` rank.

        Counterexample: the configured fail threshold is stored separately as
        ``threshold``; reading ``tier`` alone does not tell whether the
        diagnostic was strictly above the policy threshold.
        """
        return self.diagnostic.tier


class ReportWriteError(OSError):
    """Neither the primary nor the fallback recovery report could be written.

    Example: ``MarkdownReport.write`` raises this when the report path and its
    fallback path are both unwritable.

    Counterexample: a successful fallback write does not raise; it returns the
    fallback path so the caller can report where the records went.
    """


# ---------------------------------------------------------------------------
# Tier and code parsing
# ---------------------------------------------------------------------------


def tier_rank(value: Any) -> int:
    """Return the integer rank (0..4) for a tier name or rank.

    Example: ``tier_rank("warning")`` and ``tier_rank(2)`` both return 2.

    Counterexample: ``tier_rank("WARN")`` raises; the documented spelling is
    ``WARNING``, and an alias would make the policy ambiguous.
    """
    if isinstance(value, bool):
        raise FailTierError("a boolean is not a severity tier: %r" % (value,))
    if isinstance(value, int):
        if value in TIER_NAMES:
            return value
        raise FailTierError("tier rank must be 0..4, got %r" % (value,))
    if isinstance(value, str):
        text = value.strip()
        # ``str.isdigit()`` is true for superscript/circled digits that ``int``
        # cannot parse, so ``--fail-tier ³`` raised a raw ValueError instead of
        # the documented FailTierError.  ``isdecimal`` is exactly the set
        # ``int`` accepts as a radix-10 spelling.
        if text.isdecimal():
            try:
                number = int(text)
            except ValueError:
                raise FailTierError("tier rank must be 0..4") from None
            if number in TIER_NAMES:
                return number
            raise FailTierError("tier rank must be 0..4, got %r" % (value,))
        name = text.upper()
        if name.startswith("TIER-"):
            name = name[len("TIER-"):]
        if name in TIER_RANKS:
            return TIER_RANKS[name]
    raise FailTierError(
        "unknown severity tier %r; use one of %s or a rank from 0 to 4"
        % (redact_text(_safe_str(value)), ", ".join(TIER_NAMES[rank] for rank in sorted(TIER_NAMES)))
    )


def tier_name(value: Any) -> str:
    """Return the canonical upper-case name for a tier name or rank.

    Example: ``tier_name(4)`` returns ``"CRITICAL"``.

    Counterexample: ``tier_name(None)`` raises; callers that permit a default
    must use :func:`parse_fail_tier`, which documents the default explicitly.
    """
    return TIER_NAMES[tier_rank(value)]


def parse_fail_tier(value: Any, *, default: int = DEFAULT_FAIL_TIER) -> int:
    """Validate a ``--fail-tier`` value and return its integer rank.

    ``None`` selects ``default`` (CRITICAL).  Names are case-insensitive and
    integer ranks 0 through 4 are accepted.  Every other value raises, so the
    CLI can print a usage error instead of substituting a different threshold.

    Example: ``parse_fail_tier("error") == 3`` and ``parse_fail_tier("0") == 0``.

    Counterexample: ``parse_fail_tier("-1")`` and ``parse_fail_tier("")``
    raise; an empty or out-of-range explicit flag is never treated as unset.
    """
    if value is None:
        return default
    if isinstance(value, str) and not value.strip():
        raise FailTierError("--fail-tier requires a tier name or a rank from 0 to 4")
    return tier_rank(value)


def fail_tier_help() -> str:
    """The one-line help text shared by every entry point's ``--fail-tier``.

    Example: ``parser.add_argument("--fail-tier", type=..., help=fail_tier_help())``.

    Counterexample: reusing this text for another option would claim a policy
    the option does not implement.
    """
    return (
        "severity threshold: diagnostics strictly above it terminate the run; "
        "at or below it recovery continues. Names (debug/info/warning/error/"
        "critical) or ranks 0-4, case-insensitive. Default: CRITICAL, which is "
        "the always-continue configuration (no diagnostic exceeds it)."
    )


def diagnostic_code(code: Any) -> str:
    """Validate and return a stable diagnostic code such as ``INPUT_UNREADABLE``.

    Example: ``diagnostic_code("GIT_COMMIT_FAILED")`` returns the same string.

    Counterexample: ``diagnostic_code("git commit failed")`` raises; a code
    must be upper-case words joined by single underscores so it is stable in
    records and greppable in logs.
    """
    if not isinstance(code, str) or not _CODE_RE.fullmatch(code):
        raise RecoveryPolicyError(
            "diagnostic code must look like UPPER_WORDS, got %r" % (code,)
        )
    return code


def format_diagnostic(tier: Any, code: Any, message: str) -> str:
    """Render the canonical ``TIER-<NAME>-<CODE>: <message>`` line.

    Example: ``format_diagnostic("error", "INPUT_UNREADABLE", "Could not read
    the input.")`` returns ``TIER-ERROR-INPUT_UNREADABLE: Could not read the
    input.``

    Counterexample: ``format_diagnostic(9, "X", "m")`` raises rather than
    inventing a severity for an unknown rank.
    """
    return "TIER-%s-%s: %s" % (
        tier_name(tier), diagnostic_code(code), redact_text(_one_line(message))
    )


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


#: A diagnostic context deeper than this is a malformed/hostile value, not
#: useful audit detail; keep the incident path bounded instead of recursing
#: until Python raises RecursionError.
_MAX_REDACT_DEPTH = 64


def _safe_repr(value: Any) -> str:
    """``repr(value)`` for diagnostic redaction, never raising on hostile objects."""
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 - hostile __repr__ must not abort records
        return "<unprintable>"


def _safe_str(value: Any) -> str:
    """``str(value)`` for diagnostic redaction, never raising on hostile objects."""
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - hostile __str__ must not abort records
        return "<unprintable>"


def _redacted_key_text(key: Any) -> str:
    """A mapping key as text for the credential predicate.

    A bytes key is decoded rather than ``str()``-ed: ``str(b"api_key")`` is
    ``"b'api_key'"``, whose compact spelling does not match the vocabulary.
    """
    if isinstance(key, (bytes, bytearray)):
        return bytes(key).decode("utf-8", "replace")
    return _safe_str(key)


def _is_counter_value(value: Any) -> bool:
    """Whether a value is the usage-counter shape the ``tokens`` exception covers."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, (list, tuple)):
        return all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        )
    return False


def _record_key_is_credential(key: Any, value: Any) -> bool:
    """Whether this mapping entry must be masked, including the counter exception.

    ``_record_credential_key`` subtracts ``tokens`` for every record mapping to keep
    ``{"tokens": 5}`` readable.  That exception is about the counter *value*: a string
    or list token under the same key is a real credential and stays masked.
    """
    text = _redacted_key_text(key)
    if _record_credential_key(text) or _authorization_key(text):
        return True
    compacted = "".join(
        character for character in text.lower() if character.isalnum()
    )
    if compacted in _RECORD_COUNTER_NAMES:
        return not _is_counter_value(value)
    return False


def _redacted_mapping_key(key: Any) -> Any:
    """A mapping key with credential-bearing text masked (type preserved)."""
    if isinstance(key, str):
        return redact_text(_redact_url(key))
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = repr(raw)
        redacted = redact_text(_redact_url(text))
        if redacted == text:
            return key
        encoded = redacted.encode("utf-8", "replace")
        return bytearray(encoded) if isinstance(key, bytearray) else encoded
    text = _safe_str(key)
    redacted = redact_text(_redact_url(text))
    if redacted != text or text == "<unprintable>":
        return redacted
    return key


def _deduplicated_mapping_key(key: Any, result: Mapping[str, Any]) -> Any:
    """Make ``key`` unique in ``result`` without dropping an earlier value."""
    if key not in result:
        return key
    if isinstance(key, (bytes, bytearray)):
        text = bytes(key).decode("utf-8", "replace")
        is_bytes = True
        as_bytearray = isinstance(key, bytearray)
    else:
        text = _safe_str(key)
        is_bytes = False
        as_bytearray = False
    suffix = 2
    while True:
        candidate_text = "%s (%d)" % (text, suffix)
        if is_bytes:
            encoded = candidate_text.encode("utf-8", "replace")
            candidate = bytearray(encoded) if as_bytearray else encoded
        else:
            candidate = candidate_text
        if candidate not in result:
            return candidate
        suffix += 1


def _is_header_name(value: Any) -> bool:
    """Whether a header-pair name element names a credential header."""
    if not isinstance(value, (str, bytes, bytearray)):
        return False
    return _credential_key(value) or _authorization_key(value)


def redact_value(
    value: Any, _seen: Optional[set] = None, _depth: int = 0
) -> Any:
    """Return a copy of ``value`` with credential-looking fields masked.

    Example: ``redact_value({"api_key": "sk-1"})`` returns
    ``{"api_key": "<redacted>"}``.

    Counterexample: a generation counter such as ``max_tokens`` is not a
    credential and stays readable, including ``{"tokens": 5}``; a credential-bearing
    URL under an ordinary key (``endpoint``) is still reduced to its
    credential-free shell.
    """
    if _depth > _MAX_REDACT_DEPTH:
        return "<truncated>"
    if isinstance(value, Mapping):
        seen = _seen if _seen is not None else set()
        marker = id(value)
        if marker in seen:
            return "<cycle>"
        seen.add(marker)
        try:
            entries = list(value.items())
            header_name = None
            has_value = False
            for key, item in entries:
                lowered = _redacted_key_text(key).strip().lower()
                if lowered == "name":
                    header_name = item
                elif lowered == "value":
                    has_value = True
            header_secret = (
                has_value
                and header_name is not None
                and _is_header_name(header_name)
            )
            result = {}
            for key, item in entries:
                redacted_key = _deduplicated_mapping_key(
                    _redacted_mapping_key(key), result
                )
                if header_secret and _redacted_key_text(key).strip().lower() == "value":
                    result[redacted_key] = "<redacted>"
                elif _record_key_is_credential(key, item):
                    result[redacted_key] = "<redacted>"
                else:
                    result[redacted_key] = redact_value(item, seen, _depth + 1)
            return result
        finally:
            seen.discard(marker)
    if isinstance(value, (list, tuple, set, frozenset)):
        seen = _seen if _seen is not None else set()
        marker = id(value)
        if marker in seen:
            return "<cycle>"
        seen.add(marker)
        try:
            if (
                isinstance(value, (list, tuple))
                and len(value) == 2
                and _is_header_name(value[0])
            ):
                return [
                    redact_value(value[0], seen, _depth + 1),
                    "<redacted>",
                ]
            return [redact_value(item, seen, _depth + 1) for item in value]
        finally:
            seen.discard(marker)
    if isinstance(value, str):
        # A free-text credential assignment (``token=...``,
        # ``Authorization: Bearer ...``) is exactly as sensitive as a
        # credential-named mapping key, so the structured path runs the same
        # scanner as the prose path.
        return redact_text(_redact_url(value))
    if isinstance(value, (bytes, bytearray)):
        # ``_json_safe`` would ``repr()`` the bytes and write the secret to the durable
        # journal.  Scan the decoded text, but return the original object unchanged when
        # there is nothing to mask so binary context is not altered.
        raw = bytes(value)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = repr(raw)
        redacted = redact_text(_redact_url(text))
        if redacted == text:
            return value
        encoded = redacted.encode("utf-8", "replace")
        return bytearray(encoded) if isinstance(value, bytearray) else encoded
    if isinstance(value, Path):
        # ``_json_safe`` stringifies a Path later; redact the string form here
        # so a credential-looking path value cannot bypass the scanner.
        return redact_text(_redact_url(str(value)))
    # ``_json_safe`` will render an unknown object with repr() (or str() for
    # some shapes); scan both forms here so an exception/custom object carrying
    # a credential cannot reach the journal verbatim.  Harmless objects keep
    # their original type.
    rendered_repr = _one_line(_safe_repr(value))
    redacted_repr = redact_text(_redact_url(rendered_repr))
    if redacted_repr != rendered_repr:
        return redacted_repr
    rendered_str = _safe_str(value)
    if rendered_str != rendered_repr:
        redacted_str = redact_text(_redact_url(rendered_str))
        if redacted_str != rendered_str:
            return redacted_str
    if rendered_repr == "<unprintable>":
        # A hostile object whose repr/str raised cannot be rendered safely;
        # return the redacted placeholder instead of propagating the exception.
        return redacted_repr
    return value


_LINE_BREAK_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_JSON_LINE_SEPARATOR_RE = re.compile(r"[\x7f-\x9f\u2028\u2029]")
_BACKTICK_RUN_RE = re.compile(r"`+")


def _one_line(text: Any) -> str:
    """Collapse control characters and line breaks into single spaces."""
    return _LINE_BREAK_RE.sub(" ", str(text)).strip()


def _inline_code(text: Any) -> str:
    """Render ``text`` as a CommonMark code span that cannot close early.

    Example: ``_inline_code("a`b")`` uses a two-backtick fence because the
    value contains a one-backtick run.

    Counterexample: ``_inline_code("plain")`` uses the usual single fence.
    """
    value = str(text)
    longest = max(
        (len(run.group(0)) for run in _BACKTICK_RUN_RE.finditer(value)),
        default=0,
    )
    fence = "`" * (longest + 1)
    # A fence abutting a value that starts/ends with a backtick would be read
    # as one longer run; one padding space keeps the fence separate (CommonMark
    # strips the single padding space again inside the code span).
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    return "%s%s%s%s%s" % (fence, pad, value, pad, fence)


def redact_text(text: str) -> str:
    """Mask credentials in a free-text diagnostic message.

    URL userinfo, credential-named query values, ``Bearer``/``Basic`` tokens,
    JSON/quoted assignments and plural or spaced credential names are masked.
    Percent-encoded assignments are decoded (bounded, fail-closed) with the
    same shared scanner the endpoint redactor uses.  Ordinary prose ("the token
    expired") and generation counters such as ``max_tokens=512`` are left alone.

    Example: ``redact_text("token=abc123 failed")`` returns
    ``"token=<redacted> failed"``.

    Counterexample: prose such as "the token expired" is unchanged; there is
    no assignment value to mask.
    """
    return _redaction._redact_value_text(
        str(text), _credential_key, _authorization_key
    )


# ---------------------------------------------------------------------------
# Diagnostic and recovery records
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Diagnostic:
    """One application diagnostic: tier, stable code, operation and message.

    Example: ``Diagnostic(TIER_ERROR, "INPUT_UNREADABLE", "find-bugs",
    "Could not read the requested input.").formatted`` renders the canonical
    line.

    Counterexample: a message that contains a credential must be redacted
    before it reaches this object; the object records context safely but does
    not guess at arbitrary prose.
    """

    tier: int
    code: str
    operation: str
    message: str
    context: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        rank = tier_rank(self.tier)
        object.__setattr__(self, "tier", rank)
        object.__setattr__(self, "code", diagnostic_code(self.code))
        if not isinstance(self.operation, str) or not self.operation.strip():
            raise RecoveryPolicyError("a diagnostic needs an affected operation")
        if not isinstance(self.message, str) or not self.message.strip():
            raise RecoveryPolicyError("a diagnostic needs a message")
        # Agent/prose text can contain line breaks or terminal controls; a
        # diagnostic line and a commit-message bullet must stay one printable
        # line so embedded text cannot forge another diagnostic or section.
        object.__setattr__(
            self, "operation", redact_text(_one_line(self.operation))
        )
        object.__setattr__(self, "message", _one_line(self.message))

    def __repr__(self) -> str:
        """The repr keeps message/context credential-free like the other forms."""
        return (
            "Diagnostic(tier=%r, code=%r, operation=%r, message=%r, context=%r)"
            % (
                self.tier,
                self.code,
                self.operation,
                redact_text(self.message),
                self.record_context(),
            )
        )

    @property
    def rank(self) -> int:
        """The numeric rank of this diagnostic's severity.

        Example: a ``CRITICAL`` diagnostic has ``rank == 4``.

        Counterexample: comparing a diagnostic to a tier *name* directly is not
        supported; compare ``rank`` with ``parse_fail_tier(...)``.
        """
        return self.tier

    @property
    def tier_name(self) -> str:
        """The canonical name of this diagnostic's tier.

        Example: ``Diagnostic(TIER_WARNING, ...).tier_name`` is ``"WARNING"``.

        Counterexample: rendering the rank instead of the name in a user-facing
        line would break the documented ``TIER-<NAME>-<CODE>`` format.
        """
        return TIER_NAMES[self.tier]

    @property
    def formatted(self) -> str:
        """The canonical ``TIER-<NAME>-<CODE>: <message>`` diagnostic line.

        Example: ``Diagnostic(3, "GIT_COMMIT_FAILED", "commit", "x").formatted``
        starts with ``TIER-ERROR-GIT_COMMIT_FAILED:``.

        Counterexample: writing only the message loses the tier and code a
        human reviewer needs to look up the recovery routine.
        """
        return format_diagnostic(self.tier, self.code, redact_text(self.message))

    def record_context(self) -> Dict[str, Any]:
        """The redacted context persisted with this diagnostic.

        Example: ``Diagnostic(..., context={"path": "a", "token": "t"})
        .record_context()`` masks only ``token``.

        Counterexample: the live credential-bearing mapping itself is never
        returned; callers cannot accidentally persist it.
        """
        return redact_value(dict(self.context or {}))


@dataclasses.dataclass
class RecoveryRecord:
    """The auditable account of one diagnostic and its recovery attempt.

    Every field the project policy requires is present.  ``output_effects`` is
    prose (or a list joined by semicolons) explaining what the output now
    contains, omits, substituted or leaves unresolved.

    Example: a record for ``AGENT_FAILED`` states ``attempt=2/2``,
    ``outcome="degraded"`` and ``omissions=["stage verify_fixes did not run"]``.

    Counterexample: a record whose outcome is ``recovered`` must not also
    carry an omission; honest reporting requires ``degraded`` instead.
    """

    run_id: str
    event_id: str
    timestamp: str
    sequence: int
    code: str
    tier: int
    operation: str
    failure: str
    recovery_action: str
    attempt: int = 1
    max_attempts: int = 1
    outcome: str = "recorded"
    fallback: str = ""
    omissions: Sequence[str] = dataclasses.field(default_factory=list)
    substitutions: Sequence[str] = dataclasses.field(default_factory=list)
    affected_outputs: Sequence[str] = dataclasses.field(default_factory=list)
    validation: str = ""
    remaining_uncertainty: str = ""
    human_review: bool = False
    output_effects: str = ""
    context: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tier = tier_rank(self.tier)
        diagnostic_code(self.code)
        for name in ("run_id", "event_id", "timestamp"):
            setattr(
                self,
                name,
                redact_text(_one_line(getattr(self, name) or "")),
            )
        if self.outcome not in OUTCOMES:
            raise RecoveryPolicyError(
                "unknown recovery outcome %r; expected one of %s"
                % (self.outcome, ", ".join(OUTCOMES))
            )
        if self.attempt < 1 or self.max_attempts < 1:
            raise RecoveryPolicyError("recovery attempt counts must be >= 1")
        if self.attempt > self.max_attempts:
            raise RecoveryPolicyError("recovery attempt cannot exceed max_attempts")
        for name in ("omissions", "substitutions", "affected_outputs"):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, [_one_line(value)] if value else [])
            else:
                setattr(self, name, [_one_line(item) for item in (value or ())])
        if self.outcome == "recovered" and self.omissions:
            self.outcome = "degraded"
            self.human_review = True
        # ``operation`` reaches to_dict(), to_markdown() and the threshold-stop
        # message, so it is redacted like every other free-text field.  The old
        # ``_one_line``-only treatment persisted ``POST https://u:pw@...``
        # verbatim in the durable journal.
        self.operation = redact_text(_one_line(self.operation))
        for name in (
            "failure",
            "recovery_action",
            "fallback",
            "validation",
            "remaining_uncertainty",
            "output_effects",
        ):
            setattr(
                self,
                name,
                redact_text(_one_line(getattr(self, name) or "")),
            )
        for name in ("omissions", "substitutions", "affected_outputs"):
            setattr(
                self,
                name,
                [redact_text(item) for item in (getattr(self, name) or ())],
            )
        self.context = redact_value(dict(self.context or {}))

    @property
    def tier_name(self) -> str:
        """The canonical severity name for this record.

        Example: a record at rank 3 reports ``tier_name == "ERROR"``.

        Counterexample: a reader must not infer recovery success from the tier;
        only ``outcome`` states what happened.
        """
        return TIER_NAMES[self.tier]

    @property
    def needs_review(self) -> bool:
        """Whether this record requires a human to review the result.

        Example: an ``exhausted`` record always needs review.

        Counterexample: a successful, fully validated retry under the same
        tier does not automatically need review.
        """
        return bool(self.human_review or self.outcome in ("exhausted", "failed", "paused", "terminated", "degraded", "skipped"))

    def to_dict(self) -> Dict[str, Any]:
        """The JSON-ready record, including the canonical formatted line.

        Example: ``json.dumps(record.to_dict())`` is stable enough to diff
        across runs.

        Counterexample: returning the dataclass itself would leak tuples and
        make an incremental journal non-JSON-serializable.
        """
        payload = {
            "run_id": self.run_id,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "sequence": self.sequence,
            "code": self.code,
            "tier": self.tier,
            "tier_name": self.tier_name,
            "operation": self.operation,
            "failure": self.failure,
            "recovery_action": self.recovery_action,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "outcome": self.outcome,
            "fallback": self.fallback,
            "omissions": list(self.omissions),
            "substitutions": list(self.substitutions),
            "affected_outputs": list(self.affected_outputs),
            "validation": self.validation,
            "remaining_uncertainty": self.remaining_uncertainty,
            "human_review": bool(self.human_review),
            "output_effects": self.output_effects,
            # ``context`` is caller-supplied and may hold a set/Path that
            # ``json.dumps`` rejects; to_dict promises JSON-ready output.
            "context": _json_safe(dict(self.context)),
        }
        payload["formatted"] = format_diagnostic(
            self.tier, self.code, self.failure or self.operation
        )
        return payload

    def to_markdown(self, *, index: int = 1) -> str:
        """One markdown bullet block describing this recovery event.

        Example: ``record.to_markdown(index=1)`` starts with
        ``1. **TIER-ERROR-...**`` and continues with the consequences.

        Counterexample: do not render only ``recovery_action``; the omitted
        work and affected outputs are what a reviewer needs.
        """
        lines = [
            "%d. **%s** — `%s` (operation: %s; attempt %d/%d; outcome: `%s`)"
            % (
                index,
                format_diagnostic(self.tier, self.code, self.operation),
                self.timestamp,
                self.operation,
                self.attempt,
                self.max_attempts,
                self.outcome,
            ),
            "   - Failed: %s" % (self.failure or "(not recorded)"),
            "   - Recovery: %s" % (self.recovery_action or "(not recorded)"),
        ]
        if self.fallback:
            lines.append("   - Fallback: %s" % self.fallback)
        if self.substitutions:
            lines.append("   - Substitutions: %s" % "; ".join(self.substitutions))
        if self.omissions:
            lines.append("   - Omissions / skipped work: %s" % "; ".join(self.omissions))
        if self.affected_outputs:
            lines.append("   - Affected outputs: %s" % ", ".join(self.affected_outputs))
        lines.append("   - Effect on outputs: %s" % (self.output_effects or "(not recorded)"))
        lines.append("   - Validation performed: %s" % (self.validation or "none recorded"))
        lines.append(
            "   - Remaining uncertainty: %s"
            % (self.remaining_uncertainty or "none recorded")
        )
        lines.append(
            "   - Human review: %s" % ("required" if self.needs_review else "not required")
        )
        return "\n".join(lines)


def _timestamp(clock: Optional[Callable[[], _dt.datetime]] = None) -> str:
    now = clock() if clock else _dt.datetime.now(_dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=_dt.timezone.utc)
    return now.astimezone(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def new_run_id(prefix: str = "run") -> str:
    """A sortable, collision-resistant run identifier.

    Example: ``new_run_id("gdp")`` returns something like
    ``gdp-20261127T030000Z-1a2b3c4d``.

    Counterexample: using a bare timestamp lets two runs in the same second
    share a journal directory and overwrite each other's records.
    """
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "%s-%s-%s" % (prefix, stamp, uuid.uuid4().hex[:8])


def _safe_identity_token(value: Any, prefix: str) -> str:
    """A redaction-stable, collision-resistant identifier for one raw value.

    Ordinary identifiers (run ids such as ``r1``, event ids such as
    ``r1-0001``) are returned unchanged.  A value whose redaction would alter
    it (a credential-bearing run id) is represented by a hash suffix so the
    persistent id cannot collide with another raw value after redaction.
    """
    raw = _one_line(value)
    safe = redact_text(_redact_url(raw)) or prefix
    if safe == raw:
        return safe
    digest = hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:12]
    return "%s-h%s" % (prefix, digest)


def _single_path_component(value: Any, what: str) -> str:
    """Reject a run id/filename that would escape its journal directory."""
    text = str(value or "")
    if (
        not text
        or text in (".", "..")
        or "\x00" in text
        or os.path.isabs(text)
        or os.sep in text
        or (os.altsep is not None and os.altsep in text)
    ):
        safe_value = redact_text(_one_line(value))
        raise RecoveryPolicyError(
            "%s must be a single path component, got %r"
            % (what, safe_value)
        )
    return text


# ---------------------------------------------------------------------------
# Incremental journal
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary sibling and ``os.replace``.

    Example: a reader never observes a half-written recovery report.

    Counterexample: it creates missing parent directories, so a caller that
    must not create a directory (a mistyped output root) has to check the
    parent itself first; ``MarkdownReport`` does exactly that.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".%s.tmp-%s" % (path.name, uuid.uuid4().hex[:8]))
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write raw ``data`` to ``path`` atomically (used to preserve evidence)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".%s.tmp-%s" % (path.name, uuid.uuid4().hex[:8]))
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def record_sequence(item: Any) -> int:
    """Return a record's numeric sequence, tolerating a malformed journal line.

    Example: ``record_sequence({"sequence": 3})`` returns ``3``.

    Counterexample: a hand-edited ``{"sequence": "x"}`` or a JSON float that
    parses to infinity (``1e400``) returns ``0`` rather than crashing the
    recovery report or the commit-message renderer.
    """
    try:
        return int(item.get("sequence") or 0) if isinstance(item, Mapping) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _json_safe(value: Any, _seen: Optional[set] = None, _depth: int = 0) -> Any:
    """Convert an arbitrary value to something ``json.dumps`` can serialize.

    A diagnostic context may carry a ``Path``, a set or a caller object.  The
    journal promises a failed write never raises, and a raw ``TypeError`` from
    ``json.dumps`` violated that promise; non-JSON values are converted instead
    of aborting the incident path.  A deeply nested (or hostile) value is
    truncated at the redaction depth bound: unbounded recursion raised
    ``RecursionError``, which neither the journal's fallback nor its caller
    expects.
    """
    if _depth > _MAX_REDACT_DEPTH:
        return "<truncated>"
    if value is None or isinstance(value, (int, bool)):
        return value
    if isinstance(value, str):
        return redact_text(_redact_url(value))
    if isinstance(value, float):
        # The journal is JSONL; bare NaN/Infinity is not valid JSON even
        # though Python's own loader accepts it.  Keep the value visible as
        # text instead of silently writing an invalid line.
        return value if math.isfinite(value) else str(value)
    seen = _seen if _seen is not None else set()
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            return "<cycle>"
        seen.add(marker)
        try:
            return {
                redact_text(_redact_url(_safe_str(key))): _json_safe(
                    item, seen, _depth + 1
                )
                for key, item in value.items()
            }
        finally:
            seen.discard(marker)
    if isinstance(value, (list, tuple, set, frozenset)):
        marker = id(value)
        if marker in seen:
            return "<cycle>"
        seen.add(marker)
        try:
            return [_json_safe(item, seen, _depth + 1) for item in value]
        finally:
            seen.discard(marker)
    if isinstance(value, Path):
        return redact_text(_redact_url(str(value)))
    return redact_text(_redact_url(_one_line(_safe_repr(value))))


def _open_journal_lock(path: Path):
    """Create/open a regular lock leaf without following directory symlinks."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise OSError("safe journal lock open is unavailable")
    path = Path(os.path.abspath(path))
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(path.anchor, directory_flags)
    try:
        for component in path.parent.parts[1:]:
            try:
                child_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(component, dir_fd=directory_fd)
                except FileExistsError:
                    pass
                child_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        lock_fd = os.open(
            path.name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600, dir_fd=directory_fd,
        )
        try:
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                raise OSError("journal lock is not a regular file")
            return os.fdopen(lock_fd, "a+", encoding="utf-8")
        except BaseException:
            os.close(lock_fd)
            raise
    finally:
        os.close(directory_fd)


class RecoveryJournal:
    """Append-only JSONL recovery journal with a documented local fallback.

    The journal writes each event immediately and fsyncs it, so an interrupted
    run keeps everything recorded before the interruption.  ``run.json``
    records ``status = "in_progress"`` until :meth:`finalize` writes the final
    status.  If the primary directory cannot be written, the event is appended
    to the fallback directory and retained in memory for a later flush.

    Example: ``journal = RecoveryJournal(run_dir / "recovery", run_id);
    journal.start(); ...; journal.finalize("completed")``.

    Counterexample: constructing a journal does not create directories and a
    failed write does not raise; callers inspect ``audit_errors`` or call
    :meth:`drain_alerts` so the audit failure has its own recovery.
    """

    def __init__(
        self,
        directory: Any,
        run_id: str,
        *,
        fallback_directory: Any = None,
        filename: str = "recovery.jsonl",
        clock: Optional[Callable[[], _dt.datetime]] = None,
    ) -> None:
        self.directory = Path(directory)
        self.run_id = _single_path_component(run_id, "run_id")
        # Persisted manifests/filenames must stay credential-free even when a
        # caller puts a credential-shaped string into the run id.
        self._safe_run_id = redact_text(_one_line(self.run_id)) or "run"
        self._run_token = _safe_identity_token(self.run_id, "run")
        self.filename = _single_path_component(filename, "filename")
        if (
            self.filename == "run.json"
            or re.fullmatch(r"run\.superseded(?:-\d+)?\.json", self.filename)
            or self.filename.endswith(".lock")
        ):
            raise RecoveryPolicyError("filename collides with reserved journal files")
        self.fallback_directory = (
            Path(fallback_directory) if fallback_directory is not None else None
        )
        self.clock = clock
        self.events_path = self.directory / self.filename
        self.run_path = self.directory / "run.json"
        self._lock = threading.RLock()
        self._file_lock_depth = 0
        self._sequence = 0
        self._sequence_seeded = False
        self._event_ids: set = set()
        self._started_at: Optional[str] = None
        self.metadata: Dict[str, Any] = {}
        self.status = "not_started"
        self.audit_errors: List[Dict[str, Any]] = []
        self.pending: List[Dict[str, Any]] = []
        self._warned = False

    def _owns_record(self, record: Mapping[str, Any]) -> bool:
        token = record.get("run_identity")
        if token:
            return token == self._run_token
        run_id = record.get("run_id")
        if run_id == self._safe_run_id == self._run_token:
            return True
        # Older redacted or unattributed events can still carry a stable
        # generated event identity. Never infer ownership from a masked id.
        return run_id in (None, "", self._safe_run_id) and bool(re.fullmatch(
            re.escape(self._run_token) + r"-\d+",
            str(record.get("event_id") or ""),
        ))

    def _owns_manifest(self, manifest: Mapping[str, Any]) -> bool:
        token = manifest.get("run_identity")
        if token:
            return token == self._run_token
        if manifest.get("run_id") != self._safe_run_id:
            return False
        return self._safe_run_id == self._run_token or bool(
            self._started_at and manifest.get("started_at") == self._started_at
        )

    @staticmethod
    def _manifest_identity(manifest: Mapping[str, Any]) -> List[Any]:
        return [
            manifest.get("run_identity") or manifest.get("run_id"),
            manifest.get("started_at"),
        ]

    def _can_restore_primary(self, current: Mapping[str, Any]) -> bool:
        if self.fallback_directory is None:
            return False
        try:
            fallback = json.loads(self._fallback_manifest_path().read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return False
        return (
            isinstance(fallback, Mapping)
            and self._owns_manifest(fallback)
            and fallback.get("status") == "start_failed"
            and fallback.get("primary_predecessor") == self._manifest_identity(current)
        )

    def _fallback_events_path(self) -> Path:
        """The per-run fallback journal, scoped so runs cannot mix records."""
        return self.fallback_directory / ("%s-%s" % (
            self._run_token, self.filename
        ))

    def _fallback_manifest_path(self) -> Path:
        return self.fallback_directory / ("%s-run.json" % self._run_token)

    @contextlib.contextmanager
    def _journal_write_lock(self):
        """Hold the process lock and a sibling-file ``flock`` across processes.

        Nested acquisitions on the same journal reuse the outer flock (a second
        ``flock`` on another fd in the same process would block); when the
        primary directory cannot hold a lock file, the fallback directory's
        lock file serialises shared-fallback writers.
        """
        with self._lock:
            if self._file_lock_depth > 0:
                self._file_lock_depth += 1
                try:
                    yield
                finally:
                    self._file_lock_depth -= 1
                return
            handle = None
            if fcntl is not None:
                # All journal filenames in this directory share run.json.
                lock_path = self.run_path.with_name(self.run_path.name + ".lock")
                try:
                    handle = _open_journal_lock(lock_path)
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                except OSError:
                    if handle is not None:
                        try:
                            handle.close()
                        except OSError:
                            handle = None
                        handle = None
                    if self.fallback_directory is not None:
                        try:
                            # Fallback writers can also share a manifest.
                            lock_path = self.fallback_directory / "run.json.lock"
                            handle = _open_journal_lock(lock_path)
                            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                        except OSError:
                            if handle is not None:
                                try:
                                    handle.close()
                                except OSError:
                                    pass
                            handle = None
            self._file_lock_depth += 1
            try:
                yield
            finally:
                self._file_lock_depth -= 1
                if handle is not None:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    finally:
                        handle.close()

    def start(self, metadata: Optional[Mapping[str, Any]] = None) -> bool:
        """Create the journal directory and write the in-progress manifest.

        Example: ``start({"command": "find-bugs"})`` writes ``run.json`` with
        ``status: "in_progress"``.

        Counterexample: if the directory cannot be created this returns
        ``False`` and records an audit error; it does not raise and does not
        pretend the journal was started.
        """
        self.metadata = redact_value(dict(metadata or {}))
        started_at = _timestamp(self.clock)
        self._started_at = started_at
        manifest = {
            "run_id": self._safe_run_id,
            "run_identity": self._run_token,
            "status": "in_progress",
            "started_at": started_at,
            "finished_at": None,
            "metadata": self.metadata,
            "events_file": redact_text(str(self.events_path)),
            "fallback_directory": (
                redact_text(str(self.fallback_directory))
                if self.fallback_directory
                else None
            ),
        }
        def _next_superseded_path() -> Path:
            superseded_path = self.directory / "run.superseded.json"
            suffix = 2
            while superseded_path.exists():
                # A reused journal directory can supersede several runs; a
                # single fixed filename lost every manifest but the latest.
                superseded_path = (
                    self.directory / ("run.superseded-%d.json" % suffix)
                )
                suffix += 1
            return superseded_path

        predecessor = None
        try:
            with self._journal_write_lock():
                self.directory.mkdir(parents=True, exist_ok=True)
                # A previous start that never finalized leaves run.json saying
                # "in_progress" for ever: a status reader then cannot tell a live
                # run from a crashed one.  Preserve that manifest and record the
                # interruption rather than silently overwriting the evidence.
                raw_previous: Optional[bytes] = None
                previous: Any = None
                try:
                    raw_previous = self.run_path.read_bytes()
                except FileNotFoundError:
                    raw_previous = None
                except OSError:
                    raw_previous = None
                if raw_previous is not None:
                    try:
                        previous = json.loads(raw_previous.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError, RecursionError):
                        previous = None
                if isinstance(previous, dict):
                    predecessor = self._manifest_identity(previous)
                    previous_status = previous.get("status")
                    canonical, detail = normalize_status(previous_status)
                    if previous_status in (None, "") or canonical == "in_progress":
                        superseded_status = "interrupted"
                        superseded_detail = "interrupted (superseded by a new start)"
                    else:
                        superseded_status = (
                            canonical if canonical != "unknown" else str(previous_status)
                        )
                        if canonical == "interrupted":
                            superseded_detail = (
                                detail or "interrupted (superseded by a new start)"
                            )
                        else:
                            superseded_detail = (
                                "%s (superseded by a new start)"
                                % (detail or previous_status)
                            )
                    if previous.get("status_detail"):
                        superseded_detail = "%s (superseded by a new start)" % previous["status_detail"]
                    superseded = dict(previous)
                    superseded.update(
                        {
                            "run_id": redact_text(
                                str(previous.get("run_id") or self._safe_run_id)
                            ),
                            "status": superseded_status,
                            "status_detail": superseded_detail,
                            "started_at": previous.get("started_at"),
                            "finished_at": previous.get("finished_at") or (
                                started_at if superseded_status == "interrupted" else None
                            ),
                            "metadata": previous.get("metadata"),
                        }
                    )
                    superseded_path = _next_superseded_path()
                    _atomic_write_text(
                        superseded_path,
                        json.dumps(
                            _json_safe(superseded),
                            indent=2,
                            sort_keys=True,
                            allow_nan=False,
                        ),
                    )
                elif raw_previous is not None:
                    # A crash-truncated or non-object manifest is still audit
                    # evidence: preserve its exact bytes before overwriting and
                    # record the interruption warning.
                    superseded_path = _next_superseded_path()
                    _atomic_write_bytes(superseded_path, raw_previous)
                    self._record_audit_error(
                        "JOURNAL_MANIFEST_SUPERSEDED",
                        ValueError(
                            "previous run manifest %s was not a JSON object; "
                            "preserved as %s"
                            % (self.run_path, superseded_path)
                        ),
                    )
                _atomic_write_text(
                    self.run_path,
                    json.dumps(
                        _json_safe(manifest), indent=2, sort_keys=True, allow_nan=False
                    ),
                )
                self.status = "in_progress"
                return True
        except (OSError, TypeError, ValueError) as exc:
            self._record_audit_error("JOURNAL_START_FAILED", exc)
            # The in-progress manifest above is only the intended state; a
            # failed start must not report a live run to a status reader,
            # neither in memory nor in the fallback copy it writes below.
            self.status = "start_failed"
            manifest["status"] = self.status
            if predecessor is not None:
                manifest["primary_predecessor"] = predecessor
            self._fallback_manifest(manifest)
            return False

    def _seed_sequence(self, *, refresh: bool = False) -> None:
        """Start numbering after the records an earlier process already wrote.

        ``refresh=True`` re-reads the file under the cross-process lock before
        allocating, so two processes appending to one journal never allocate
        the same event id.
        """
        if self._sequence_seeded and not refresh:
            return
        self._sequence_seeded = True
        highest = 0
        known = set()
        paths = [self.events_path]
        if self.fallback_directory is not None:
            paths.append(self._fallback_events_path())
        for path in paths:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.split("\n"):
                try:
                    entry = json.loads(line)
                except (ValueError, RecursionError):
                    # A deeply nested line is malformed journal input, not a
                    # reason to crash the reader; the documented contract is
                    # to skip such lines.
                    continue
                if not isinstance(entry, dict):
                    continue
                highest = max(highest, record_sequence(entry))
                event_id = str(entry.get("event_id") or "")
                if event_id:
                    known.add(event_id)
                    match = re.search(r"-(\d+)$", event_id)
                    if match:
                        try:
                            highest = max(highest, int(match.group(1)))
                        except (ValueError, OverflowError):
                            # A malformed suffix (thousands of digits) is not a
                            # sequence number; skip it instead of crashing.
                            pass
        for pending in self.pending:
            if not isinstance(pending, Mapping):
                continue
            event_id = str(pending.get("event_id") or "")
            if not event_id:
                continue
            known.add(event_id)
            highest = max(highest, record_sequence(pending))
            match = re.search(r"-(\d+)$", event_id)
            if match:
                try:
                    highest = max(highest, int(match.group(1)))
                except (ValueError, OverflowError):
                    pass
        self._event_ids = known
        self._sequence = max(self._sequence, highest)

    def _refresh_sequence(self) -> None:
        # Consumers may override the reader with the original no-argument
        # signature (for example, to implement no-follow journal reads).
        # Invalidate the cache under the journal lock without bypassing it.
        self._sequence_seeded = False
        self._seed_sequence()

    def _allocate_event_id(self) -> Tuple[str, int]:
        """Allocate an event id and its sequence under one lock."""
        with self._journal_write_lock():
            self._refresh_sequence()
            self._sequence += 1
            return (
                "%s-%04d" % (self._run_token, self._sequence),
                self._sequence,
            )

    def next_event_id(self) -> str:
        """Allocate the next stable event identifier for this run.

        Example: the first event is ``<run_id>-0001``.

        Counterexample: deriving the identifier from a timestamp alone can
        collide when two threads record events in the same instant.
        """
        return self._allocate_event_id()[0]

    def append(self, record: Mapping[str, Any]) -> bool:
        """Append one recovery record, falling back when the primary path fails.

        Example: on success the line is in ``recovery.jsonl`` and readable by a
        later process that renders the commit message.

        Counterexample: a failed write does not raise; it is retained in
        ``pending``, copied to the fallback, and reported via ``audit_errors``.
        """
        raw_payload = dict(record)
        if not str(raw_payload.get("run_id") or "").strip():
            raw_payload["run_id"] = self._safe_run_id
        raw_run_id = raw_payload.get("run_id")
        if raw_run_id:
            raw_payload["run_identity"] = (
                self._run_token if raw_run_id == self._safe_run_id
                else _safe_identity_token(raw_run_id, "run")
            )
        raw_event_id = raw_payload.get("event_id")
        payload = redact_value(raw_payload)
        if not isinstance(payload, dict):  # defensive: redact_value preserves mappings
            payload = dict(record)
        with self._journal_write_lock():
            self._refresh_sequence()
            if raw_event_id not in (None, ""):
                payload["event_id"] = _safe_identity_token(
                    raw_event_id, "event"
                )
            event_id = str(payload.get("event_id") or "")
            raw_sequence_present = payload.get("sequence") not in (None, "")
            supplied_sequence = (
                record_sequence(payload) if raw_sequence_present else 0
            )
            if not event_id:
                # Give every appended record a stable identity: two identical
                # records without an event_id otherwise collapsed into one
                # line-keyed entry when ``records()`` merged mirror lines.
                if supplied_sequence > 0:
                    candidate = "%s-%04d" % (
                        self._run_token, supplied_sequence
                    )
                    if candidate not in self._event_ids:
                        event_id = candidate
                        payload["event_id"] = candidate
                    else:
                        event_id, allocated_sequence = (
                            self._allocate_event_id()
                        )
                        payload["event_id"] = event_id
                        payload["sequence"] = allocated_sequence
                else:
                    event_id, allocated_sequence = self._allocate_event_id()
                    payload["event_id"] = event_id
                    if not raw_sequence_present or supplied_sequence <= 0:
                        payload["sequence"] = allocated_sequence
            elif not raw_sequence_present:
                # An event_id supplied without a sequence gets the suffix as
                # its sequence so records() sorts by the same identity order.
                match = re.search(r"-(\d+)$", event_id)
                if match is not None:
                    try:
                        payload["sequence"] = int(match.group(1))
                    except (ValueError, OverflowError):
                        pass
            self._sequence = max(self._sequence, record_sequence(payload))
            match = re.search(r"-(\d+)$", event_id)
            if match is not None:
                try:
                    self._sequence = max(
                        self._sequence, int(match.group(1))
                    )
                except (ValueError, OverflowError):
                    pass
            if event_id and event_id in self._event_ids:
                # Reopening a run must not overwrite the earlier event under
                # the same id (``records`` keeps only the first occurrence).
                replacement = self.next_event_id()
                self._record_audit_error(
                    "JOURNAL_EVENT_ID_REUSED",
                    ValueError(
                        "event id %r already exists; reassigned %r"
                        % (event_id, replacement)
                    ),
                )
                payload["event_id"] = replacement
                # ``records`` sorts by sequence; leaving the stale sequence
                # made the reassigned event sort before records it follows.
                match = re.search(r"-(\d+)$", str(replacement))
                if match is not None:
                    payload["sequence"] = int(match.group(1))
            if payload.get("event_id"):
                self._event_ids.add(str(payload["event_id"]))
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                self._append_line(self.events_path, payload)
                return True
            except (OSError, TypeError, ValueError, RecursionError) as exc:
                self.pending.append(payload)
                self._record_audit_error("JOURNAL_WRITE_FAILED", exc)
                return self._write_fallback(payload)

    def _append_line(self, path: Path, payload: Mapping[str, Any]) -> None:
        line = json.dumps(
            _json_safe(dict(payload)),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        # json.dumps(ensure_ascii=False) leaves Unicode line separators and C1
        # controls raw; a raw U+2028/U+2029 splits the JSONL record for any
        # splitlines() reader and silently lost the whole event.  Escape them
        # as JSON \uXXXX sequences (a lone surrogate stays unencodable so the
        # documented pending/fallback path still runs).
        line = _JSON_LINE_SEPARATOR_RE.sub(
            lambda match: "\\u%04x" % ord(match.group(0)), line
        )
        encoded = (line + "\n").encode("utf-8")
        with open(path, "a+b") as handle:
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.seek(0)
                    tail = handle.read().rsplit(b"\n", 1)[-1]
                    try:
                        if not isinstance(json.loads(tail), dict):
                            raise ValueError("last journal entry is not an object")
                    except (ValueError, RecursionError) as exc:
                        self._record_audit_error("JOURNAL_TRUNCATED_TAIL", exc)
                    handle.write(b"\n")
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    def _write_fallback(self, payload: Mapping[str, Any]) -> bool:
        if self.fallback_directory is None:
            return False
        try:
            self.fallback_directory.mkdir(parents=True, exist_ok=True)
            self._append_line(self._fallback_events_path(), payload)
            return True
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            self._record_audit_error("JOURNAL_FALLBACK_FAILED", exc)
            return False

    def _fallback_manifest(self, manifest: Mapping[str, Any]) -> None:
        if self.fallback_directory is None:
            return
        try:
            with self._journal_write_lock():
                self.fallback_directory.mkdir(parents=True, exist_ok=True)
                _atomic_write_text(
                    self._fallback_manifest_path(),
                    json.dumps(
                        _json_safe(dict(manifest)),
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    ),
                )
        except (OSError, TypeError, ValueError) as exc:
            self._record_audit_error("JOURNAL_MANIFEST_FALLBACK_FAILED", exc)

    def _record_audit_error(self, code: str, exc: BaseException) -> None:
        with self._lock:
            if len(self.audit_errors) < 20:
                self.audit_errors.append(
                    {
                        "code": code,
                        "message": redact_text(str(exc)),
                        "timestamp": _timestamp(self.clock),
                        "primary": redact_text(str(self.events_path)),
                        "fallback": (
                            redact_text(str(self._fallback_events_path()))
                            if self.fallback_directory
                            else None
                        ),
                    }
                )

    def drain_alerts(self) -> List[Dict[str, Any]]:
        """Return and clear the audit errors recorded since the last drain.

        Example: a CLI drains alerts after a run and reports the fallback path
        once, without recursing through the same broken journal.

        Counterexample: treating an audit error as a reason to raise would make
        a read-only or full disk defeat an ``always-continue`` run.
        """
        with self._lock:
            alerts = list(self.audit_errors)
            self.audit_errors = []
            return alerts

    def flush_pending(self) -> int:
        """Retry persisting records retained after a primary-write failure.

        Example: after the disk recovers, ``flush_pending()`` returns the
        number of records now written to the primary journal.

        Counterexample: this never retries forever; each call makes one attempt
        per pending record and leaves the rest pending.
        """
        with self._journal_write_lock():
            if not self.pending:
                return 0
            pending = list(self.pending)
            written = 0
            for payload in pending:
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    self._append_line(self.events_path, payload)
                    written += 1
                except Exception as exc:  # noqa: BLE001 - flush_audit never raises
                    self._record_audit_error("JOURNAL_FLUSH_FAILED", exc)
                    break
            # Drop exactly the prefix that was written; filtering by dict
            # equality removed duplicate pending records that were never
            # written.
            self.pending = pending[written:]
            return written

    def finalize(
        self,
        status: str,
        *,
        summary: Optional[Mapping[str, Any]] = None,
        exit_code: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Close the run manifest with its final status and summary.

        Example: ``finalize("completed", summary={"events": 3})`` marks the
        journal finalized so a reader can distinguish it from an interrupted
        run.

        Counterexample: a finalize that cannot write still returns the intended
        manifest and records an audit error; it does not raise in the middle of
        cleanup.
        """
        self.flush_pending()
        canonical_status, status_detail = normalize_status(status)
        summary_payload = dict(summary or {})
        needs_review = _summary_needs_review(summary_payload)
        if not needs_review:
            try:
                needs_review = _records_need_review(
                    record for record in list(self.records()) + list(self.pending)
                    if self._owns_record(record)
                )
            except Exception:  # noqa: BLE001 - a corrupt journal must not abort finalize
                needs_review = False
        canonical_status, status_detail = _reconcile_run_status(
            canonical_status, status_detail, needs_review
        )
        manifest = {
            "run_id": self._safe_run_id,
            "run_identity": self._run_token,
            "status": canonical_status,
            "status_detail": redact_text(status_detail),
            "started_at": self._started_at
            or (self.metadata or {}).get("started_at")
            or None,
            "finished_at": _timestamp(self.clock),
            "exit_code": exit_code,
            "metadata": self.metadata,
            "summary": redact_value(summary_payload),
            "events_file": redact_text(str(self.events_path)),
            "fallback_directory": (
                redact_text(str(self.fallback_directory))
                if self.fallback_directory
                else None
            ),
            "pending_events": len(self.pending),
        }
        if not self._started_at:
            for path in (
                self.run_path,
                (
                    self._fallback_manifest_path()
                    if self.fallback_directory is not None
                    else None
                ),
            ):
                if path is None:
                    continue
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError, RecursionError):
                    # A deeply nested manifest is malformed input, not a reason
                    # to abort finalize; the documented path recovers
                    # started_at when possible and otherwise carries None.
                    continue
                if isinstance(existing, Mapping) and self._owns_manifest(existing):
                    manifest["started_at"] = manifest["started_at"] or existing.get("started_at")
                    previous_metadata = existing.get("metadata")
                    if isinstance(previous_metadata, Mapping):
                        self.metadata = {**previous_metadata, **self.metadata}
                        manifest["metadata"] = self.metadata
                    break
        self.status = canonical_status
        try:
            with self._journal_write_lock():
                self.directory.mkdir(parents=True, exist_ok=True)
                try:
                    current = json.loads(self.run_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, RecursionError):
                    current = None
                if (
                    isinstance(current, Mapping)
                    and (current.get("run_id") or current.get("run_identity"))
                    and not self._owns_manifest(current)
                    and not self._can_restore_primary(current)
                ):
                    self._record_audit_error(
                        "JOURNAL_STALE_FINALIZE",
                        ValueError("a newer run owns the active manifest"),
                    )
                    self._fallback_manifest(manifest)
                    return manifest
                _atomic_write_text(
                    self.run_path,
                    json.dumps(
                        _json_safe(manifest), indent=2, sort_keys=True, allow_nan=False
                    ),
                )
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            self._record_audit_error("JOURNAL_FINALIZE_FAILED", exc)
            self._fallback_manifest(manifest)
        return manifest

    def records(self) -> List[Dict[str, Any]]:
        """Read every persisted record, primary first, then fallback.

        Example: a commit stage in a later process renders the earlier failed
        commit attempts from this list.

        Counterexample: malformed lines are skipped, not treated as an empty
        history; the caller can compare with ``pending`` and ``audit_errors``.
        """
        seen: Dict[Any, Dict[str, Any]] = {}
        paths = [self.events_path]
        if self.fallback_directory is not None:
            paths.append(self._fallback_events_path())
        with self._journal_write_lock():
            for path in paths:
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                # Track the occurrence index within this file: two identical
                # lines without an event_id in the SAME file are distinct records,
                # while the same line in the fallback mirror still deduplicates by
                # its occurrence index across files.
                line_counts: Dict[str, int] = {}
                # Journal records are newline-delimited JSON; split only on
                # '\n' because str.splitlines() also splits on Unicode line
                # separators that json.dumps may have emitted raw.
                for line_number, line in enumerate(text.split("\n")):
                    try:
                        entry = json.loads(line)
                    except (ValueError, RecursionError):
                        # A deeply nested line is malformed journal input, not a
                        # reason to crash the reader; the documented contract is
                        # to skip such lines.
                        continue
                    if isinstance(entry, dict):
                        event_id = str(entry.get("event_id") or "")
                        if event_id:
                            seen.setdefault(event_id, entry)
                        else:
                            occurrence = line_counts.get(line, 0)
                            line_counts[line] = occurrence + 1
                            seen.setdefault(("line", line, occurrence), entry)
        return sorted(
            seen.values(),
            key=lambda item: (record_sequence(item), str(item.get("event_id") or "")),
        )


# ---------------------------------------------------------------------------
# Markdown recovery report (paper-refine's RECOVERY.md)
# ---------------------------------------------------------------------------

_SECTION_START = "<!-- recovery-run:%s -->"
_SECTION_END = "<!-- /recovery-run:%s -->"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")


def _neutralize_markers(text: str) -> str:
    """Escape managed-section markers embedded in user/agent-authored text."""
    return (
        str(text)
        .replace("<!-- /recovery-run:", "&lt;!-- /recovery-run:")
        .replace("<!-- recovery-run:", "&lt;!-- recovery-run:")
    )


def _neutralize_orphan_starts(text: str, start: str, end: str) -> str:
    """Escape start markers of this run id that have no matching end marker.

    A truncated/hand-edited report can contain an orphan start before later
    run sections; pairing it with the end marker of a section appended during
    an earlier upsert made a later upsert swallow every intervening section.
    """
    if not start or start == end:
        return text
    pattern = re.compile(re.escape(start) + "|" + re.escape(end))
    orphan_positions: List[int] = []
    open_position: Optional[int] = None
    for match in pattern.finditer(text):
        if match.group(0) == start:
            if open_position is not None:
                orphan_positions.append(open_position)
            open_position = match.start()
        elif open_position is not None:
            open_position = None
    if open_position is not None:
        orphan_positions.append(open_position)
    if not orphan_positions:
        return text
    escaped = _neutralize_markers(start)
    for position in reversed(orphan_positions):
        text = (
            text[:position] + escaped + text[position + len(start) :]
        )
    return text


#: Serialises every MarkdownReport read-modify-write in this process.  The
#: class preserves earlier runs in one shared file, so two concurrent
#: finalizers must not both read the old text and then overwrite each other.
_REPORT_LOCK = threading.RLock()


@contextlib.contextmanager
def _report_write_lock(path: Path):
    """Hold the process lock and, where POSIX, a sibling-file ``flock``."""
    with _REPORT_LOCK:
        handle = None
        if fcntl is not None:
            try:
                handle = open(str(path) + ".lock", "a+", encoding="utf-8")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except OSError:
                # A missing/unwritable directory is reported by ``_write``;
                # the in-process lock still protects concurrent callers.
                if handle is not None:
                    handle.close()
                handle = None
        try:
            yield
        finally:
            if handle is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()


class MarkdownReport:
    """A markdown report that preserves earlier runs and delimits each run.

    Sections are delimited by HTML comments keyed by run id, so a later run can
    replace exactly its own section, keep every earlier section, and mark a
    previous ``IN PROGRESS`` section as interrupted.

    Example: ``report.upsert_section(run_id, body)`` writes
    ``RECOVERY.md`` with every prior run intact.

    Counterexample: truncating and rewriting the file would erase the history
    the policy requires when an output root is reused.
    """

    def __init__(
        self,
        path: Any,
        *,
        fallback_path: Any = None,
        title: str = "Recovery report",
    ) -> None:
        self.path = Path(path)
        self.fallback_path = Path(fallback_path) if fallback_path is not None else None
        self.title = title

    def read(self) -> str:
        """Return the current report text (empty when it does not exist).

        Example: ``report.read()`` after two runs contains both run sections.

        Counterexample: an unreadable file is not treated as empty silently by
        writers; :meth:`upsert_section` surfaces the error through
        :class:`ReportWriteError` rather than discarding history.
        """
        primary_error: Optional[OSError] = None
        primary_text = None
        primary_mtime = None
        try:
            primary_mtime = self.path.stat().st_mtime_ns
            primary_text = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            pass
        except OSError as exc:
            primary_error = exc
        if self.fallback_path is not None:
            try:
                fallback_mtime = self.fallback_path.stat().st_mtime_ns
                text = self.fallback_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            except FileNotFoundError:
                pass
            except OSError as exc:
                if primary_text is not None:
                    return primary_text
                raise ReportWriteError(
                    "cannot read recovery report %s: %s" % (self.fallback_path, exc)
                ) from exc
            else:
                # Keep the fallback report's own heading (for example
                # "Recovery report (fallback)") in read(): a later write to the
                # fallback must not rewrite it to the primary title.  The
                # primary heading is substituted only when writing self.path.
                if primary_text is None:
                    return text
                # The newer snapshot wins conflicting sections (primary wins
                # ties). Carry complete sections unique to the other snapshot.
                if fallback_mtime > primary_mtime:
                    return self._merge_sections(text, primary_text)
                return self._merge_sections(primary_text, text)
        if primary_text is not None:
            return primary_text
        if primary_error is not None:
            raise ReportWriteError(
                "cannot read recovery report %s: %s" % (self.path, primary_error)
            ) from primary_error
        return ""

    @staticmethod
    def _merge_sections(preferred: str, other: str) -> str:
        sections = re.compile(
            r"<!-- recovery-run:([^ ]+) -->"
            r"(?:(?!<!-- recovery-run:).)*?<!-- /recovery-run:\1 -->",
            re.DOTALL,
        )
        known = {match.group(1) for match in sections.finditer(preferred)}
        for match in sections.finditer(other):
            if match.group(1) not in known:
                preferred = preferred.rstrip() + "\n\n" + match.group(0) + "\n"
                known.add(match.group(1))
        return preferred

    @contextlib.contextmanager
    def _write_lock(self):
        paths = {self.path.parent.resolve() / self.path.name}
        if self.fallback_path is not None:
            paths.add(self.fallback_path.parent.resolve() / self.fallback_path.name)
        with contextlib.ExitStack() as locks:
            # Acquire shared lock files in a stable order, once per path.
            for path in sorted(paths):
                locks.enter_context(_report_write_lock(path))
            yield

    def upsert_section(self, run_id: str, body: str) -> Path:
        """Insert or replace one run's delimited section and write the report.

        Example: finalizing run ``r2`` replaces its in-progress section while
        run ``r1`` remains byte-for-byte intact.

        Counterexample: a body without the managed markers is still wrapped;
        callers must not supply their own section markers.
        """
        if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
            raise RecoveryPolicyError(
                "run id %r is not a safe report section identifier"
                % (redact_text(_one_line(run_id)),)
            )
        # Record prose is agent-authored.  An embedded managed-section marker
        # would split the next upsert and leave attacker-chosen text outside
        # the section, so display it as escaped text instead.
        body = _neutralize_markers(str(body))
        start = _SECTION_START % run_id
        end = _SECTION_END % run_id
        section = "%s\n%s\n%s" % (start, body.rstrip(), end)
        with self._write_lock():
            text = self.read() or "# %s\n" % self.title
            text = _neutralize_orphan_starts(text, start, end)
            start_index = text.find(start)
            end_index = (
                text.find(end, start_index + len(start))
                if start_index != -1
                else -1
            )
            if start_index != -1 and end_index != -1:
                # Both markers must be ordered; a hand-edited report whose end
                # marker precedes its start marker used to raise ValueError.
                text = text[:start_index] + section + text[end_index + len(end):]
            else:
                text = text.rstrip() + "\n\n" + section + "\n"
            return self._write(text)

    def mark_interrupted(self, active_run_id: str) -> int:
        """Mark other still-``IN PROGRESS`` sections as interrupted.

        Example: a crashed earlier run is shown as ``INTERRUPTED`` when the next
        run starts.

        Counterexample: finalized sections are never rewritten; their recorded
        status is history.
        """
        with self._write_lock():
            try:
                text = self.read()
            except ReportWriteError:
                return 0
            if not text:
                return 0
            # `render_run_markdown` writes the CANONICAL status, so a live
            # section reads `Status: **in_progress**`. The historical
            # upper-case spelling is still accepted: a report written by an
            # older runtime must stay markable, and old journals outlive an
            # upgrade. Searching only for `IN PROGRESS` matched nothing this
            # renderer produces, so every run reported "unknown" and an
            # interrupted run was never marked (2026-12-13).
            markers = ("Status: **in_progress**", "Status: **IN PROGRESS**")
            replacement = "Status: **INTERRUPTED** (the process ended before finalizing this run)"
            changed = 0
            for run_id in re.findall(r"<!-- recovery-run:([^ ]+) -->", text):
                if run_id == active_run_id:
                    continue
                start = _SECTION_START % run_id
                end = _SECTION_END % run_id
                start_index = text.find(start)
                if start_index == -1:
                    continue
                end_index = text.find(end, start_index + len(start))
                if end_index == -1:
                    continue
                section = text[start_index + len(start):end_index]
                lines = section.splitlines(keepends=True)
                status_index = None
                for index, line in enumerate(lines):
                    if line.strip().startswith("Status: "):
                        status_index = index
                        break
                if status_index is None:
                    continue
                status_line = lines[status_index]
                if status_line.strip() not in markers:
                    continue
                ending = "\n" if status_line.endswith("\n") else ""
                prefix = status_line[
                    : len(status_line) - len(status_line.lstrip())
                ]
                lines[status_index] = prefix + replacement + ending
                new_section = "".join(lines)
                text = (
                    text[:start_index + len(start)]
                    + new_section
                    + end
                    + text[end_index + len(end):]
                )
                changed += 1
            if changed:
                self._write(text)
            return changed

    def _primary_title_text(self, text: str) -> str:
        """Use the primary report's title for a report being written to it."""
        if text.startswith("# "):
            first, separator, rest = text.partition("\n")
            if first[2:].strip() != self.title:
                return "# %s%s%s" % (self.title, separator, rest)
        return text

    def _write(self, text: str) -> Path:
        try:
            # A report may only be written where its directory already exists.
            # Creating the parent here would turn a mistyped --root into an
            # empty pipeline root, so a missing parent is a write failure that
            # falls back to the documented location.
            if not self.path.parent.is_dir():
                raise FileNotFoundError(
                    "recovery report directory does not exist: %s" % self.path.parent
                )
            _atomic_write_text(self.path, self._primary_title_text(text))
            return self.path
        except (OSError, UnicodeError) as exc:
            if self.fallback_path is None:
                raise ReportWriteError(
                    "cannot write recovery report %s: %s" % (self.path, exc)
                ) from exc
            try:
                # The fallback path gets the same parent-exists check as the
                # primary: _atomic_write_text would otherwise create a
                # mistyped fallback directory tree.  Its own heading is
                # preserved here (only a primary write substitutes the title).
                if not self.fallback_path.parent.is_dir():
                    raise FileNotFoundError(
                        "recovery report directory does not exist: %s"
                        % self.fallback_path.parent
                    )
                _atomic_write_text(self.fallback_path, text)
                return self.fallback_path
            except (OSError, UnicodeError) as fallback_exc:
                raise ReportWriteError(
                    "cannot write recovery report %s (%s) nor fallback %s (%s)"
                    % (self.path, exc, self.fallback_path, fallback_exc)
                ) from fallback_exc


# ---------------------------------------------------------------------------
# Failure policy and controller
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FailurePolicy:
    """The strict ``diagnostic_rank > fail_tier_rank`` termination policy.

    Example: ``FailurePolicy(TIER_WARNING)`` lets a WARNING recover and makes
    an ERROR terminate.

    Counterexample: a lower-threshold comparison (``>=``) would terminate on a
    diagnostic exactly equal to the threshold, contradicting the documented
    equality rule.
    """

    fail_tier: int = DEFAULT_FAIL_TIER

    def __post_init__(self) -> None:
        object.__setattr__(self, "fail_tier", parse_fail_tier(self.fail_tier))

    def exceeds(self, diagnostic: Diagnostic) -> bool:
        """Whether ``diagnostic`` is strictly above this policy's threshold.

        Example: an ERROR diagnosis under ``FailurePolicy(TIER_WARNING)``
        returns ``True``.

        Counterexample: an ERROR diagnosis under ``FailurePolicy(TIER_ERROR)``
        returns ``False``; equality recovers and continues.
        """
        return diagnostic.rank > self.fail_tier

    def describe(self, diagnostic: Diagnostic) -> str:
        """A one-line policy statement naming code, tier, threshold, operation.

        Example: ``FailurePolicy(2).describe(error_diag)`` names both
        ``ERROR`` and ``WARNING`` and the affected operation.

        Counterexample: the text never claims the diagnostic was unrecoverable;
        the threshold is a policy choice, not a property of the tier.
        """
        return (
            "%s (%s rank %d) exceeds --fail-tier %s (rank %d) for operation %s; "
            "controlled termination requested"
            % (
                diagnostic.code,
                diagnostic.tier_name,
                diagnostic.rank,
                TIER_NAMES[self.fail_tier],
                self.fail_tier,
                diagnostic.operation,
            )
        )


def threshold_failure_message(diagnostic: Diagnostic, threshold: int) -> str:
    """The user-facing message for a threshold-triggered stop.

    Example: the message names the diagnostic code, severity, configured
    threshold and affected operation, as the CLI contract requires.

    Counterexample: printing only "failed" would leave an operator unable to
    know which threshold stopped the run or which operation was affected.
    """
    return (
        "TIER-%s-%s: %s (severity %s rank %d; configured --fail-tier %s rank %d; "
        "affected operation: %s). The diagnostic and its recovery record were "
        "preserved before the stop; a threshold at or above this severity would "
        "continue with recovery."
        % (
            diagnostic.tier_name,
            diagnostic.code,
            redact_text(diagnostic.message),
            diagnostic.tier_name,
            diagnostic.rank,
            TIER_NAMES.get(threshold, "?"),
            threshold,
            diagnostic.operation,
        )
    )


@dataclasses.dataclass
class RecoveryResult:
    """The outcome of a bounded recovery attempt.

    Example: ``result.ok`` is ``False`` and ``result.error`` holds the last
    exception when every attempt and the fallback failed.

    Counterexample: ``degraded`` does not mean the requested work was fully
    validated; callers must propagate it to their status output.
    """

    ok: bool
    value: Any = None
    degraded: bool = False
    error: Optional[BaseException] = None
    attempts: int = 0
    record: Optional[RecoveryRecord] = None


class RecoveryController:
    """Emit diagnostics, apply the fail-tier policy and journal every recovery.

    The controller is deliberately dependency-free (no pipeline imports), so
    both repositories exercise exactly the same semantics.

    Example: configure it with a :class:`RecoveryJournal`, call
    :meth:`run_with_recovery` around a flaky operation, and pass its summary to
    the repository-specific report renderer.

    Counterexample: catching :class:`ThresholdExceeded` inside a stage and
    continuing would defeat the configured threshold; only cleanup belongs in
    that handler.
    """

    def __init__(
        self,
        *,
        run_id: str,
        policy: Optional[FailurePolicy] = None,
        journal: Optional[RecoveryJournal] = None,
        report_callback: Optional[Callable[["RecoveryController"], None]] = None,
        logger: Optional[Callable[[str], None]] = None,
        clock: Optional[Callable[[], _dt.datetime]] = None,
        exit_code: int = THRESHOLD_EXIT_CODE,
    ) -> None:
        self.run_id = run_id
        self.policy = policy or FailurePolicy()
        self.journal = journal
        self.report_callback = report_callback
        self.logger = logger or (lambda line: print(line, file=sys.stderr))
        self.clock = clock
        self.exit_code = exit_code
        self._sequence = 0
        self._lock = threading.RLock()
        self.records: List[RecoveryRecord] = []

    def emit(
        self,
        diagnostic: Diagnostic,
        *,
        recovery_action: str,
        outcome: str = "recorded",
        attempt: int = 1,
        max_attempts: int = 1,
        fallback: str = "",
        omissions: Sequence[str] = (),
        substitutions: Sequence[str] = (),
        affected_outputs: Sequence[str] = (),
        validation: str = "",
        remaining_uncertainty: str = "",
        human_review: bool = False,
        output_effects: str = "",
        failure: Optional[str] = None,
        journal: bool = True,
    ) -> RecoveryRecord:
        """Record one diagnostic and enforce the fail-tier policy.

        A diagnostic strictly above the threshold is recorded first and then
        raises :class:`ThresholdExceeded`; at or below it, the record is
        returned and the caller continues with recovery.

        Example: ``emit(Diagnostic(TIER_ERROR, ...), recovery_action="retry")``
        records, logs, and continues under the default CRITICAL threshold.

        Counterexample: emitting a record for a successful check would inflate
        the audit; only incidents and their recoveries belong here.
        """
        journal_lock = (
            self.journal._journal_write_lock()
            if isinstance(self.journal, RecoveryJournal) else contextlib.nullcontext()
        )
        with self._lock, contextlib.ExitStack() as journal_scope:
            journal_scope.enter_context(journal_lock)
            threshold_stop = self.policy.exceeds(diagnostic)
            if threshold_stop:
                # ``terminated`` is the documented outcome for a diagnostic
                # above the fail tier.  Persisting the caller's default
                # ``recorded`` made a policy stop indistinguishable from an
                # ordinary incident in the durable audit.
                outcome = "terminated"
                human_review = True
            if self.journal is not None:
                # The journal seeds its counter from records an earlier
                # process already wrote; the record's sequence must match the
                # event id it was just given or records() reorders the audit.
                allocator = getattr(self.journal, "_allocate_event_id", None)
                if allocator is not None:
                    event_id, sequence = allocator()
                else:
                    # A caller-supplied journal double may expose only the
                    # documented next_event_id(); keep that shape working.
                    event_id = self.journal.next_event_id()
                    match = re.search(r"-(\d+)$", str(event_id))
                    sequence = (
                        int(match.group(1))
                        if match is not None
                        else self._sequence + 1
                    )
                self._sequence = max(self._sequence, sequence)
            else:
                self._sequence += 1
                sequence = self._sequence
                event_id = "%s-%04d" % (
                    _safe_identity_token(self.run_id, "run"),
                    sequence,
                )
            record = RecoveryRecord(
                run_id=self.run_id,
                event_id=event_id,
                timestamp=_timestamp(self.clock),
                sequence=sequence,
                code=diagnostic.code,
                tier=diagnostic.tier,
                operation=diagnostic.operation,
                failure=redact_text(failure or diagnostic.message),
                recovery_action=recovery_action,
                attempt=attempt,
                max_attempts=max_attempts,
                outcome=outcome,
                fallback=fallback,
                omissions=omissions,
                substitutions=substitutions,
                affected_outputs=affected_outputs,
                validation=validation,
                remaining_uncertainty=remaining_uncertainty,
                human_review=human_review,
                output_effects=output_effects,
                context=diagnostic.record_context(),
            )
            self.records.append(record)
            persisted = True
            if journal and self.journal is not None:
                persisted = self.journal.append(record.to_dict())
            journal_scope.close()
            if not persisted:
                # The threshold stop is still enforced, but a reader must not
                # believe the record reached the durable journal.
                self._log_text(
                    "TIER-WARNING-AUDIT_WRITE_FAILED: %s record retained only "
                    "in memory/pending; the configured fail-tier stop still "
                    "applies" % record.code
                )
            self._log(record)
        if self.report_callback is not None:
            try:
                self.report_callback(self)
            except Exception:  # report failures are themselves handled by the caller
                pass
        if threshold_stop:
            raise ThresholdExceeded(diagnostic, self.policy.fail_tier, self.exit_code)
        return record

    def info(
        self,
        code: str,
        operation: str,
        message: str,
        **kwargs: Any,
    ) -> RecoveryRecord:
        """Record-and-continue for an INFORMATION diagnostic.

        Example: a skipped optional capability is recorded at INFO with
        ``outcome="continued"``.

        Counterexample: using INFO for a failed requested operation would hide
        an omission that a reviewer must see.
        """
        kwargs.setdefault("outcome", "continued")
        kwargs.setdefault("recovery_action", "recorded and continued")
        return self.emit(Diagnostic(TIER_INFO, code, operation, message), **kwargs)

    def warn(
        self,
        code: str,
        operation: str,
        message: str,
        **kwargs: Any,
    ) -> RecoveryRecord:
        """Record a WARNING and the recovery that keeps the run going.

        Example: a transient subprocess failure with a successful retry is
        recorded at WARNING and ``outcome="recovered"``.

        Counterexample: a WARNING whose retries were exhausted is not reported
        as ``recovered``; use ``outcome="exhausted"`` or ``"degraded"``.
        """
        return self.emit(Diagnostic(TIER_WARNING, code, operation, message), **kwargs)

    def error(
        self,
        code: str,
        operation: str,
        message: str,
        **kwargs: Any,
    ) -> RecoveryRecord:
        """Record an ERROR and its explicit recovery action.

        Example: an unreadable input is retried through an alternative path;
        the record states the retry and its effect on the output.

        Counterexample: suppressing the exception without a recovery action is
        not an ERROR recovery and must not be recorded as one.
        """
        return self.emit(Diagnostic(TIER_ERROR, code, operation, message), **kwargs)

    def critical(
        self,
        code: str,
        operation: str,
        message: str,
        **kwargs: Any,
    ) -> RecoveryRecord:
        """Record a CRITICAL incident and the recovery that preserves work.

        Example: an unexpected exception at a work boundary is recorded with a
        fallback that marks the affected item incomplete and continues others.

        Counterexample: a CRITICAL diagnostic does not imply termination; under
        the default threshold it follows its recovery routine.
        """
        return self.emit(Diagnostic(TIER_CRITICAL, code, operation, message), **kwargs)

    def run_with_recovery(
        self,
        diagnostic: Diagnostic,
        action: str,
        function: Callable[[int], Any],
        *,
        max_attempts: int = 2,
        fallback: Optional[Callable[[BaseException], Any]] = None,
        fallback_description: str = "",
        omissions: Sequence[str] = (),
        affected_outputs: Sequence[str] = (),
        validation: str = "",
        remaining_uncertainty: str = "",
        human_review: bool = False,
    ) -> RecoveryResult:
        """Run ``function`` with bounded retries, records and an optional fallback.

        Every failed attempt emits a diagnostic *before* the next attempt, so
        the fail-tier policy is evaluated when the incident occurs rather than
        only after retries are exhausted.  Exhaustion without a fallback
        returns a failed :class:`RecoveryResult`; it never raises the work
        exception and never terminates an ``always-continue`` run.

        Example: ``run_with_recovery(diag, "retry read", read, max_attempts=2,
        fallback=use_default)`` returns a degraded result when both reads fail.

        Counterexample: ``max_attempts=0`` is rejected; an unbounded loop would
        turn a transient incident into a hang.
        """
        if max_attempts < 1:
            raise RecoveryPolicyError("max_attempts must be >= 1")
        last_error: Optional[BaseException] = None
        for attempt in range(1, max_attempts + 1):
            try:
                value = function(attempt)
                if attempt == 1:
                    # Nothing failed: recording "recovered" would inflate the
                    # audit and make the fail-tier policy stop a successful
                    # operation.
                    return RecoveryResult(True, value, False, None, attempt, None)
                record = self.emit(
                    Diagnostic(
                        diagnostic.tier,
                        diagnostic.code,
                        diagnostic.operation,
                        "Recovered on attempt %d of %d: %s"
                        % (attempt, max_attempts, diagnostic.message),
                    ),
                    recovery_action=action,
                    outcome="recovered",
                    attempt=attempt,
                    max_attempts=max_attempts,
                    affected_outputs=affected_outputs,
                    validation=validation,
                    remaining_uncertainty=remaining_uncertainty,
                    human_review=human_review,
                    output_effects="the requested operation completed after recovery; "
                    "no omission was introduced by this recovery",
                )
                return RecoveryResult(True, value, False, None, attempt, record)
            except ThresholdExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - the boundary owns the category
                last_error = exc
                exhausted = attempt >= max_attempts
                self.emit(
                    Diagnostic(
                        diagnostic.tier,
                        diagnostic.code,
                        diagnostic.operation,
                        "%s (attempt %d of %d failed: %s)"
                        % (diagnostic.message, attempt, max_attempts, redact_text(str(exc))),
                    ),
                    recovery_action=action,
                    # The final failed attempt is always "exhausted"; a successful
                    # fallback then adds one "degraded" record.  Labelling the last
                    # attempt "degraded" as well double-counted the same incident.
                    outcome="retried" if not exhausted else "exhausted",
                    attempt=attempt,
                    max_attempts=max_attempts,
                    fallback=fallback_description if fallback is not None else "",
                    omissions=omissions,
                    affected_outputs=affected_outputs,
                    remaining_uncertainty=remaining_uncertainty,
                    validation=validation,
                    human_review=human_review or (exhausted and fallback is None),
                    output_effects=(
                        "the attempt failed; another bounded attempt follows"
                        if not exhausted
                        else (
                            "all attempts failed; the fallback described by this record "
                            "determines the output's completeness"
                            if fallback is not None
                            else "all attempts failed; the affected work is incomplete and "
                            "the output must be treated as partial"
                        )
                    ),
                    failure=redact_text(str(exc)),
                )
        assert last_error is not None
        if fallback is not None:
            try:
                value = fallback(last_error)
                record = self.emit(
                    Diagnostic(
                        diagnostic.tier,
                        diagnostic.code,
                        diagnostic.operation,
                        "%s (fallback used after %d attempt(s))"
                        % (diagnostic.message, max_attempts),
                    ),
                    recovery_action=action,
                    outcome="degraded",
                    attempt=max_attempts,
                    max_attempts=max_attempts,
                    fallback=fallback_description,
                    omissions=omissions,
                    affected_outputs=affected_outputs,
                    validation=validation,
                    remaining_uncertainty=remaining_uncertainty,
                    human_review=True,
                    output_effects="a fallback result replaced the requested operation; the "
                    "output is degraded and the omissions listed here apply",
                )
                return RecoveryResult(True, value, True, last_error, max_attempts, record)
            except ThresholdExceeded:
                raise
            except Exception as fallback_exc:  # noqa: BLE001
                record = self.emit(
                    Diagnostic(
                        diagnostic.tier,
                        diagnostic.code,
                        diagnostic.operation,
                        "%s (fallback failed: %s)"
                        % (diagnostic.message, redact_text(str(fallback_exc))),
                    ),
                    recovery_action=action,
                    outcome="failed",
                    attempt=max_attempts,
                    max_attempts=max_attempts,
                    fallback=fallback_description,
                    omissions=omissions,
                    affected_outputs=affected_outputs,
                    validation=validation,
                    remaining_uncertainty=remaining_uncertainty,
                    human_review=True,
                    output_effects="the requested operation and its fallback both failed; the "
                    "output is incomplete",
                )
                return RecoveryResult(False, None, True, fallback_exc, max_attempts, record)
        return RecoveryResult(False, None, True, last_error, max_attempts, self.records[-1])

    def guard_work(
        self,
        operation: str,
        function: Callable[[], Any],
        *,
        code: str = "UNEXPECTED_EXCEPTION",
        tier: int = TIER_ERROR,
        recovery_action: str = "preserve available work, mark the affected item incomplete, "
        "and continue independent work",
        fallback: Optional[Callable[[BaseException], Any]] = None,
        fallback_description: str = "",
        affected_outputs: Sequence[str] = (),
        omissions: Sequence[str] = (),
        validation: str = "",
        remaining_uncertainty: str = "",
    ) -> RecoveryResult:
        """Run one work item and convert an unexpected exception into a record.

        This is the work-boundary recovery required by the shared policy: one
        failed item does not terminate unrelated processing.  The optional
        fallback runs first; exactly one record then states the actual outcome
        (``degraded`` only when the fallback produced a result, ``failed`` when
        neither the work nor the fallback completed).

        Example: ``controller.guard_work("stage verify", run_stage)`` keeps the
        remaining stages alive when one stage raises unexpectedly.

        Counterexample: swallowing the exception without recording it would
        make the item look successful and hide an omission.
        """
        try:
            value = function()
            return RecoveryResult(True, value, False, None, 0, None)
        except ThresholdExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - the boundary owns the category
            if fallback is None:
                self.emit(
                    Diagnostic(
                        tier,
                        code,
                        operation,
                        "Unexpected %s: %s"
                        % (type(exc).__name__, redact_text(str(exc))),
                    ),
                    recovery_action=recovery_action,
                    outcome="failed",
                    fallback="",
                    affected_outputs=affected_outputs,
                    omissions=omissions,
                    validation=validation,
                    remaining_uncertainty=remaining_uncertainty,
                    human_review=True,
                    output_effects=(
                        "the affected work item is incomplete; independent work "
                        "continues"
                    ),
                    failure="%s: %s" % (type(exc).__name__, redact_text(str(exc))),
                )
                return RecoveryResult(False, None, True, exc, 1, self.records[-1])
            try:
                value = fallback(exc)
            except ThresholdExceeded:
                raise
            except Exception as fallback_exc:  # noqa: BLE001
                original_failure = redact_text(
                    "%s: %s" % (type(exc).__name__, str(exc))
                )
                fallback_failure = redact_text(
                    "%s: %s" % (type(fallback_exc).__name__, str(fallback_exc))
                )
                self.emit(
                    Diagnostic(
                        tier,
                        "RECOVERY_FALLBACK_FAILED",
                        operation,
                        "The fallback for %s failed: %s; original failure: %s"
                        % (code, fallback_failure, original_failure),
                        context={
                            "original_code": code,
                            "original_failure": original_failure,
                            "fallback_failure": fallback_failure,
                        },
                    ),
                    recovery_action=recovery_action,
                    outcome="failed",
                    fallback=fallback_description,
                    affected_outputs=affected_outputs,
                    omissions=omissions,
                    validation=validation,
                    remaining_uncertainty=remaining_uncertainty,
                    human_review=True,
                    output_effects="neither the requested work nor its fallback "
                    "completed; the output is incomplete",
                    failure="%s failed: %s; fallback failed: %s"
                    % (code, original_failure, fallback_failure),
                )
                return RecoveryResult(
                    False, None, True, fallback_exc, 1, self.records[-1]
                )
            # The fallback succeeded before this record was written, so
            # ``degraded`` states what actually reached the output.
            record = self.emit(
                Diagnostic(
                    tier,
                    code,
                    operation,
                    "Unexpected %s: %s"
                    % (type(exc).__name__, redact_text(str(exc))),
                ),
                recovery_action=recovery_action,
                outcome="degraded",
                fallback=fallback_description,
                affected_outputs=affected_outputs,
                omissions=omissions,
                validation=validation,
                remaining_uncertainty=remaining_uncertainty,
                human_review=True,
                output_effects="a fallback result replaced the failed item; the "
                "affected work and any listed omissions must be reviewed",
                failure="%s: %s" % (type(exc).__name__, redact_text(str(exc))),
            )
            return RecoveryResult(True, value, True, exc, 1, record)

    def flush_audit(self) -> List[Dict[str, Any]]:
        """Flush pending journal records and report audit failures once.

        The audit destination has its own recovery: records are retained and
        written to the documented fallback.  This method never raises, so an
        audit failure cannot defeat ``always-continue``.

        Example: a CLI calls it in ``finally`` and prints the fallback path.

        Counterexample: do not call :meth:`emit` from here, which would recurse
        into the same failing journal.
        """
        alerts: List[Dict[str, Any]] = []
        if self.journal is not None:
            self.journal.flush_pending()
            alerts = self.journal.drain_alerts()
            for alert in alerts:
                self._log_text(
                    "TIER-WARNING-AUDIT_WRITE_FAILED: %s (%s); records retained for fallback %s"
                    % (alert.get("code"), alert.get("message"), alert.get("fallback"))
                )
        return alerts

    def summary(self) -> Dict[str, Any]:
        """Counts and the affected-output/review picture for a final report.

        Example: ``summary()["outcomes"]`` lets a report state how many events
        were recovered, degraded or exhausted.

        Counterexample: counts alone are not a summary of consequences; the
        report also lists affected outputs and review needs.
        """
        counts: Dict[str, int] = {}
        outputs: List[str] = []
        review: List[str] = []
        for record in self.records:
            counts[record.outcome] = counts.get(record.outcome, 0) + 1
            for path in record.affected_outputs:
                if path not in outputs:
                    outputs.append(path)
            if record.needs_review:
                review.append(record.code)
        return {
            "events": len(self.records),
            "outcomes": counts,
            "affected_outputs": outputs,
            "review_codes": sorted(set(review)),
            "fail_tier": TIER_NAMES[self.policy.fail_tier],
            "fail_tier_rank": self.policy.fail_tier,
        }

    def _log_text(self, line: str) -> None:
        try:
            self.logger(line)
        except Exception:  # a logger must never break the diagnostic path
            pass

    def _log(self, record: RecoveryRecord) -> None:
        try:
            line = record.to_dict()["formatted"]
        except Exception:  # a malformed record must not break logging
            return
        self._log_text(line)


# ---------------------------------------------------------------------------
# Rendering helpers shared by both repositories
# ---------------------------------------------------------------------------


def recovery_summary_line(records: Sequence[RecoveryRecord]) -> str:
    """A concise one-line summary of recovery outcomes and review needs.

    Example: ``"3 recovery event(s): 1 degraded, 1 exhausted, 1 recovered; 2
    event(s) require human review."``

    Counterexample: "recovery succeeded" is not acceptable when any event is
    degraded or exhausted.
    """
    counts: Dict[str, int] = {}
    for record in records:
        counts[record.outcome] = counts.get(record.outcome, 0) + 1
    parts = ", ".join("%d %s" % (count, outcome) for outcome, count in sorted(counts.items()))
    review = sum(1 for record in records if record.needs_review)
    return "%d recovery event(s): %s; %d event(s) require human review." % (
        len(records),
        parts or "none",
        review,
    )


def render_commit_section(
    records: Iterable[Any],
    *,
    heading: str = "Recovery (diagnostics, substitutions and omissions)",
) -> str:
    """Render the commit-message recovery section for generated Git commits.

    Accepts :class:`RecoveryRecord` objects or their JSON dictionaries, so a
    later process can render records from the run's journal.  Returns an empty
    string when there are no records, so a clean run's message is unchanged.

    Example: a commit after a failed commit attempt and a skipped test check
    gains a section listing both and what the committed change set omits.

    Counterexample: never render "all checks passed" here; a skipped check is
    stated as skipped even when the commit itself succeeded.
    """
    items = [_coerce_record(item) for item in (records or ())]
    items = [item for item in items if item is not None]
    if not items:
        return ""
    lines = ["", "%s" % heading, ""]
    lines.append(
        "The pipeline recorded %d diagnostic recovery event(s) relevant to this commit. "
        "Read this section before relying on the committed change set."
        % len(items)
    )
    lines.append("")
    lines.append(recovery_summary_line(items))
    lines.append("")
    for index, record in enumerate(items, 1):
        lines.append(record.to_markdown(index=index))
        lines.append("")
    affected = sorted({path for record in items for path in record.affected_outputs})
    if affected:
        lines.append("Affected outputs: %s" % ", ".join(affected))
        lines.append("")
    review = sorted({record.code for record in items if record.needs_review})
    lines.append(
        "Human review required for: %s"
        % (", ".join(review) if review else "no recovery event above")
    )
    return "\n".join(lines).rstrip() + "\n"


def render_run_markdown(
    run_id: str,
    *,
    status: str,
    records: Iterable[Any],
    started_at: str = "",
    finished_at: str = "",
    command: str = "",
    configuration: Optional[Mapping[str, Any]] = None,
    summary: Optional[Mapping[str, Any]] = None,
    empty_text: str = "No recovery events were recorded for this run.",
) -> str:
    """Render one run's self-contained markdown section for a recovery report.

    Example: ``paper-refine`` renders this under each run heading in
    ``<root>/RECOVERY.md`` with status, configuration, events and a summary.

    Counterexample: omitting the status would make an interrupted or
    threshold-terminated run look like a completed one.
    """
    raw_items = list(records or ())
    coerced = [_coerce_record(item) for item in raw_items]
    items = [item for item in coerced if item is not None]
    malformed = [raw for raw, item in zip(raw_items, coerced) if item is None]
    # The run id is caller/CLI supplied; collapse line breaks and render it as
    # a code span whose fence is longer than any backtick run in the value, so
    # it cannot forge a heading or an inline link.
    safe_run_id = redact_text(_one_line(run_id))
    canonical_status, status_detail = normalize_status(status)
    canonical_status, status_detail = _reconcile_run_status(
        canonical_status,
        status_detail,
        _records_need_review(raw_items) or _records_need_review(items)
        or _summary_needs_review(summary),
    )
    lines = [
        "## Run %s" % _inline_code(safe_run_id),
        "",
        "Status: **%s**" % _one_line(canonical_status),
    ]
    if status_detail:
        lines.append(
            "Status detail: %s"
            % _inline_code(redact_text(_one_line(status_detail)))
        )
    safe_started = (
        _one_line(redact_text(started_at)) if started_at else "not recorded"
    )
    safe_finished = (
        _one_line(redact_text(finished_at)) if finished_at else "not recorded"
    )
    safe_command = _inline_code(
        _one_line(redact_text(command or "not recorded"))
    )
    lines = lines + [
        "",
        "- Started: %s" % safe_started,
        "- Finished: %s" % safe_finished,
        "- Command: %s" % safe_command,
    ]
    config = _json_safe(redact_value(dict(configuration or {})))
    if config:
        lines.append(
            "- Configuration: %s"
            % _inline_code(json.dumps(config, sort_keys=True))
        )
    lines.append("")
    if malformed:
        lines.extend([
            "%d malformed recovery event(s) could not be rendered; inspect the journal."
            % len(malformed),
            "",
        ])
        if _records_need_review(malformed):
            lines.extend(["The malformed recovery events require human review.", ""])
    if not raw_items:
        lines.extend([empty_text, ""])
    if items:
        lines.append("### Summary")
        lines.append("")
        lines.append(recovery_summary_line(items))
        lines.append("")
        outcomes: Dict[str, int] = {}
        for item in items:
            outcomes[item.outcome] = outcomes.get(item.outcome, 0) + 1
        lines.append(
            "Outcomes: %s"
            % ", ".join("%s=%d" % (name, count) for name, count in sorted(outcomes.items()))
        )
        affected = sorted({path for item in items for path in item.affected_outputs})
        if affected:
            lines.append("Affected outputs: %s" % ", ".join(affected))
        review = sorted({item.code for item in items if item.needs_review})
        lines.append(
            "Human review needed for: %s" % (", ".join(review) if review else "no event")
        )
        # A review flag without a checklist makes the reader re-read every
        # record.  The checklist names the concrete things to look at: the
        # omissions the record declared and the gaps it left in its own audit.
        checklist = sorted(
            {
                "look at: %s" % gap
                for item in items
                for gap in audit_gaps(item)
            }
            | {
                "omission: %s" % omission
                for item in items
                if item.needs_review
                for omission in item.omissions
            }
        )
        if checklist:
            lines.extend(
                ["", "### Review checklist", ""]
                + ["- %s" % entry for entry in checklist]
            )
        lines.extend(["", "### Recovery events", ""])
        for index, item in enumerate(items, 1):
            lines.append(item.to_markdown(index=index))
            lines.append("")
    if summary:
        lines.extend(["### Run summary", "", "```json", json.dumps(_json_safe(redact_value(dict(summary))), indent=2, sort_keys=True), "```", ""])
    return "\n".join(lines).rstrip() + "\n"


def _coerce_record(item: Any) -> Optional[RecoveryRecord]:
    if isinstance(item, RecoveryRecord):
        return item
    if isinstance(item, Mapping):
        payload = dict(item)
        payload.pop("formatted", None)
        fields = {field.name for field in dataclasses.fields(RecoveryRecord)}
        try:
            return RecoveryRecord(
                **{key: value for key, value in payload.items() if key in fields}
            )
        except (TypeError, ValueError):
            # A hand-edited/older journal entry may be missing required fields;
            # one malformed record must not abort every other record's section.
            return None
    return None


#: Public names re-exported for consumers that only need the taxonomy.
__all__ = [
    "TIER_DEBUG",
    "TIER_INFO",
    "TIER_WARNING",
    "TIER_ERROR",
    "TIER_CRITICAL",
    "TIER_NAMES",
    "TIER_RANKS",
    "DEFAULT_FAIL_TIER",
    "THRESHOLD_EXIT_CODE",
    "OUTCOMES",
    "RecoveryPolicyError",
    "FailTierError",
    "ThresholdExceeded",
    "ReportWriteError",
    "tier_rank",
    "tier_name",
    "parse_fail_tier",
    "fail_tier_help",
    "diagnostic_code",
    "format_diagnostic",
    "normalize_status",
    "review_required",
    "audit_gaps",
    "redact_value",
    "redact_text",
    "Diagnostic",
    "RecoveryRecord",
    "new_run_id",
    "RecoveryJournal",
    "MarkdownReport",
    "FailurePolicy",
    "threshold_failure_message",
    "RecoveryResult",
    "RecoveryController",
    "record_sequence",
    "recovery_summary_line",
    "render_commit_section",
    "render_run_markdown",
]
