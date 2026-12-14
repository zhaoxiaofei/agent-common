"""Endpoint URLs: parsing, credential splitting and record redaction.

An endpoint URL is the one place a credential can hide in plain sight: userinfo,
a query parameter, a fragment.  These functions split the secret out for the
lived request, reject an endpoint that carries one, and redact the URL for the
patches, argv and records that persist it.  They live beside ``redaction`` rather
than inside the 4,500-line runtime so a provider module can use them without the
runtime's catalog state.

Errors go through ``errors.config_error`` so a host that rebinds
``model_runtime.ConfigError`` (GDP does) still catches them.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any, List, Tuple

from .errors import config_error
from .redaction import credential_key as _credential_key_impl
from .redaction import query_pairs as _query_pairs_impl


def _credential_key(name: Any) -> bool:
    """Whether a query key looks like it carries a credential (shared predicate)."""
    return _credential_key_impl(name)


def _query_pairs(query: str) -> list:
    """Parse a query string, also treating ``;`` as a separator (shared predicate)."""
    return _query_pairs_impl(query)


def _secret_query_key(name: str) -> bool:
    """Backward-compatible spelling of the credential predicate for query names."""
    return _credential_key(name)


def _textual_authority(text: str) -> str:
    """The authority-like component of an unparsable URL-shaped string.

    A normal value puts the authority directly after the scheme separator, but
    a malformed form may carry it after one extra slash (``http:/user@host/v1``)
    or after the empty authority of ``http:///user@host/v1``.  The userinfo is
    still the first ``@``-bearing component before the path, so look one
    segment further when the first one has no ``@``.
    """
    head = str(text or "").split("#", 1)[0].split("?", 1)[0]
    rest = head
    if "://" in rest:
        rest = rest.split("://", 1)[1]
    elif rest.startswith("//"):
        rest = rest[2:]
    rest = rest.lstrip("/")
    authority = rest.split("/", 1)[0]
    if "@" in authority:
        return authority
    # Only a malformed authority (empty, or a stray scheme prefix such as
    # ``http:`` from ``http:/user@host/v1``) spills its userinfo into the next
    # segment.  A normal authority followed by a path containing ``@`` is a
    # path character, not userinfo.
    scheme_prefix = re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:$", authority)
    if "/" in rest and (not authority or scheme_prefix is not None):
        tail = rest.split("/", 1)[1]
        segment = tail.split("/", 1)[0]
        if "@" in segment:
            return segment
    return authority

def _safe_endpoint_text(text: str) -> str:
    """Strip a URL-shaped string's authority userinfo, query and fragment.

    Used when the value cannot be parsed as an absolute HTTP(S) URL (a malformed
    or scheme-relative ``PAPER_*_BASE_URL``).  The generated patch/argv/
    environment are persisted artifacts, so the credential-bearing part must be
    removed textually rather than returned verbatim.  The textual authority
    finder also covers malformed ``http:///user:pw@host/v1`` and
    ``http:/user:pw@host/v1`` forms that ``urlsplit`` cannot represent.
    """
    safe = str(text or "").split("#", 1)[0].split("?", 1)[0]
    prefix = ""
    rest = safe
    if "://" in rest:
        scheme, _, rest = rest.partition("://")
        prefix = scheme + "://"
        # An extra slash is only part of the malformed credential spelling
        # (``http:///user:pw@host/v1``); ``https:///v1`` with no userinfo must
        # keep its shape.
        stripped = rest.lstrip("/")
        if "@" in stripped.split("/", 1)[0]:
            rest = stripped
    elif rest.startswith("//"):
        prefix = "//"
        rest = rest[2:]
    authority, separator, tail = rest.partition("/")
    if "@" in authority:
        authority = authority.rsplit("@", 1)[-1]
    else:
        scheme_prefix = re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:$", authority)
        if "@" in tail.split("/", 1)[0] and (
            not authority or scheme_prefix is not None
        ):
            segment, next_separator, remainder = tail.partition("/")
            tail = segment.rsplit("@", 1)[-1] + next_separator + remainder
    # The path is part of the persisted patch/argv/record too: a credential
    # assignment such as ``/v1/api_key=SECRET`` must be scrubbed there as well.
    tail = _redact_free_text_credentials(tail)
    return prefix + authority + separator + tail

def _textual_userinfo_is_credential(text: str) -> bool:
    """Whether textual userinfo in ``text`` is credential-shaped.

    A plain ``@`` is not enough: ``meta-llama@3-8b`` is a legal model id and
    ``user@host`` is an e-mail address, so only a colon-password spelling
    (``user:pw@host``) or a value that is URL-shaped (``//user@host`` or
    ``http:/user@host``) names endpoint userinfo.  A bare-username gateway
    token is still split out by :func:`split_endpoint_credentials`; this
    predicate only decides whether a persisted model label must be redacted.
    """
    value = str(text or "")
    authority = _textual_authority(value)
    if "@" not in authority:
        return False
    userinfo = authority.rsplit("@", 1)[0]
    if ":" in userinfo:
        return True
    return (
        value.startswith("//")
        or "://" in value
        or re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:/", value) is not None
    )

def _carries_unparsed_credential(text: str) -> bool:
    """Detect userinfo/credential query textually when ``urlsplit`` fails."""
    value = str(text or "")
    without_fragment, _separator, fragment = value.partition("#")
    _before_query, _, query = without_fragment.partition("?")
    if _textual_userinfo_is_credential(without_fragment):
        return True
    # A fragment is not sent by the generated patch, but it is still part of
    # the persisted record/repr value.  ``foo#api_key=SECRET`` parsed as a
    # scheme-less path and the old predicate dropped the fragment before
    # scanning it, so the secret reached to_record() and dsh_patch_text().
    for candidate in (query, fragment):
        if candidate and any(
            _credential_key(key) for key, _value in _query_pairs(candidate)
        ):
            return True
    return False

def _usable_textual_authority(authority: str) -> bool:
    """Whether a scheme-less authority names a host a client could use."""
    try:
        parsed = urllib.parse.urlsplit("//" + authority)
        host = parsed.hostname
        # ``port`` raises for a malformed port; it is not a secret carrier.
        parsed.port
    except ValueError:
        return False
    return bool(host)

def _textual_endpoint_secret(text: str) -> str:
    """The userinfo/query secret of an unparsable endpoint, or ``""``.

    Used by ``split_endpoint_credentials`` for a scheme-less form such as
    ``user:pw@host/v1`` that ``urlsplit`` reads as scheme ``user`` with no
    netloc, and for the malformed ``http:///user:pw@host/v1`` spelling.  A
    value whose authority is not usable (for example the unparsable host
    ``[bad``) keeps the documented empty-secret result: there is no endpoint to
    carry the credential to.  A bare username (``TOKEN@host``) is the secret
    too: the previous split silently dropped it and sent an unauthenticated
    request.
    """
    before_query = str(text or "").split("#", 1)[0]
    _head, _, query = before_query.partition("?")
    authority = _textual_authority(before_query)
    if "@" in authority:
        if not _usable_textual_authority(authority):
            return ""
        userinfo = authority.rsplit("@", 1)[0]
        _user, separator, password = userinfo.partition(":")
        if separator:
            return urllib.parse.unquote(password)
        # A username-only userinfo is the credential (for example a gateway
        # bearer token written as ``https://TOKEN@host/v1``).
        return urllib.parse.unquote(userinfo)
    if query:
        for key, value in _query_pairs(query):
            if _secret_query_key(key):
                return value
    return ""

_DIAGNOSTIC_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]+")

#: One ``key=value`` / ``key: value`` assignment in free text (``api_key=...``,
#: ``"client_secret": "..."`` or ``Authorization: Bearer ...``).  Which keys
#: are credentials is decided by the same :func:`_credential_key` predicate the
#: query splitter and the endpoint validator use, so a spelling cannot be a
#: secret in one path and ordinary text in another.
_FREE_TEXT_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![\w.-])"
    r"(?:(?P<quote>[\"'])(?P<quoted>[^\"'\n]{1,80})(?P=quote)"
    r"|(?P<key>[A-Za-z0-9_.-]{1,80}))"
    # Horizontal whitespace only: a separator must not swallow a newline and
    # let an empty value mask the next line's ordinary text.
    r"(?P<sep>[ \t]*[:=][ \t]*)"
)

#: The scalar value that follows a free-text assignment key.
_FREE_TEXT_VALUE_RE = re.compile(
    r"(?i)(?:(?:bearer|basic)\s+)?"
    r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s,;}{]+)"
)

#: An ``Authorization`` header's value is the whole credential regardless of scheme
#: (``Digest``, ``Negotiate``, ``AWS4-HMAC-SHA256``, ...).  A quoted value
#: (a JSON string or a quoted log field) is escape-aware and consumed up to its
#: closing quote so trailing fields and JSON syntax survive; an unquoted header
#: value consumes the rest of the line.
_AUTHORIZATION_VALUE_RE = re.compile(
    r"""(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|[^\n]+)"""
)


def _authorization_key(key: str) -> bool:
    """Whether a key names an ``Authorization`` header (including suffixes)."""
    compacted = "".join(
        character for character in str(key or "").lower() if character.isalnum()
    )
    return compacted.endswith("authorization")

def _redact_free_text_credentials(text: str) -> str:
    """Mask credential assignments in a free-text model id or message.

    Example: ``_redact_free_text_credentials("x client_secret=abc")`` returns
    ``"x client_secret=<redacted>"``.

    Counterexample: ``max_tokens=512`` is a generation counter, not a
    credential; the name is not credential-shaped and stays readable.
    """
    rendered = str(text)
    pieces: List[str] = []
    position = 0
    while True:
        match = _FREE_TEXT_ASSIGNMENT_RE.search(rendered, position)
        if match is None:
            pieces.append(rendered[position:])
            return "".join(pieces)
        pieces.append(rendered[position : match.end()])
        key = match.group("quoted") or match.group("key")
        if _credential_key(key) or _authorization_key(key):
            if _authorization_key(key):
                value = _AUTHORIZATION_VALUE_RE.match(rendered, match.end())
            else:
                value = _FREE_TEXT_VALUE_RE.match(rendered, match.end())
            if value is not None:
                value_text = value.group(0)
                if (
                    value_text[:1] in ("'", '"')
                    and value_text[-1:] == value_text[:1]
                ):
                    value_text = "%s<redacted>%s" % (value_text[0], value_text[0])
                else:
                    # An unquoted assignment inside a quoted JSON string
                    # swallowed the closing quote; keep trailing quotes so the
                    # surrounding syntax survives.
                    trailing = ""
                    while value_text and value_text[-1] in ("'", '"'):
                        trailing = value_text[-1] + trailing
                        value_text = value_text[:-1]
                    value_text = "<redacted>" + trailing
                pieces.append(value_text)
                position = value.end()
                continue
        position = match.end()

#: A Bearer/Basic token pasted as a bare string (``Bearer SECRET123``).
_BEARER_TOKEN_RE = re.compile(
    r"(?i)\b(bearer|basic)\s+([A-Za-z0-9._~+/=-]{6,})"
)

def _redact_bearer_token(match: "re.Match[str]") -> str:
    """Mask a credential-shaped Bearer/Basic token, never ordinary prose."""
    token = match.group(2)
    prose_word = token.isalpha() and token.islower()
    if match.group(1).lower() == "bearer" and not prose_word:
        # "Bearer" names a credential scheme far more often than an English
        # adjective, so a non-lowercase word after it is treated as a token.
        # This is the same rule as recovery._redact_bearer: a short alphabetic
        # or all-uppercase token must not leak from a prep-object repr when the
        # recovered report already masks it.
        return "%s <redacted>" % match.group(1)
    credential_shaped = (
        any(not character.isalnum() for character in token)
        or any(character.isdigit() for character in token)
        or (_credential_key(token) and not token.islower())
        or (len(token) >= 16 and not (token.islower() or token.isupper()))
    )
    if not credential_shaped:
        return match.group(0)
    return "%s <redacted>" % match.group(1)

def split_endpoint_credentials(url: str) -> Tuple[str, str]:
    """Split a credential-bearing endpoint into (safe URL, secret).

    ``--agent-model`` accepts a URL whose userinfo or query string carries a
    gateway credential.  A child process's argv is world-readable, so the
    credential must not stay there.  The returned URL keeps the scheme, host,
    port, path, fragment and every non-secret query parameter (notably
    ``model=``); the first userinfo/query credential is returned for the
    documented ``PAPER_AGENT_MODEL_API_KEY`` channel.  A URL with no
    credential is returned unchanged with an empty secret.

    Example:
        ``split_endpoint_credentials("https://user:pw@host/v1?model=m")`` returns
        the safe URL plus ``"pw"``.

    Counterexample:
        A URL without a credential returns the URL unchanged and an empty secret;
        an empty secret is not an error.
    """
    text = str(url or "").strip()
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        # The URL is malformed (for example ``[bad``), but the caller's artifact
        # must still never receive the credential-bearing part.  Strip it
        # textually, mirroring endpoint_base's fallback.
        return _safe_endpoint_text(text), ""
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        # A scheme-relative (``//user:pw@host/v1``) or non-http(s) form cannot be
        # used as an endpoint, but it must not leak a credential or query secret
        # into the generated patch/argv/environment either.  A bare
        # ``user:pw@host/v1`` parses with scheme "user" and no netloc, so the
        # old ``endpoint_credentials`` check missed it and returned the raw
        # credential; detect it textually and carry the secret separately.
        secret = _textual_endpoint_secret(text)
        if secret or endpoint_credentials(text) or _carries_unparsed_credential(text):
            return _safe_endpoint_text(text), secret
        return text, ""
    secret = ""
    netloc = parsed.netloc
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        # Split at the first colon: a legal password may itself contain a
        # colon, and ``rsplit`` returned only its tail.  A bare username is
        # itself the credential (a gateway bearer token written as
        # ``https://TOKEN@host/v1``); dropping it made the live request
        # unauthenticated while ``endpoint_credentials`` still reported a
        # credential.
        _user, separator, password = userinfo.partition(":")
        secret = password if separator else userinfo
        # Userinfo is percent-encoded in a URL; the live request needs the
        # decoded credential value.
        secret = urllib.parse.unquote(secret)
        netloc = host
    kept: list[Tuple[str, str]] = []
    if parsed.query:
        for key, value in _query_pairs(parsed.query):
            if _secret_query_key(key):
                if not secret:
                    secret = value
                continue
            kept.append((key, value))
    query = urllib.parse.urlencode(kept) if kept else ""
    fragment = parsed.fragment
    if fragment:
        # A fragment is never sent to the server, so a credential there cannot
        # authenticate anything -- but the URL itself is written to the patch,
        # the argv and the run record, so the secret must still be split out.
        fragment_pairs = _query_pairs(fragment)
        kept_fragment = []
        dropped = False
        for key, value in fragment_pairs:
            if _credential_key(key):
                if not secret:
                    secret = value
                dropped = True
                continue
            kept_fragment.append((key, value))
        if dropped:
            fragment = urllib.parse.urlencode(kept_fragment) if kept_fragment else ""
    path = _redact_free_text_credentials(parsed.path)
    return (
        urllib.parse.urlunsplit(
            (parsed.scheme, netloc, path, query, fragment)
        ),
        secret,
    )

def endpoint_credentials(url: str) -> str:
    """A short description of the credential a URL carries, or "".

    Userinfo (``user:secret@host``) and a credential-named query parameter are
    both rejected before a run: neither can be carried by the generated DSH
    patch (which has no query string), so the credential must be passed
    separately through ``--agent-model-api-key`` / the key environment.  Run
    records are redacted by ``to_record``; the rejection is about the live
    request, not about persisting the value.  A non-secret query parameter such
    as ``?model=`` stays allowed.

    Example:
        ``endpoint_credentials("https://host/v1?api_key=x")`` returns
        ``"query parameter 'api_key'"`` and ``"https://host/v1#api_key=x"``
        returns ``"fragment parameter 'api_key'"``.

    Counterexample:
        ``?model=x`` is not a credential and returns ``""``.
    """
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return ""
    if parsed.username is not None or parsed.password is not None:
        return "userinfo"
    # A malformed authority (``http:///user:pw@host/v1`` or
    # ``http:/user:pw@host/v1``) is not represented by ``urlsplit``, but it
    # still carries a credential that must be rejected/redacted.  Only consult
    # the textual fallback when there is no parsed authority: for a well-formed
    # URL an ``@`` in the first path segment is a path character, not userinfo.
    if not parsed.netloc and _textual_userinfo_is_credential(str(url or "")):
        return "userinfo"
    for key, _value in _query_pairs(parsed.query):
        if _credential_key(key):
            return "query parameter %r" % key
    for key, _value in _query_pairs(parsed.fragment):
        if _credential_key(key):
            return "fragment parameter %r" % key
    return ""

def _stored_endpoint_problem(url: str) -> str:
    """A short reason a catalog ``base_url`` is unusable, or ``""``.

    Defined before the import-time catalog load; the public
    :func:`endpoint_base` is declared later in this module and cannot be called
    there yet.  Non-http and scheme-relative values remain importable: a
    checkout may carry a legacy catalog value that the credential scrub must
    still handle (see ``test_a_non_http_catalog_base_url_imports_credential_free``),
    so only a value with no host or an invalid port is rejected here.
    """
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        return str(exc)
    if not host:
        return "not a URL with a host"
    if port is not None and not 0 < port <= 65535:
        return "invalid port %d" % port
    return ""

def redact_endpoint_url(url: str) -> str:
    """The endpoint URL safe to persist: no userinfo, query or fragment.

    ``--agent-model`` accepts an arbitrary OpenAI-compatible URL, and a caller may put an API
    key in its query string. Persisting that value verbatim contradicted ``to_record``'s
    "secret-free shape" contract and the CLI's promise that endpoint credentials are not
    written into the run record. The live selection keeps the raw URL; only the recorded copy
    is stripped.

    Example:
        ``redact_endpoint_url("https://user:secret@host/v1?api_key=x")`` returns
        ``"https://host/v1"``.

    Counterexample:
        It is for records, not live requests; using the redacted URL would drop the
        credential and the query.
    """
    text = str(url or "").strip()
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return _safe_endpoint_text(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        # A scheme-relative, non-http or host-less URL still may carry
        # userinfo/query credentials; the textual fallback removes them.
        return _safe_endpoint_text(text)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    path = _redact_free_text_credentials(parsed.path)
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, "", ""))

def endpoint_base(url: str) -> str:
    """The provider base URL for a chat-completions endpoint.

    ``https://host/v1/chat/completions`` -> ``https://host/v1``; DSH appends
    ``/chat/completions`` itself.  Query/fragment are dropped, but a ``model=``
    query parameter is preserved as the model name by :func:`endpoint_query_model`.

    URL userinfo is stripped: the base URL is written verbatim into every stage's
    ``dsh_model_patch.yml``, so keeping ``user:password@`` there persisted a credential in an
    agent-readable artifact.  Endpoint credentials belong in ``--agent-model-api-key`` (or the
    provider environment variable), which the generated patch references by name.

    Example:
        ``endpoint_base("https://host/v1/chat/completions")`` returns
        ``"https://host/v1"``.

    Counterexample:
        A URL with no host or a non-http scheme raises ``ConfigError``; it does not
        return the input unchanged.
    """
    text = str(url or "").strip()
    try:
        safe = redact_endpoint_url(text)
    except ValueError:
        # ``urlsplit`` cannot parse some malformed URLs (an unmatched ``[``
        # raises "Invalid IPv6 URL"), and the redactor uses it too.  Strip the
        # credential-bearing parts textually so the ConfigError below stays
        # credential-free and the documented exception type is preserved.
        safe = text.split("#", 1)[0].split("?", 1)[0]
        if "://" in safe:
            scheme, _, remainder = safe.partition("://")
            safe = scheme + "://" + remainder.rsplit("@", 1)[-1]
    try:
        parsed = urllib.parse.urlsplit(text)
        host = parsed.hostname
    except ValueError:
        raise config_error(
            "--agent-model endpoint %r is not an http(s) URL with a host" % safe
        ) from None
    if parsed.scheme not in ("http", "https") or not host:
        raise config_error(
            "--agent-model endpoint %r is not an http(s) URL with a host" % safe
        )
    try:
        # ``parsed.port`` must stay outside the host-validation try above: its
        # ValueError describes an invalid port, not a host-less URL, and used
        # to make the dedicated branch below unreachable.
        port = parsed.port
    except ValueError as exc:
        raise config_error(
            "--agent-model endpoint %r has an invalid port: %s" % (safe, exc)
        ) from None
    if port is not None and not 0 < port <= 65535:
        raise config_error(
            "--agent-model endpoint %r has an invalid port: %d" % (safe, port)
        )
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
        # A path such as /v1//chat/completions leaves the separator slash
        # behind; a base ending in "/" makes DSH request //chat/completions.
        path = path.rstrip("/")
    path = _redact_free_text_credentials(path)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, "", ""))

def endpoint_query_model(url: str) -> str:
    """The ``model=`` query value of an endpoint URL, or ``""``.

    The value is a hint for the provider model id; ``--agent-model-name`` (or
    an explicit raw model) still wins elsewhere.

    Example:
        ``endpoint_query_model("https://host/v1?model=qwen")`` returns
        ``"qwen"``.

    Counterexample:
        A malformed URL or a missing ``model`` key returns ``""``; this helper
        does not raise for a bad URL.
    """
    try:
        query = urllib.parse.urlsplit(str(url)).query
    except ValueError:
        return ""
    # Every other endpoint parser treats ``;`` as a query separator; using
    # ``parse_qs`` here kept ``model=x;api_key=SECRET`` as one value and
    # exported the credential as the model id.
    for key, value in _query_pairs(query):
        if key == "model":
            return str(value).strip()
    return ""
