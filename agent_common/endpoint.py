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

from . import redaction as _redaction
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
    """The authority-like component of an unparsable URL-shaped string."""
    return _redaction._textual_authority(text)

_DIGITS_RE = re.compile(r"^[0-9]+$")


def _authority_credential_reason(
    authority: str, *, userinfo_hint: bool = False
) -> str:
    """Why an authority without parsed userinfo is credential-shaped, or ``""``."""
    text = str(authority or "")
    if not text:
        return ""
    if "@" in text:
        return "userinfo"
    if "=" in text:
        key_part, _separator, _value_part = text.partition("=")
        if _credential_key(key_part) or _authorization_key(key_part):
            return "authority carries a credential"
        redacted, found = _redaction._replace_assignments(
            text, _credential_key, _authorization_key, collect=True
        )
        if found or redacted != text:
            return "authority carries a credential"
    if ":" in text and not text.startswith("["):
        host_part, _separator, port_text = text.rpartition(":")
        if (
            host_part
            and not _DIGITS_RE.match(port_text)
            and (
                userinfo_hint
                or _credential_key(host_part)
                or _authorization_key(host_part)
            )
        ):
            return "userinfo"
    return ""


def _scrub_authority(
    authority: str, *, extract: bool = False, userinfo_hint: bool = False
) -> Tuple[str, List[str]]:
    """Strip credential-shaped authority text and return extracted secrets."""
    text = str(authority or "")
    secrets: List[str] = []
    if "@" in text:
        userinfo, _at, text = text.rpartition("@")
        if extract and userinfo:
            user, separator, password = userinfo.partition(":")
            secret = password if separator else userinfo
            if secret:
                secrets.append(urllib.parse.unquote(secret))
    if "=" in text:
        cleaned, found = _redaction._redact_path_and_extract(
            "/" + text, _credential_key, _authorization_key
        )
        if cleaned != "/" + text:
            if extract:
                secrets.extend(item for item in found if item)
            text = cleaned[1:] if cleaned.startswith("/") else cleaned
    if ":" in text and not text.startswith("["):
        host_part, _separator, port_text = text.rpartition(":")
        if (
            host_part
            and not _DIGITS_RE.match(port_text)
            and (
                userinfo_hint
                or _credential_key(host_part)
                or _authorization_key(host_part)
            )
        ):
            if extract:
                user, separator, password = text.partition(":")
                secret = password if separator else user
                if secret:
                    secrets.append(urllib.parse.unquote(secret))
            text = ""
    return text, secrets


def _safe_endpoint_text(text: str) -> str:
    """Strip a URL-shaped string's authority userinfo, query and fragment.

    Used when the value cannot be parsed as an absolute HTTP(S) URL (a malformed
    or scheme-relative ``PAPER_*_BASE_URL``).  The generated patch/argv/
    environment are persisted artifacts, so the credential-bearing part must be
    removed textually rather than returned verbatim.  The textual authority
    finder also covers malformed ``http:///user:pw@host/v1`` and
    ``http:/user:pw@host/v1`` forms that ``urlsplit`` cannot represent.
    """
    raw_text = str(text or "")
    safe = raw_text.split("#", 1)[0].split("?", 1)[0]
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
    if authority:
        # A scheme-less value has no authority/path boundary, so a root
        # credential assignment such as ``api_key=SECRET`` or malformed
        # userinfo sits in the first segment that looks like the authority.
        # Preserve a legitimate host:port pair such as ``auth:8080``.
        authority_had_at = "@" in authority
        cleaned_authority, _ = _scrub_authority(
            authority,
            userinfo_hint="@" in raw_text and not authority_had_at,
        )
        authority = cleaned_authority
    # The path is part of the persisted patch/argv/record too: a credential
    # assignment such as ``/v1/api_key=SECRET`` must be scrubbed there as well.
    # Remove the credential segment (including percent-encoded spellings)
    # instead of leaving a literal ``<redacted>`` in a live base URL.
    if separator and tail:
        cleaned = _redaction._redact_path_credentials(
            "/" + tail, _credential_key, _authorization_key
        )
        tail = cleaned[1:] if cleaned.startswith("/") else cleaned
        if not tail:
            separator = ""
    return prefix + authority + separator + tail

def _textual_userinfo_is_credential(text: str) -> bool:
    """Whether textual userinfo in ``text`` is credential-shaped."""
    return _redaction._is_credential_userinfo(text)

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
        if not candidate:
            continue
        for key, value in _query_pairs(candidate):
            decoded_key = _redaction._decode_repeated(key)
            decoded_value = _redaction._decode_repeated(value)
            if decoded_key is None or decoded_value is None:
                return True
            if _credential_key(key) or _credential_key(decoded_key):
                return True
            if value and _redaction._redact_value_text(
                value, _credential_key, _authorization_key
            ) != value:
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
    """The userinfo/query/fragment secret of an unparsable endpoint, or ``""``.

    Used by ``split_endpoint_credentials`` for a scheme-less form such as
    ``user:pw@host/v1`` that ``urlsplit`` reads as scheme ``user`` with no
    netloc, and for the malformed ``http:///user:pw@host/v1`` spelling.  A
    value whose authority is not usable (for example the unparsable host
    ``[bad``) keeps the documented empty-secret result: there is no endpoint to
    carry the credential to.  A bare username (``TOKEN@host``) is the secret
    too: the previous split silently dropped it and sent an unauthenticated
    request.
    """
    raw = str(text or "")
    fragment = raw.partition("#")[2]
    before_query = raw.split("#", 1)[0]
    _head, _, query = before_query.partition("?")
    authority = _textual_authority(before_query)
    if "@" in authority and _textual_userinfo_is_credential(before_query):
        if not _usable_textual_authority(authority):
            return ""
        userinfo = authority.rsplit("@", 1)[0]
        _user, separator, password = userinfo.partition(":")
        if separator:
            return urllib.parse.unquote(password)
        # A username-only userinfo is the credential (for example a gateway
        # bearer token written as ``https://TOKEN@host/v1``).
        return urllib.parse.unquote(userinfo)
    for component in (query, fragment):
        if not component:
            continue
        for key, value in _query_pairs(component):
            decoded_key = _redaction._decode_repeated(key)
            decoded_value = _redaction._decode_repeated(value)
            if decoded_key is None or decoded_value is None:
                return decoded_value or value
            if _secret_query_key(key) or _secret_query_key(decoded_key):
                return decoded_value or value
            found_key = _component_secret(key)
            if found_key:
                return found_key
            found_value = _component_secret(value)
            if found_value:
                return found_value
    return ""

def _embedded_value_secret(value: str) -> str:
    """The first credential assignment embedded in a non-secret query value."""
    text = str(value or "")
    if not text:
        return ""
    decoded = _redaction._decode_repeated(text)
    if decoded is not None:
        text = decoded
    redacted, secrets = _redaction._replace_assignments(
        text, _credential_key, _authorization_key, collect=True
    )
    if redacted == text:
        return ""
    return secrets[0] if secrets else ""


def _first_embedded_query_secret(component: str) -> str:
    """The first secret embedded in a query/fragment parameter value."""
    for _key, value in _query_pairs(component):
        found = _component_secret(value)
        if found:
            return found
    return ""


def _component_secret(value: str) -> str:
    """The credential carried inside one query/fragment key or value, or ``""``."""
    text = str(value or "")
    if not text:
        return ""
    if (
        _redaction._redact_value_text(
            text, _credential_key, _authorization_key
        )
        == text
    ):
        return ""
    found = _embedded_value_secret(text)
    if found:
        return found
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        parsed = None
    if (
        parsed is not None
        and parsed.scheme in ("http", "https")
        and parsed.netloc
        and "@" in parsed.netloc
    ):
        userinfo = parsed.netloc.rpartition("@")[0]
        user, separator, password = userinfo.partition(":")
        return urllib.parse.unquote(password if separator else userinfo)
    return _textual_endpoint_secret(text) or text

_DIAGNOSTIC_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]+")

#: Shared free-text assignment and Authorization matchers.
_FREE_TEXT_ASSIGNMENT_RE = _redaction._ASSIGNMENT_KEY_RE
_FREE_TEXT_VALUE_RE = _redaction._ASSIGNMENT_VALUE_RE
_AUTHORIZATION_VALUE_RE = _redaction._AUTHORIZATION_VALUE_RE
_BEARER_TOKEN_RE = _redaction._BEARER_TOKEN_RE


def _authorization_key(key: str) -> bool:
    """Whether a key names an ``Authorization`` header (including suffixes)."""
    return _redaction._authorization_key(key)


def _redact_free_text_credentials(text: str) -> str:
    """Mask credentials (assignments, URLs, CLI flags, tokens) in free text."""
    return _redaction._redact_value_text(
        text, _credential_key, _authorization_key
    )


def _redact_bearer_token(match: "re.Match[str]") -> str:
    """Mask a credential-shaped Bearer/Basic token, never ordinary prose."""
    return _redaction._redact_bearer_token(match, _credential_key)


def _split_query_component(
    component: str, secret: str
) -> Tuple[bool, str, str]:
    """Scrub one query/fragment component and return ``(changed, text, secret)``."""
    if not component:
        return False, component, secret
    if not any(separator in component for separator in ("=", "&", ";")):
        scrubbed = _redaction._redact_value_text(
            component, _credential_key, _authorization_key
        )
        if scrubbed == component:
            return False, component, secret
        if not secret:
            secret = _component_secret(component) or component
        return True, scrubbed, secret
    pairs = _query_pairs(component)
    if not pairs:
        scrubbed = _redaction._redact_value_text(
            component, _credential_key, _authorization_key
        )
        if scrubbed == component:
            return False, component, secret
        if not secret:
            secret = _component_secret(component) or component
        return True, scrubbed, secret
    kept = []
    changed = False
    for key, value in pairs:
        decoded_key = _redaction._decode_repeated(key)
        decoded_value = _redaction._decode_repeated(value)
        if decoded_key is None or decoded_value is None:
            changed = True
            if not secret:
                secret = _embedded_value_secret(value) or value
            continue
        if _secret_query_key(key) or _secret_query_key(decoded_key):
            changed = True
            if not secret:
                secret = decoded_value or value
            continue
        scrubbed_key = _redaction._redact_value_text(
            key, _credential_key, _authorization_key
        )
        if scrubbed_key != key:
            changed = True
            if not secret:
                secret = _component_secret(key) or key
        scrubbed_value = _redaction._redact_value_text(
            value, _credential_key, _authorization_key
        )
        if scrubbed_value != value:
            changed = True
            if not secret:
                secret = _component_secret(value) or value
        kept.append((scrubbed_key, scrubbed_value))
    if not changed:
        return False, component, secret
    return True, (urllib.parse.urlencode(kept) if kept else ""), secret


def split_endpoint_credentials(url: str) -> Tuple[str, str]:
    """Split a credential-bearing endpoint into (safe URL, secret).

    ``--agent-model`` accepts a URL whose userinfo or query string carries a
    gateway credential.  A child process's argv is world-readable, so the
    credential must not stay there.  The returned URL keeps the scheme, host,
    port, path, fragment and every non-secret query parameter (notably
    ``model=``); the first userinfo, path or query/fragment credential
    (including one embedded in a non-secret parameter value) is returned for the
    documented ``PAPER_AGENT_MODEL_API_KEY`` channel.  A usable http(s) URL with
    no credential is returned unchanged with an empty secret; a non-http or
    scheme-relative URL is always sanitized.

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
        # Path credentials and credentials embedded in a non-secret query/fragment
        # value are sanitized and extracted here too, not returned verbatim.
        secret = _textual_endpoint_secret(text)
        if not secret:
            _path, path_secrets = _redaction._redact_path_and_extract(
                parsed.path, _credential_key, _authorization_key
            )
            if path_secrets:
                secret = path_secrets[0]
        if not secret:
            secret = (
                _first_embedded_query_secret(parsed.query)
                or _first_embedded_query_secret(parsed.fragment)
            )
        return _safe_endpoint_text(text), secret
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
    cleaned_netloc, netloc_secrets = _scrub_authority(
        netloc,
        extract=True,
        userinfo_hint="@" in text and "@" not in parsed.netloc,
    )
    if cleaned_netloc != netloc:
        netloc = cleaned_netloc
    if not secret and netloc_secrets:
        secret = netloc_secrets[0]
    query_changed, query, secret = _split_query_component(
        parsed.query, secret
    )
    fragment = parsed.fragment
    if fragment:
        # A fragment is never sent to the server, so a credential there cannot
        # authenticate anything -- but the URL itself is written to the patch,
        # the argv and the run record, so the secret must still be split out.
        _fragment_changed, fragment, secret = _split_query_component(
            fragment, secret
        )
    path, path_secrets = _redaction._redact_path_and_extract(
        parsed.path, _credential_key, _authorization_key
    )
    if not secret and path_secrets:
        secret = path_secrets[0]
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
    as ``?model=`` stays allowed; one whose value embeds a credential assignment
    (``?redirect=api_key=secret``) is reported and rejected too.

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
    authority_reason = _authority_credential_reason(
        parsed.netloc,
        userinfo_hint="@" in str(url or "") and "@" not in parsed.netloc,
    )
    if authority_reason:
        return authority_reason
    # A malformed authority (``http:///user:pw@host/v1`` or
    # ``http:/user:pw@host/v1``) is not represented by ``urlsplit``, but it
    # still carries a credential that must be rejected/redacted.  Only consult
    # the textual fallback when there is no parsed authority: for a well-formed
    # URL an ``@`` in the first path segment is a path character, not userinfo.
    if not parsed.netloc and _textual_userinfo_is_credential(str(url or "")):
        return "userinfo"
    for key, value in _query_pairs(parsed.query):
        decoded_key = _redaction._decode_repeated(key)
        decoded_value = _redaction._decode_repeated(value)
        if decoded_key is None or decoded_value is None:
            return "query parameter carries an unreadable credential"
        if _credential_key(key) or _credential_key(decoded_key):
            return "query parameter %r" % (decoded_key or key)
        redacted_key = _redaction._redact_value_text(
            key, _credential_key, _authorization_key
        )
        if redacted_key != key:
            return (
                "query parameter %r carries an embedded credential"
                % redacted_key
            )
        if value and _redaction._redact_value_text(
            value, _credential_key, _authorization_key
        ) != value:
            return "query parameter %r carries an embedded credential" % key
    for key, value in _query_pairs(parsed.fragment):
        decoded_key = _redaction._decode_repeated(key)
        decoded_value = _redaction._decode_repeated(value)
        if decoded_key is None or decoded_value is None:
            return "fragment parameter carries an unreadable credential"
        if _credential_key(key) or _credential_key(decoded_key):
            return "fragment parameter %r" % (decoded_key or key)
        redacted_key = _redaction._redact_value_text(
            key, _credential_key, _authorization_key
        )
        if redacted_key != key:
            return (
                "fragment parameter %r carries an embedded credential"
                % redacted_key
            )
        if value and _redaction._redact_value_text(
            value, _credential_key, _authorization_key
        ) != value:
            return "fragment parameter %r carries an embedded credential" % key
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
    netloc, _ = _scrub_authority(
        netloc, userinfo_hint="@" in text and "@" not in parsed.netloc
    )
    path = _redaction._redact_path_credentials(
        parsed.path, _credential_key, _authorization_key
    )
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
        if _authority_credential_reason(
            parsed.netloc,
            userinfo_hint="@" in text and "@" not in parsed.netloc,
        ):
            # The exception text quotes the port spelling, which for a
            # malformed userinfo authority such as ``user:pw?@host`` is the
            # password; keep the error credential-free.
            raise config_error(
                "--agent-model endpoint %r has an invalid port" % safe
            ) from None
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
    path = _redaction._redact_path_credentials(
        path, _credential_key, _authorization_key
    )
    # A credential-only path leaves the root "/" behind; a base ending in "/"
    # makes DSH request "//chat/completions", so strip it after redaction too.
    path = path.rstrip("/")
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    netloc, _ = _scrub_authority(
        netloc, userinfo_hint="@" in text and "@" not in parsed.netloc
    )
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, "", ""))

def endpoint_query_model(url: str) -> str:
    """The ``model=`` query value of an endpoint URL, or ``""``.

    The value is a hint for the provider model id; ``--agent-model-name`` (or
    an explicit raw model) still wins elsewhere.  A credential embedded in the
    value is redacted before it is returned.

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
            stripped = str(value).strip()
            return _redaction._redact_value_text(
                stripped, _credential_key, _authorization_key
            ).strip()
    return ""
