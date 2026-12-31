"""The one credential vocabulary and key predicate for the whole package.

``model_runtime``, ``recovery`` and ``llm_retry`` each used to carry their own
copy of the credential-name frozensets and of the predicate that reads them.
The copies drifted (``tokens`` was a credential in two modules and not in the
third, and the retry proxy did not split a dotted ``db.password`` key), so a
secret could be masked in one path and written to a log in another.  They now
import the data and the predicate from here.

The module is deliberately dependency-free: standard library only, no sibling
import, because a frozen copy of this package may be executed from a bare
directory.

Fail-closed behaviour
---------------------
``credential_names.json`` beside this module is the vocabulary.  If it cannot be
read, the module falls back to a small embedded set (the obvious spellings) and
records why in ``VOCABULARY_PROBLEM``; the shared ``check`` command fails on a
non-empty problem.  A missing file must never mean "nothing is a credential".

Example:
    ``credential_key("X-Amz-Signature")`` is ``True``; the compact spelling is in
    the JSON vocabulary.

Counterexample:
    ``credential_key("max_tokens")`` is ``False``: a generation counter is not a
    credential, and treating it as one would reject ordinary endpoints.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

def _host_validation_problem(host: str) -> str:
    """Why a host is not usable as a DNS/IPv6 name, or an empty string."""
    text = str(host or "")
    if any(
        character.isspace()
        or ord(character) < 0x20
        or ord(character) == 0x7F
        for character in text
    ):
        return "host contains whitespace or control characters"
    return ""


VOCABULARY_PATH = Path(__file__).with_name("credential_names.json")

#: The fail-closed vocabulary used when the JSON file cannot be read.  It holds
#: only spellings whose meaning is not in doubt, so a damaged install still
#: masks the common secret names instead of leaking them.
FAIL_CLOSED_NAMES = (
    "key",
    "apikey",
    "apikeys",
    "xapikey",
    "token",
    "tokens",
    "accesstoken",
    "accesstokens",
    "authtoken",
    "authtokens",
    "apitoken",
    "apitokens",
    "secret",
    "secrets",
    "secretkey",
    "secretkeys",
    "privatekey",
    "privatekeys",
    "clientsecret",
    "clientsecrets",
    "password",
    "passwords",
    "passwd",
    "passwds",
    "credential",
    "credentials",
    "authorization",
    "authorizations",
    "proxyauthorization",
    "authorizationcode",
    "authorizationcodes",
    "auth",
    "bearer",
    "accesskey",
    "accesskeys",
    "accesskeyid",
    "subscriptionkey",
    "signature",
    "signatures",
    "sig",
    "sigs",
    "cookie",
    "cookies",
    "refreshtoken",
    "refreshtokens",
    "sessiontoken",
    "sessiontokens",
    "idtoken",
    "idtokens",
    "jwt",
    "jwts",
    "sas",
    "sastoken",
    "sastokens",
    "ticket",
    "tickets",
    "xamzsignature",
    "xamzcredential",
    "xamzsecuritytoken",
    "xgoogsignature",
    "xgoogcredential",
    "xgoogsecuritytoken",
)

#: Suffixes that mark a credential after ``_`` normalisation.
FAIL_CLOSED_SUFFIXES = (
    "_key",
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_credential",
    "_credentials",
    "_authorization",
    "_auth",
    "_apikey",
    "_signature",
    "_sig",
    "_cookie",
)


def _key_text(name: Any) -> str:
    """A mapping key as text; bytes keys are decoded, not ``repr``-ed.

    ``str(b"api_key")`` is ``"b'api_key'"``, whose compact spelling misses the
    vocabulary and whose suffix is ``key'`` rather than ``_key``.  Decode
    bytes/bytearray keys with replacement so they use the same predicate as a
    text key.
    """
    if isinstance(name, (bytes, bytearray)):
        return bytes(name).decode("utf-8", "replace")
    return str(name or "")


def _compact(name: Any) -> str:
    """A key reduced to lowercase alphanumerics (the vocabulary's spelling)."""
    return "".join(
        character for character in _key_text(name).lower() if character.isalnum()
    )


def load_vocabulary(
    path: Optional[Path] = None,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], str]:
    """Read the credential vocabulary, or the fail-closed fallback.

    Returns ``(names, suffixes, problem)``.  ``problem`` is ``""`` when the file
    was read and validated; otherwise it is a one-line reason and the caller is
    expected to surface it (the shared check fails on it).

    Example:
        ``names, suffixes, problem = load_vocabulary()`` gives ``problem == ""``
        in a healthy checkout.

    Counterexample:
        A malformed document does not raise: raising at import time would kill
        every consumer, so the fallback vocabulary is used and the problem is
        reported instead.
    """
    document_path = VOCABULARY_PATH if path is None else Path(path)
    try:
        document = json.loads(document_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        return (
            tuple(sorted(FAIL_CLOSED_NAMES)),
            tuple(FAIL_CLOSED_SUFFIXES),
            "cannot read credential vocabulary %s: %s" % (document_path, exc),
        )
    if not isinstance(document, dict):
        return (
            tuple(sorted(FAIL_CLOSED_NAMES)),
            tuple(FAIL_CLOSED_SUFFIXES),
            "credential vocabulary %s is not a JSON object" % document_path,
        )
    if "schema_version" in document:
        version = document.get("schema_version")
        if type(version) is not int or version != 1:
            return (
                tuple(sorted(FAIL_CLOSED_NAMES)),
                tuple(sorted(FAIL_CLOSED_SUFFIXES)),
                "credential vocabulary %s has unsupported schema_version %r"
                % (document_path, version),
            )
    names = document.get("names")
    suffixes = document.get("suffixes")
    if not isinstance(names, list) or not names:
        return (
            tuple(sorted(FAIL_CLOSED_NAMES)),
            tuple(FAIL_CLOSED_SUFFIXES),
            "credential vocabulary %s has no names list" % document_path,
        )
    if not isinstance(suffixes, list) or not suffixes:
        return (
            tuple(sorted(FAIL_CLOSED_NAMES)),
            tuple(FAIL_CLOSED_SUFFIXES),
            "credential vocabulary %s has no suffixes list" % document_path,
        )
    clean_names = []
    for entry in names:
        if not isinstance(entry, str) or not entry.strip():
            return (
                tuple(sorted(FAIL_CLOSED_NAMES)),
                tuple(FAIL_CLOSED_SUFFIXES),
                "credential vocabulary %s has a non-string name %r"
                % (document_path, entry),
            )
        # A name is matched against the compacted key, so the file may spell it
        # either way: "X-Amz-Signature" would otherwise never match
        # "xamzsignature" and would silently be an ordinary parameter.
        compacted = _compact(entry)
        if not compacted:
            # An empty spelling would make the empty key a credential.
            return (
                tuple(sorted(FAIL_CLOSED_NAMES)),
                tuple(FAIL_CLOSED_SUFFIXES),
                "credential vocabulary %s has a name with no alphanumeric "
                "character %r" % (document_path, entry),
            )
        clean_names.append(compacted)
    clean_suffixes = []
    for entry in suffixes:
        if not isinstance(entry, str) or not entry.startswith("_"):
            return (
                tuple(sorted(FAIL_CLOSED_NAMES)),
                tuple(FAIL_CLOSED_SUFFIXES),
                "credential vocabulary %s has an invalid suffix %r"
                % (document_path, entry),
            )
        clean_suffixes.append(entry.strip().lower())
    return (tuple(clean_names), tuple(clean_suffixes), "")


#: Every credential spelling, as a frozenset for O(1) membership.
CREDENTIAL_KEY_NAMES, CREDENTIAL_KEY_SUFFIXES, VOCABULARY_PROBLEM = load_vocabulary()


def normalize_key(name: Any) -> str:
    """Lowercase a key and normalise every separator to ``_``.

    ``db.password``, ``db/password``, ``db-password`` and ``db password`` all
    name the same field, so they must normalise to one spelling before the
    suffix test; missing ``.`` and ``/`` was how a dotted credential key
    escaped the predicate.

    Example:
        ``normalize_key("DB.password") == "db_password"``.

    Counterexample:
        ``normalize_key("max_tokens") == "max_tokens"`` — normalisation does not
        make a generation counter a credential; the suffix test decides that.
    """
    text = _key_text(name).strip().lower()
    # Every separator, not only the four historical ones: a credential key
    # using ':' or '\\' or a tab (``db:password``) bypassed the suffix test.
    return re.sub(r"[\s./\\:_-]+", "_", text)


def credential_key(
    name: Any,
    *,
    names: Optional[Iterable[str]] = None,
    suffixes: Optional[Sequence[str]] = None,
) -> bool:
    """Whether a mapping/query key looks like it carries a credential.

    ``names``/``suffixes`` let a module pass its own (possibly extended) copy of
    the vocabulary, which keeps a live extension point working while the default
    data stays in one file.

    Example:
        ``credential_key("api_key")`` and ``credential_key("X-Goog-Signature")``
        are both ``True``.

    Counterexample:
        ``credential_key("prompt_tokens")`` is ``False`` — its compact spelling
        is absent from the loaded vocabulary and it matches no credential
        suffix, so usage counters stay readable.  The standalone ``tokens``
        spelling is a URL credential in the vocabulary; only ``recovery``'s
        record-counter exception keeps numeric ``{"tokens": 5}`` readable.
    """
    if names is None or names is CREDENTIAL_KEY_NAMES:
        # The module's own canonical vocabulary is already compact: the hot path.
        vocabulary = CREDENTIAL_KEY_NAMES
    else:
        # An extension may hand over ordinary spellings ("x-custom-ticket"), whatever
        # container it chose; a caller's frozenset is not assumed to be pre-compacted
        # (that made the natural ``frozenset({"x-custom-ticket"})`` silently miss).
        vocabulary = frozenset(_compact(entry) for entry in names)
    suffix_list = CREDENTIAL_KEY_SUFFIXES if suffixes is None else tuple(suffixes)
    text = _key_text(name).strip().lower()
    # A mapping/query key may be percent-encoded (``api%5Fkey``,
    # ``db%2Epassword``); the name/suffix predicates decode repeated escapes
    # once so the encoded spelling cannot bypass credential masking while the
    # caller keeps the original key spelling in the output.  An unreadable
    # layer fails closed: the key text would be masked anyway, so its value
    # must not survive under the redacted key.
    decoded = _decode_repeated(text)
    if decoded is None:
        return True
    candidates = [text]
    if decoded != text:
        candidates.append(decoded)
    for candidate in candidates:
        if _compact(candidate) in vocabulary:
            return True
        if normalize_key(candidate).endswith(suffix_list):
            return True
        # Every *authorization suffix names an Authorization-style credential
        # even when it is not in the JSON vocabulary (X-MyAuthorization).
        if _compact(candidate).endswith("authorization"):
            return True
    return False


def query_pairs(query: str) -> List[Tuple[str, str]]:
    """Parse a query string, also treating ``;`` as a separator.

    ``parse_qsl`` only splits on ``&``, so a legacy ``x=1;api_key=SECRET`` query
    kept the credential inside one value and every credential predicate missed
    it.  Malformed percent escapes are kept verbatim by ``parse_qsl`` (for
    example ``a=%ZZ&b=2`` returns ``[("a", "%ZZ"), ("b", "2")]``); this helper
    does not reject them, so a caller that needs a strict encoding check must
    validate it separately.

    Example:
        ``query_pairs("a=1;b=2") == [("a", "1"), ("b", "2")]``.

    Counterexample:
        A malformed percent-encoding is parsed as literal text, not returned as
        ``[]``: do not treat a non-empty pair list as proof the query is safe.
    """
    try:
        return urllib.parse.parse_qsl(
            str(query or "").replace(";", "&"), keep_blank_values=True
        )
    except ValueError:
        return []


def query_carries_credential(
    query: str,
    *,
    names: Optional[Iterable[str]] = None,
    suffixes: Optional[Sequence[str]] = None,
) -> bool:
    """Whether any parameter of ``query`` carries a credential.

    The retry proxy uses this to refuse forwarding a credential-bearing query
    while the prep proxy strips it.  A credential embedded in a non-secret
    parameter value (``x=api_key=SECRET``) or hidden behind repeated
    percent-encoding is detected too, matching the endpoint and proxy guards.

    Example:
        ``query_carries_credential("a=1&api_key=SECRET")`` is ``True``.

    Counterexample:
        Malformed percent escapes are parsed verbatim (``a=%ZZ&b=2`` yields
        ``[("a", "%ZZ"), ("b", "2")]``), so a non-empty pair list is not proof
        the query encoding is valid; a caller that needs strict encoding must
        validate the query separately.
    """
    def _key_predicate_for_query(name: Any) -> bool:
        return credential_key(name, names=names, suffixes=suffixes)

    return any(
        _query_pair_carries_credential(
            key,
            value,
            _key_predicate_for_query,
            _authorization_key,
        )
        for key, value in query_pairs(query)
    )



# ---------------------------------------------------------------------------
# Shared free-text, URL, path, query and CLI scanners
#
# ``recovery``, ``endpoint``, ``llm_retry`` and ``proxy`` all used to carry
# hand-maintained copies of these matchers.  They drifted (one copy was not
# escape-aware, another did not decode percent-encoded path segments, and the
# CLI-flag matcher existed only in ``recovery``), so a secret could be masked on
# one sink and kept on another.  They live here once; the modules keep their
# historical private names as thin wrappers around these helpers.
# ---------------------------------------------------------------------------

_ASSIGNMENT_KEY_RE = re.compile(
    r"(?i)(?<![\w.-])"
    r"(?:(?P<quote>[\"'])(?P<quoted>[^\"'\n]{1,80})(?P=quote)"
    r"|(?P<key>[A-Za-z0-9_.-]{1,80}))"
    r"(?P<sep>[ \t]*[:=][ \t]*)"
)

#: Escape-aware quoted value plus the unquoted scalar form.  ``[^"\\\n]|\\.``
#: consumes an escaped quote inside a quoted JSON/log value so the tail of the
#: secret is masked and the surrounding JSON syntax survives.
_ASSIGNMENT_VALUE_RE = re.compile(
    r"(?i)(?:(?:bearer|basic)\s+)?"
    r"""(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|[^\s,;}{]+)"""
)

#: An ``Authorization`` header's value is the whole credential regardless of
#: scheme; a quoted value is escape-aware and an unquoted header consumes the
#: rest of the line.
_AUTHORIZATION_VALUE_RE = re.compile(
    r"""(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|[^\n]+)"""
)

_CLI_FLAG_RE = re.compile(
    r"(?i)(?<![\w-])(--[A-Za-z0-9_.-]{1,80})([ \t]+)"
)
_OPTION_LIKE_RE = re.compile(r"^--?[A-Za-z]")
#: A separate CLI value is a following option only when it is a long flag;
#: single-dash look-alikes (``-abc``) are masked as an explicit secret value.
_CLI_OPTION_RE = re.compile(r"^--[A-Za-z]")

_BEARER_TOKEN_RE = re.compile(
    r"(?i)\b(bearer|basic)\s+([A-Za-z0-9._~+/=-]{4,})"
)

_OPAQUE_URI_SCHEMES = frozenset(
    {"mailto", "tel", "urn", "data", "news", "sms", "cid", "mid", "xmpp", "sip", "sips"}
)

#: URLs and bare-userinfo candidates in free text.  A candidate is filtered by
#: :func:`_is_credential_userinfo` / :func:`_looks_like_url`, so an e-mail address
#: and an ``@``-containing model id stay readable while a password form or a
#: scheme-less gateway token is masked.
_URL_RE = re.compile(
    r"(?i)(?:"
    r"(?:[A-Za-z][A-Za-z0-9+.\-]*://"
    r"|(?<![\w:/])//"
    r"|(?<![\w:/])[A-Za-z][A-Za-z0-9+.\-]*:/)"
    r"[^\s'\"<>]+"
    r"|(?<![\w:/@])[A-Za-z0-9._~%+\-]+[:@][^\s'\"<>]*"
    r")"
)

_CREDENTIAL_JSON_ESCAPE_RE = re.compile(r"\\(.)")


def _default_key_predicate(name: Any) -> bool:
    return credential_key(name)


def _authorization_key(key: Any) -> bool:
    """Whether a key names an ``Authorization`` header (including suffixes)."""
    compacted = "".join(
        character for character in str(key or "").lower() if character.isalnum()
    )
    return compacted.endswith("authorization")


def _key_predicate(key_predicate=None):
    return credential_key if key_predicate is None else key_predicate


def _auth_predicate(auth_predicate=None):
    return _authorization_key if auth_predicate is None else auth_predicate


def _looks_option_like(value: str) -> bool:
    """Whether a would-be credential value is actually the next CLI option."""
    return bool(_OPTION_LIKE_RE.match(str(value or "")))


def _looks_cli_option(value: str) -> bool:
    """Whether a separate flag value is a following long CLI option."""
    return bool(_CLI_OPTION_RE.match(str(value or "")))


def _redact_assignment_value(value: str) -> str:
    """Mask a scalar assignment value, preserving surrounding quotes."""
    if len(value) >= 2 and value[:1] in ("'", '"') and value[-1:] == value[:1]:
        return "%s<redacted>%s" % (value[0], value[0])
    trailing = ""
    while value and value[-1] in ("'", '"'):
        trailing = value[-1] + trailing
        value = value[:-1]
    return "<redacted>" + trailing


def _unquote_credential_value(raw: str) -> str:
    text = str(raw or "").strip()
    scheme = re.match(r"(?i)(?:bearer|basic)\s+(.*)", text, re.S)
    if scheme is not None:
        text = scheme.group(1).strip()
    if len(text) >= 2 and text[0] in ("'", '"') and text[-1] == text[0]:
        inner = text[1:-1]
        return _CREDENTIAL_JSON_ESCAPE_RE.sub(
            lambda match: {
                "n": "\n",
                "t": "\t",
                "r": "\r",
            }.get(match.group(1), match.group(1)),
            inner,
        )
    return text


def _replace_assignments(
    text: str,
    key_predicate=None,
    auth_predicate=None,
    *,
    replacement: Optional[str] = None,
    collect: bool = False,
):
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    rendered = str(text)
    pieces: List[str] = []
    secrets: List[str] = []
    position = 0
    while True:
        match = _ASSIGNMENT_KEY_RE.search(rendered, position)
        if match is None:
            pieces.append(rendered[position:])
            break
        key = match.group("quoted") or match.group("key")
        if match.group("quote") == '"':
            try:
                key = json.loads('"' + key + '"')
            except ValueError:
                pass
        is_auth = bool(auth_pred(key))
        host_port_match = None
        if (
            not is_auth
            and match.group("key") is not None
            and match.group("sep") == ":"
            and _is_host_port_segment_at(rendered, match.start())
        ):
            host_port_match = _HOST_PORT_AT_RE.match(rendered, match.start())
        if (
            host_port_match is not None
            and _is_host_port_context_at(
                rendered, match.start(), host_port_match.end()
            )
        ):
            # ``auth:8080`` / ``https://token:443/v1`` (a credential-word
            # hostname plus a valid numeric port) is an authority/path
            # segment, not a ``key: value`` assignment; keep it readable like
            # the URL sanitizer does.  A standalone ``password:1234`` or
            # ``token:9999=SECRET`` is an assignment and must be masked.
            pieces.append(rendered[position : match.end()])
            position = match.end()
            continue
        if is_auth or key_pred(key):
            value_pattern = _AUTHORIZATION_VALUE_RE if is_auth else _ASSIGNMENT_VALUE_RE
            value = value_pattern.match(rendered, match.end())
            if value is not None:
                raw_value = value.group(0)
                if collect:
                    secrets.append(_unquote_credential_value(raw_value))
                if replacement is None:
                    pieces.append(rendered[position : match.end()])
                    pieces.append(_redact_assignment_value(raw_value))
                else:
                    # Path removal drops the whole ``key=value`` assignment.
                    pieces.append(rendered[position : match.start()])
                    pieces.append(replacement)
                position = value.end()
                continue
        pieces.append(rendered[position : match.end()])
        position = match.end()
    return "".join(pieces), secrets


def _redact_text_assignments(text: str, key_predicate=None, auth_predicate=None) -> str:
    """Mask credential assignments in free text (escape-aware)."""
    return _replace_assignments(text, key_predicate, auth_predicate)[0]


def _redact_cli_flags(text: str, key_predicate=None, auth_predicate=None) -> str:
    """Mask a CLI credential flag's separate argument value.

    A flag followed by another option (``--api-key --verbose``) does not treat
    that option as a credential value; the recorded command stays accurate.
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    rendered = str(text)
    pieces: List[str] = []
    position = 0
    while True:
        match = _CLI_FLAG_RE.search(rendered, position)
        if match is None:
            pieces.append(rendered[position:])
            break
        pieces.append(rendered[position : match.end()])
        key = match.group(1)[2:]
        is_auth = bool(auth_pred(key))
        value = None
        if is_auth:
            value = _AUTHORIZATION_VALUE_RE.match(rendered, match.end())
        elif key_pred(key):
            value = _ASSIGNMENT_VALUE_RE.match(rendered, match.end())
        if value is not None and not _looks_cli_option(value.group(0)):
            pieces.append(_redact_assignment_value(value.group(0)))
            position = value.end()
            continue
        position = match.end()
    return "".join(pieces)


def _redact_bearer_token(match: "re.Match[str]", key_predicate=None) -> str:
    """Mask a credential-shaped Bearer/Basic token, never ordinary prose."""
    key_pred = _key_predicate(key_predicate)
    token = match.group(2)
    prose_word = token.isalpha() and token.islower()
    if match.group(1).lower() == "bearer" and not prose_word:
        return "%s <redacted>" % match.group(1)
    if match.group(1).lower() == "basic" and not (
        prose_word or (token.isalpha() and token.istitle())
    ):
        # A short mixed-case base64 token (``Basic dXNlcjpwYXNz``) is a
        # credential even without digits/punctuation; keep ordinary lowercase
        # or title-case prose words readable.
        return "%s <redacted>" % match.group(1)
    credential_shaped = (
        any(not character.isalnum() for character in token)
        or any(character.isdigit() for character in token)
        or (key_pred(token) and not token.islower())
        or (len(token) >= 16 and not (token.islower() or token.isupper()))
    )
    if not credential_shaped:
        return match.group(0)
    return "%s <redacted>" % match.group(1)


def _textual_authority(text: str) -> str:
    """The authority-like component of a URL-shaped string.

    Handles a malformed authority after one extra slash (``http:/user@host/v1``)
    or after the empty authority of ``http:///user@host/v1``.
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
    scheme_prefix = re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:$", authority)
    if "/" in rest and (not authority or scheme_prefix is not None):
        tail = rest.split("/", 1)[1]
        segment = tail.split("/", 1)[0]
        if "@" in segment:
            return segment
    return authority


def _is_url_shaped_value(value: str) -> bool:
    if "://" in value or value.startswith("//"):
        return True
    return re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:/", value) is not None


_WHOLE_URL_VALUE_RE = re.compile(
    r"(?i)(?:[A-Za-z][A-Za-z0-9+.\-]*://|//|[A-Za-z][A-Za-z0-9+.\-]*:/)"
    r"[^\s'\"<>]+"
)


def _is_single_url_value(value: str) -> bool:
    """Whether the whole value is one URL token rather than text containing one."""
    return bool(_WHOLE_URL_VALUE_RE.fullmatch(str(value or "").strip()))


def _is_credential_userinfo(text: str) -> bool:
    """Whether textual userinfo in ``text`` is credential-shaped.

    A colon-password form (even with ``:`` or ``@`` inside the password) and a
    malformed-host userinfo are credentials.  A scheme-less username-only
    value is a credential only when it is token-shaped or uses an endpoint
    path (``/v1...``): a plain ``user@host/model`` stays a model id/e-mail.
    """
    value = str(text or "")
    scheme = re.match(r"^([A-Za-z][A-Za-z0-9+.\-]*):", value)
    if (
        scheme is not None
        and "://" not in value
        and scheme.group(1).lower() in _OPAQUE_URI_SCHEMES
    ):
        return False
    authority = _textual_authority(value)
    if "@" not in authority:
        return False
    userinfo = authority.rsplit("@", 1)[0]
    if ":" in userinfo:
        return True
    if _is_url_shaped_value(value):
        return True
    after = value.split("@", 1)[1] if "@" in value else ""
    path = ""
    if "/" in after:
        path = "/" + after.split("/", 1)[1]
    if path and (
        path == "/v1"
        or path.startswith("/v1/")
        or any(character.isupper() for character in userinfo)
    ):
        return True
    return False


def _query_pair_carries_credential(
    key: Any,
    value: Any,
    key_predicate=None,
    auth_predicate=None,
) -> bool:
    """Whether one query pair names or embeds a credential.

    ``query_pairs`` decodes one percent layer; a credential encoded a second
    time (``a%2526api_key%253DSECRET``) still decodes to an assignment here.
    An unreadable layer is treated as credential-bearing (fail closed).
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    decoded_key = _decode_repeated(str(key or ""))
    decoded_value = _decode_repeated(str(value or ""))
    if decoded_key is None or decoded_value is None:
        return True
    if key_pred(key) or key_pred(decoded_key):
        return True
    if decoded_key and _redact_value_text(
        decoded_key, key_pred, auth_pred
    ) != decoded_key:
        return True
    if decoded_value and _redact_value_text(
        decoded_value, key_pred, auth_pred
    ) != decoded_value:
        return True
    return False


def _credential_query_or_fragment(text: str, key_predicate=None) -> bool:
    key_pred = _key_predicate(key_predicate)
    query = str(text or "").partition("?")[2].partition("#")[0]
    fragment = str(text or "").partition("#")[2]
    for component in (query, fragment):
        if not component:
            continue
        for key, value in query_pairs(component):
            if _query_pair_carries_credential(
                key, value, key_pred, _authorization_key
            ):
                return True
    return False


def _looks_like_url(text: str, key_predicate=None) -> bool:
    """Whether masking userinfo on ``text`` cannot mangle ordinary prose."""
    value = str(text)
    if _is_url_shaped_value(value):
        return True
    if _is_credential_userinfo(value):
        return True
    return _credential_query_or_fragment(value, key_predicate)


#: Maximum percent-decoding layers accepted for one URL path segment.  Matches
#: the request-target decoder in ``llm_retry``; a segment still changing after
#: this many layers is unreadable and is dropped (fail closed).
_MAX_DECODE_LAYERS = 64


_HOST_PORT_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+:([0-9]{1,5})$")


def _is_host_port_segment(segment: str) -> bool:
    """Whether a path segment is a ``host:port`` pair, not a key:value secret.

    A credential-word hostname such as ``auth:8080`` is a valid authority,
    not an assignment; treating it as one removed the host from the URL and
    reported the port as a secret.
    """
    match = _HOST_PORT_SEGMENT_RE.match(segment)
    if match is None:
        return False
    return 0 < int(match.group(1)) <= 65535


_HOST_PORT_AT_RE = re.compile(
    r"[A-Za-z0-9._-]+:[0-9]{1,5}(?![A-Za-z0-9._-])"
)


def _is_host_port_segment_at(text: str, position: int) -> bool:
    """Whether ``text[position:]`` starts with a valid ``host:port`` segment."""
    match = _HOST_PORT_AT_RE.match(text, position)
    return bool(match) and _is_host_port_segment(match.group(0))


def _is_host_port_context_at(text: str, start: int, end: int) -> bool:
    """Whether a ``host:port`` span is an authority/path, not free-text assignment."""
    before = str(text)[:start]
    after = str(text)[end:]
    return (
        before.endswith("://")
        or before.endswith("/")
        or after.startswith("/")
    )


def _decode_repeated(
    segment: str, limit: int = _MAX_DECODE_LAYERS
) -> Optional[str]:
    """Decode repeated percent-encoding, or ``None`` past the bound.

    ``api_key%3DSECRET`` and multi-layer encoded paths become readable so the
    assignment scanner can remove them.  A segment whose percent-encoding has
    not stabilised by ``limit`` layers is unreadable: returning it as-is could
    hide a credential from the scanner, so the caller drops it.
    """
    decoded = segment
    for _attempt in range(limit):
        candidate = urllib.parse.unquote(decoded)
        if candidate == decoded:
            return decoded
        decoded = candidate
    if urllib.parse.unquote(decoded) == decoded:
        return decoded
    return None


def _redact_path_and_extract(
    path: str, key_predicate=None, auth_predicate=None
) -> Tuple[str, List[str]]:
    """Scrub credential assignments embedded in a URL path.

    Path segments are percent-decoded (repeatedly) before scanning, so
    ``api%5Fkey=SECRET`` and ``api_key%3DSECRET`` are recognised too.  A
    credential segment is removed rather than left as a literal ``<redacted>``
    in a live base URL; unaffected segments keep their original spelling.
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    raw = str(path or "")
    if not raw:
        return raw, []
    leading = raw.startswith("/")
    parts = raw.split("/")
    output: List[str] = []
    secrets: List[str] = []
    for index, segment in enumerate(parts):
        if segment == "":
            output.append("")
            continue
        decoded = _decode_repeated(segment)
        if decoded is None:
            # Still percent-encoded past the decoding bound: fail closed by
            # dropping the unreadable segment rather than leaving a possible
            # credential in a persisted base URL, record or overlay.
            continue
        if _is_host_port_segment(decoded):
            output.append(segment)
            continue
        cleaned, found = _replace_assignments(
            decoded,
            key_pred,
            auth_pred,
            replacement="",
            collect=True,
        )
        if found or cleaned != decoded:
            secrets.extend(item for item in found if item)
            if cleaned:
                output.append(cleaned)
            continue
        output.append(segment)
    joined = "/".join(output)
    return joined, secrets


def _redact_path_credentials(path: str, key_predicate=None, auth_predicate=None) -> str:
    """The path with credential assignments removed."""
    return _redact_path_and_extract(path, key_predicate, auth_predicate)[0]


#: A JSON-escaped URL delimiter (``https:\/\/``) is not matched by the URL
#: scanners until its escaped slashes are normalised.
_JSON_URL_ESCAPE_HINT_RE = re.compile(
    r"(?i)[A-Za-z][A-Za-z0-9+.\-]*:\\+/"
)


def _normalize_url_escapes(text: Any) -> str:
    r"""Normalise JSON-style ``\/`` URL delimiters for credential scanning."""
    value = str(text or "")
    if "\\/" not in value or not _JSON_URL_ESCAPE_HINT_RE.search(value):
        return value
    return re.sub(r"\\+/", "/", value)


def _authority_host_and_port(authority: str) -> Tuple[str, str, str]:
    """Split an authority into ``(host, separator, port)``, respecting brackets.

    A bracketed IPv6 literal contains colons inside the host, so a plain
    ``rpartition(':')`` treated ``[2001:db8::1]`` as having a port ``1]`` and
    skipped bracketed credential ports (``[::1]:SECRET``) wholesale.
    """
    text = str(authority or "")
    if text.startswith("["):
        closing = text.find("]")
        if closing != -1:
            host = text[: closing + 1]
            remainder = text[closing + 1 :]
            if remainder.startswith(":"):
                return host, ":", remainder[1:]
            return host, "", remainder
    host, separator, port = text.rpartition(":")
    return host, separator, port


def _invalid_port_is_credential_shaped(
    authority: str, authority_reason: str = ""
) -> bool:
    """Whether a non-numeric port spelling looks like a credential.

    A valid numeric port and a plain lowercase word (``host:bad``) are
    diagnostic spellings, not secrets; mixed-case, digit-bearing or
    punctuation-bearing invalid ports (``host:SECRET``) are masked.
    """
    if authority_reason:
        return True
    _host, separator, port_text = _authority_host_and_port(authority)
    if not separator or not port_text:
        return False
    if port_text.isascii() and port_text.isdigit():
        return False
    return not (port_text.isalpha() and port_text.islower())


def _authority_credential_reason(
    authority: str,
    *,
    key_predicate=None,
    auth_predicate=None,
    userinfo_hint: bool = False,
) -> str:
    """Why an authority is credential-shaped, or ``""``.

    The authority is percent-decoded (bounded) before matching, so an encoded
    key (``api%5Fkey=SECRET``) or encoded colon (``api_key%3ASECRET``) cannot
    bypass the predicate.  A legitimate ``host:port`` such as ``auth:8080`` is
    preserved.
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    raw = str(authority or "")
    if not raw:
        return ""
    if "@" in raw:
        return "userinfo"
    decoded = _decode_repeated(raw)
    candidates = [raw]
    if decoded is None:
        return "authority carries a credential"
    if decoded != raw:
        candidates.append(decoded)
    for candidate in candidates:
        if "@" in candidate:
            return "userinfo"
        if "=" in candidate:
            key_part, _separator, _value = candidate.partition("=")
            if key_pred(key_part) or auth_pred(key_part):
                return "authority carries a credential"
            _cleaned, found = _replace_assignments(
                candidate,
                key_pred,
                auth_pred,
                replacement="",
                collect=True,
            )
            if found or _redact_path_credentials(
                "/" + candidate, key_pred, auth_pred
            ) != "/" + candidate:
                return "authority carries a credential"
        if ":" in candidate:
            host_part, split_sep, port_text = _authority_host_and_port(candidate)
            if not candidate.startswith("["):
                first_host, first_sep, first_rest = candidate.partition(":")
                if first_sep and not (
                    first_rest.isascii() and first_rest.isdigit()
                ):
                    if key_pred(first_host) or auth_pred(first_host):
                        return "authority carries a credential"
            if split_sep and host_part and not (
                port_text.isascii() and port_text.isdigit()
            ):
                if key_pred(host_part) or auth_pred(host_part):
                    return "authority carries a credential"
                if userinfo_hint:
                    return "userinfo"
                if _invalid_port_is_credential_shaped(candidate):
                    return "authority carries a credential"
    return ""


def _scrub_authority(
    authority: str,
    *,
    key_predicate=None,
    auth_predicate=None,
    extract: bool = False,
    userinfo_hint: bool = False,
) -> Tuple[str, List[str]]:
    """Remove credential userinfo/assignments from one URL authority."""
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    text = str(authority or "")
    secrets: List[str] = []
    if "@" in text:
        userinfo, _at, text = text.rpartition("@")
        if extract and userinfo:
            user, separator, password = userinfo.partition(":")
            secret = password if separator else userinfo
            if secret:
                secrets.append(urllib.parse.unquote(secret))
    if not text:
        return text, secrets
    decoded = _decode_repeated(text)
    if decoded is None:
        if extract:
            secrets.append(urllib.parse.unquote(text))
        return "", secrets
    if "@" in decoded:
        # A percent-encoded userinfo delimiter (``user%3Apw%40host``) is still
        # userinfo; strip it from the decoded authority and extract the secret.
        userinfo, _at, decoded_host = decoded.rpartition("@")
        if extract and userinfo:
            user, separator, password = userinfo.partition(":")
            secret = password if separator else userinfo
            if secret:
                secrets.append(secret)
        text = decoded_host
        decoded = decoded_host
        if not text:
            return text, secrets
    if "=" in decoded:
        key_part, _separator, value_part = decoded.partition("=")
        if key_pred(key_part) or auth_pred(key_part):
            if extract and value_part:
                secrets.append(urllib.parse.unquote(value_part))
            return "", secrets
        cleaned_decoded, found = _replace_assignments(
            decoded,
            key_pred,
            auth_pred,
            replacement="",
            collect=True,
        )
        if found or cleaned_decoded != decoded:
            if extract:
                secrets.extend(item for item in found if item)
            if cleaned_decoded.endswith(":"):
                cleaned_decoded = cleaned_decoded[:-1]
            if cleaned_decoded.startswith(":"):
                cleaned_decoded = cleaned_decoded[1:]
            if not cleaned_decoded:
                return "", secrets
            text = cleaned_decoded
    for candidate in (text, decoded):
        if ":" not in candidate:
            continue
        host_part, split_sep, port_text = _authority_host_and_port(candidate)
        if not candidate.startswith("["):
            first_host, first_sep, first_rest = candidate.partition(":")
            if first_sep and not (
                first_rest.isascii() and first_rest.isdigit()
            ) and (key_pred(first_host) or auth_pred(first_host)):
                if extract and first_rest:
                    secrets.append(urllib.parse.unquote(first_rest))
                return "", secrets
        if split_sep and host_part and not (
            port_text.isascii() and port_text.isdigit()
        ) and (
            key_pred(host_part)
            or auth_pred(host_part)
            or userinfo_hint
            or _invalid_port_is_credential_shaped(candidate)
        ):
            if extract:
                if candidate.startswith("["):
                    secret = port_text
                else:
                    user, separator, password = candidate.partition(":")
                    secret = password if separator else user
                if secret:
                    secrets.append(urllib.parse.unquote(secret))
            return "", secrets
    return text, secrets


def _decoded_query_assignment(text: str, key_pred, auth_pred) -> List[str]:
    # This is one already-isolated query parameter, so a decoded semicolon,
    # ampersand or equals sign in the value is data, not another parameter.
    key, separator, value = text.partition("=")
    if separator and (key_pred(key) or auth_pred(key)):
        return [value] if value else []
    _cleaned, found = _replace_assignments(
        text, key_pred, auth_pred, replacement="", collect=True
    )
    return found


def _sanitize_query_component(
    component: str,
    key_predicate=None,
    auth_predicate=None,
) -> Tuple[bool, str, List[str]]:
    """Remove/redact query or fragment parameters carrying credentials.

    Returns ``(changed, sanitized, extracted_secrets)``.  Non-secret pieces
    keep their original spelling and order; a component without any delimiter
    is scanned for a bare credential-named token and encoded assignments.
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    text = str(component or "")
    secrets: List[str] = []
    if not text:
        return False, text, secrets
    if not any(separator in text for separator in ("=", "&", ";")):
        pairs = query_pairs(text)
        if len(pairs) == 1 and not pairs[0][1]:
            key = pairs[0][0]
            decoded_key = _decode_repeated(key)
            if decoded_key is not None:
                found = _decoded_query_assignment(decoded_key, key_pred, auth_pred)
                if found:
                    return True, "", found
            if (
                decoded_key is None
                or key_pred(key)
                or key_pred(decoded_key)
                or auth_pred(key)
                or auth_pred(decoded_key)
            ):
                return True, "", secrets
        decoded = _decode_repeated(text)
        if decoded is not None:
            _cleaned, found = _replace_assignments(
                decoded, key_pred, auth_pred, replacement="", collect=True
            )
            if found:
                # Drop a component that is itself a credential assignment
                # (``api%5Fkey%3DSECRET`` or ``api_key:SECRET``) rather than
                # keeping a redacted parameter in the safe URL.
                secrets.extend(item for item in found if item)
                return True, "", secrets
        scrubbed = _redact_value_text(text, key_pred, auth_pred)
        if scrubbed == text:
            return False, text, secrets
        return True, scrubbed, secrets
    pieces = re.split(r"[&;]", text)
    kept: List[str] = []
    changed = False
    for piece in pieces:
        if not piece:
            continue
        pairs = query_pairs(piece)
        if not pairs:
            scrubbed = _redact_value_text(piece, key_pred, auth_pred)
            if scrubbed != piece:
                changed = True
                kept.append(scrubbed)
            else:
                kept.append(piece)
            continue
        piece_pairs: List[Tuple[str, str]] = []
        piece_changed = False
        for key, value in pairs:
            decoded_key = _decode_repeated(key)
            decoded_value = _decode_repeated(value)
            if not value and decoded_key is not None:
                found = _decoded_query_assignment(decoded_key, key_pred, auth_pred)
                if found:
                    changed = True
                    piece_changed = True
                    secrets.extend(item for item in found if item)
                    continue
            if (
                decoded_key is None
                or decoded_value is None
                or key_pred(key)
                or key_pred(decoded_key)
                or auth_pred(key)
                or auth_pred(decoded_key)
            ):
                changed = True
                piece_changed = True
                if decoded_key is None or decoded_value is None:
                    if value:
                        secrets.append(value)
                elif value:
                    secrets.append(decoded_value or value)
                continue
            redacted_key = _redact_value_text(key, key_pred, auth_pred)
            if redacted_key != key:
                changed = True
                piece_changed = True
                if key:
                    secrets.append(key)
                continue
            redacted_value = _redact_value_text(value, key_pred, auth_pred)
            if redacted_value != value:
                changed = True
                piece_changed = True
                _cleaned, found = _replace_assignments(
                    decoded_value or value,
                    key_pred,
                    auth_pred,
                    replacement="",
                    collect=True,
                )
                secrets.extend(item for item in found if item)
                piece_pairs.append((redacted_key, redacted_value))
            else:
                piece_pairs.append((key, value))
        if not piece_changed:
            kept.append(piece)
        elif piece_pairs:
            kept.append(urllib.parse.urlencode(piece_pairs))
    return changed, "&".join(kept), secrets


def _sanitize_query(
    query: str, key_predicate=None, auth_predicate=None
) -> str:
    """The credential-free query string, preserving kept parameter spelling."""
    _changed, sanitized, _secrets = _sanitize_query_component(
        str(query or ""), key_predicate, auth_predicate
    )
    return sanitized


def _text_contains_credential(
    text: str,
    key_predicate=None,
    auth_predicate=None,
    limit: int = _MAX_DECODE_LAYERS,
) -> bool:
    """Whether any decoded layer of ``text`` carries a credential.

    Used at the recursion bound in place of returning the input unchanged: a
    nested credential at depth five or more was emitted verbatim (fail open),
    while stripping benign nested values would change ordinary encoded text.
    The check is iterative and bounded, and only reads (never rewrites) the
    value; an unreadable remaining layer counts as credential-bearing.
    """
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    decoded = str(text)
    for _attempt in range(limit):
        if _redact_text_assignments(decoded, key_pred, auth_pred) != decoded:
            return True
        if _redact_cli_flags(decoded, key_pred, auth_pred) != decoded:
            return True
        for match in _URL_RE.finditer(decoded):
            if _is_credential_userinfo(match.group(0)):
                return True
        for component in (
            decoded.partition("?")[2].partition("#")[0],
            decoded.partition("#")[2],
        ):
            if not component:
                continue
            for key, value in query_pairs(component):
                decoded_key = _decode_repeated(key)
                decoded_value = _decode_repeated(value)
                if decoded_key is None or decoded_value is None:
                    return True
                if (
                    key_pred(key)
                    or key_pred(decoded_key)
                    or auth_pred(key)
                    or auth_pred(decoded_key)
                ):
                    return True
                if value and _redact_text_assignments(
                    decoded_value, key_pred, auth_pred
                ) != decoded_value:
                    return True
        candidate = urllib.parse.unquote(decoded)
        if candidate == decoded:
            return False
        decoded = candidate
    return urllib.parse.unquote(decoded) != decoded


def _redact_value_text(
    value: Any, key_predicate=None, auth_predicate=None, _depth: int = 0
) -> str:
    """Redact URLs and assignments embedded in one free-text value."""
    text = str(value)
    if _depth > 4:
        if _decode_repeated(text) is None or _text_contains_credential(
            text, key_predicate, auth_predicate
        ):
            return "<redacted>"
        return text
    normalized = _normalize_url_escapes(text)
    if normalized != text:
        redacted_normalized = _redact_value_text(
            normalized, key_predicate, auth_predicate, _depth=_depth + 1
        )
        if redacted_normalized != normalized:
            return redacted_normalized
        return text
    # A value decoded once by query_pairs may still hide a credential behind
    # another percent-encoding layer (``a%26api_key%3DSECRET``).  Decode to a
    # bounded fixed point for scanning; only return the decoded form when a
    # credential was actually masked, so ordinary encoded text is preserved.
    decoded = _decode_repeated(text)
    if (
        decoded is not None
        and decoded != text
        and not _is_single_url_value(text)
    ):
        # A single URL-shaped value is scanned structurally by _redact_url_text
        # (which decodes each query/path component itself); decoding the whole
        # URL first turned ``%20`` into a space and split the URL before its
        # query credential could be masked.  Free text that merely contains a
        # URL still decodes whole-text assignments.
        redacted_decoded = _redact_value_text(
            decoded, key_predicate, auth_predicate, _depth=_depth + 1
        )
        if redacted_decoded != decoded:
            return redacted_decoded
    # Mask a Bearer/Basic token before URL/assignment scanning so an assignment
    # value or URL match that swallowed the scheme word cannot hide the token
    # after it.
    redacted = _BEARER_TOKEN_RE.sub(
        lambda match: _redact_bearer_token(match, key_predicate), text
    )
    redacted = _URL_RE.sub(
        lambda match: _redact_url_text(
            match.group(0), key_predicate, auth_predicate, _depth=_depth + 1
        ),
        redacted,
    )
    redacted = _redact_cli_flags(redacted, key_predicate, auth_predicate)
    redacted = _redact_text_assignments(redacted, key_predicate, auth_predicate)
    if decoded is None and _decode_repeated(redacted) is None:
        # The component stayed unreadable past the decode bound and no
        # structural redaction made it readable: fail closed instead of
        # returning a possibly credential-bearing encoded blob verbatim.
        return "<redacted>"
    return redacted


def _redact_query_component(
    component: str,
    key_predicate=None,
    auth_predicate=None,
    *,
    _depth: int = 0,
) -> str:
    """Mask credential-named values and embedded credentials in a query.

    ``_depth`` is threaded through to embedded value scanning so nested URL
    query values share the recursion bound instead of resetting it.
    """
    if not component:
        return component
    key_pred = _key_predicate(key_predicate)
    auth_pred = _auth_predicate(auth_predicate)
    if not any(separator in component for separator in ("=", "&", ";")):
        # A component without a literal delimiter can still hide an encoded
        # assignment (``api_key%3DSECRET``) or a URL with userinfo.
        return _redact_value_text(
            component, key_pred, auth_pred, _depth=_depth
        )
    pairs = query_pairs(component)
    if not pairs:
        return _redact_value_text(
            component, key_pred, auth_pred, _depth=_depth
        )
    rendered = []
    changed = False
    for key, value in pairs:
        decoded_key = _decode_repeated(key)
        decoded_value = _decode_repeated(value)
        if (
            decoded_key is None
            or decoded_value is None
            or key_pred(key)
            or key_pred(decoded_key)
        ):
            rendered.append((key, "<redacted>"))
            changed = True
        else:
            redacted_key = _redact_value_text(
                key, key_pred, auth_pred, _depth=_depth
            )
            redacted_value = _redact_value_text(
                value, key_pred, auth_pred, _depth=_depth
            )
            if redacted_key != key:
                changed = True
            if redacted_value != value:
                changed = True
            rendered.append((redacted_key, redacted_value))
    if not changed:
        # Nothing needed masking: keep the component's original spelling and
        # avoid repeatedly re-encoding nested non-secret URL query values.
        return component
    return urllib.parse.urlencode(rendered, doseq=True)


def _redact_textual_url_base(
    base: str, key_predicate=None, auth_predicate=None
) -> str:
    match = re.match(
        r"^(?:(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*):)?(?P<slashes>/*)(?P<rest>.*)$",
        base,
    )
    if match is None:
        return base
    scheme = match.group("scheme")
    slashes = match.group("slashes") or ""
    if (
        scheme is not None
        and not slashes
        and scheme.lower() in _OPAQUE_URI_SCHEMES
    ):
        # An opaque URI (``mailto:alice@example.com``, ``urn:...``) has no
        # authority; the text before ``@`` is the address, not userinfo.  The
        # caller still redacts its query/fragment, which may carry a credential.
        return base
    if scheme is not None and not slashes:
        # A bare-userinfo form (``user:pw@host/v1``) is not a scheme-prefixed
        # URL: keep the whole authority together so the password (including
        # colons in it) is the part that gets masked.
        prefix, rest = "", base
    else:
        prefix = (scheme + ":" if scheme is not None else "") + slashes
        rest = match.group("rest")
    authority, separator, tail = rest.partition("/")
    if "@" in authority:
        userinfo, _at, host = authority.rpartition("@")
        user, colon, _password = userinfo.partition(":")
        masked_userinfo = (
            user + ":<redacted>" if colon else "<redacted>"
        )
        authority_reason = _authority_credential_reason(
            host, key_predicate=key_predicate, auth_predicate=auth_predicate
        )
        invalid_port = _invalid_port_is_credential_shaped(
            host, authority_reason
        )
        cleaned_host, _ = _scrub_authority(
            host,
            key_predicate=key_predicate,
            auth_predicate=auth_predicate,
            userinfo_hint=invalid_port,
        )
        if cleaned_host != host or authority_reason or invalid_port:
            host = cleaned_host or "<redacted>"
        authority = masked_userinfo + "@" + host
    else:
        authority_reason = _authority_credential_reason(
            authority, key_predicate=key_predicate, auth_predicate=auth_predicate
        )
        invalid_port = _invalid_port_is_credential_shaped(
            authority, authority_reason
        )
        cleaned_authority, _ = _scrub_authority(
            authority,
            key_predicate=key_predicate,
            auth_predicate=auth_predicate,
            userinfo_hint=invalid_port,
        )
        if (
            cleaned_authority != authority
            or authority_reason
            or invalid_port
        ):
            authority = cleaned_authority or "<redacted>"
    tail = _redact_path_credentials(
        "/" + tail if separator else tail, key_predicate, auth_predicate
    )
    if separator:
        if tail.startswith("/"):
            tail = tail[1:]
        return prefix + authority + "/" + tail
    return prefix + authority


def _redact_url_textually(
    raw: str, key_predicate=None, auth_predicate=None, *, _depth: int = 0
) -> str:
    head, fragment_separator, fragment = raw.partition("#")
    base, query_separator, query = head.partition("?")
    query = _redact_query_component(
        query, key_predicate, auth_predicate, _depth=_depth
    )
    fragment = _redact_query_component(
        fragment, key_predicate, auth_predicate, _depth=_depth
    )
    base = _redact_textual_url_base(base, key_predicate, auth_predicate)
    return (
        base
        + (query_separator + query if query_separator else "")
        + (fragment_separator + fragment if fragment_separator else "")
    )


def _redact_url_text(
    text: str, key_predicate=None, auth_predicate=None, *, _depth: int = 0
) -> str:
    """Mask userinfo, path credentials and query/fragment credentials of a URL."""
    raw = str(text)
    if _depth > 4:
        if _decode_repeated(raw) is None or _text_contains_credential(
            raw, key_predicate, auth_predicate
        ):
            return "<redacted>"
        return raw
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return (
            _redact_url_textually(
                raw, key_predicate, auth_predicate, _depth=_depth
            )
            if _looks_like_url(raw, key_predicate)
            else raw
        )
    if parsed.scheme and parsed.netloc:
        netloc = parsed.netloc
        host_part = netloc.rsplit("@", 1)[-1]
        authority_reason = _authority_credential_reason(
            host_part, key_predicate=key_predicate, auth_predicate=auth_predicate
        )
        try:
            parsed.port
        except ValueError:
            invalid_port = _invalid_port_is_credential_shaped(
                host_part, authority_reason
            )
        else:
            invalid_port = False
        cleaned_host, _ = _scrub_authority(
            host_part,
            key_predicate=key_predicate,
            auth_predicate=auth_predicate,
            userinfo_hint=invalid_port,
        )
        if cleaned_host != host_part or authority_reason or invalid_port:
            host_part = cleaned_host or "<redacted>"
        if "@" in netloc:
            netloc = "<redacted>@" + host_part
        else:
            netloc = host_part
        path = _redact_path_credentials(
            parsed.path, key_predicate, auth_predicate
        )
        query = _redact_query_component(
            parsed.query, key_predicate, auth_predicate, _depth=_depth
        )
        fragment = _redact_query_component(
            parsed.fragment, key_predicate, auth_predicate, _depth=_depth
        )
        return urllib.parse.urlunsplit(
            (parsed.scheme, netloc, path, query, fragment)
        )
    if not _looks_like_url(raw, key_predicate):
        return raw
    return _redact_url_textually(
        raw, key_predicate, auth_predicate, _depth=_depth
    )


def vocabulary_json() -> str:
    """The vocabulary as one stable JSON document, for checks and reports.

    Example:
        ``json.loads(vocabulary_json())["names"]`` is the name list.

    Counterexample:
        Do not use this to rebuild the in-memory vocabulary at runtime; it
        reports the data that was loaded, not a live view of a patched module.
    """
    return json.dumps(
        {
            "names": sorted(CREDENTIAL_KEY_NAMES),
            "suffixes": list(CREDENTIAL_KEY_SUFFIXES),
        },
        sort_keys=True,
    )
