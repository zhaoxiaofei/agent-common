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
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

VOCABULARY_PATH = Path(__file__).with_name("credential_names.json")

#: The fail-closed vocabulary used when the JSON file cannot be read.  It holds
#: only spellings whose meaning is not in doubt, so a damaged install still
#: masks the common secret names instead of leaking them.
FAIL_CLOSED_NAMES = (
    "key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials",
    "authorization",
    "auth",
    "bearer",
    "signature",
    "cookie",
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
    for separator in ("-", " ", ".", "/"):
        text = text.replace(separator, "_")
    return text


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
        ``credential_key("prompt_tokens")`` is ``False`` — only the singular
        ``token`` spelling and the ``_token`` suffix are secrets, or every usage
        counter would be masked and rejected.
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
    if _compact(text) in vocabulary:
        return True
    return normalize_key(text).endswith(suffix_list)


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
    while the prep proxy strips it.

    Example:
        ``query_carries_credential("a=1&api_key=SECRET")`` is ``True``.

    Counterexample:
        An unparseable query reports ``False`` from "no pairs found"; that is why
        the caller must also validate the query, not only scan it.
    """
    return any(
        credential_key(key, names=names, suffixes=suffixes)
        for key, _value in query_pairs(query)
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
