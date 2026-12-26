#!/usr/bin/env python3
"""Verify the model catalog in every checkout's agent_common submodule.

Canonical file: ``repos/agent-common/agent_common/model_catalog.json``.  Each
checkout mounts this repository as ``agent-common/``; run this after editing the catalog
and committing it here.  It fails on a byte difference (a checkout's submodule
drifted), an invalid capacity pair, a missing or unexpected model id, or a
`default_reasoning_level` that is not a served level backed by a
`default_reasoning_evidence` record (GPT and Claude carry no level so their own
default applies).  It also imports the shared runtime, so a catalog the loader
rejects is reported here rather than at the first consumer import.

    python3 repos/agent-common/check_model_catalog.py            # canonical only
    python3 repos/agent-common/check_model_catalog.py --copies   # + every checkout

The canonical check is what the repository gate runs: it validates the file and
imports the shared loader that consumes it.  ``--copies`` additionally compares
the three submodule copies byte for byte, which is a release-time operation --
while a canonical edit is being rolled out the checkouts legitimately pin the
previous commit, and a gate that fails during every bump teaches people to
ignore it.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

COMMON = Path(__file__).resolve().parent
ROOT = COMMON.parent
CANONICAL = COMMON / "agent_common" / "model_catalog.json"
COPIES = [
    ROOT / "generic-debug-pipeline" / "agent-common" / "agent_common" / "model_catalog.json",
    ROOT / "paper-refine-eval" / "agent-common" / "agent_common" / "model_catalog.json",
    ROOT / "paper-refine" / "agent-common" / "agent_common" / "model_catalog.json",
]

#: The model ids the shared runtime's ``AGENT_MODELS`` table names.  A catalog
#: that is missing one of these (or carries an extra one) is not the canonical
#: catalog even when every entry it does contain is internally valid.
EXPECTED_MODEL_IDS = frozenset(
    {
        "deepseek-flash",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "qwen3.8-27b",
        "dots3-note-prev",
    }
)

#: Levels a deployment may serve as its default.  A literal is not enough: a
#: default is a measured deployment fact, so every entry that carries one also
#: carries ``default_reasoning_evidence`` and this check refuses a level without
#: it.  Pinning the value here (the previous policy table) turned a measurement
#: into a constant and hid the case where the constant was wrong.
ALLOWED_DEFAULT_LEVELS = frozenset(
    {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}
)

#: The evidence fields every served default must record.
LEVEL_EVIDENCE_FIELDS = ("measured_at", "method", "observations", "counterevidence")

#: An environment variable name (POSIX shell identifier shape).
_ENV_KEY_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
#: GPT and Claude keep the model's own default: the generated configuration
#: names no reasoning effort for them, so their entries must carry no level.
MODEL_DEFAULT_IDS = (
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _redacted_url(value: object) -> object:
    """A URL safe to print in a diagnostic (never its credential).

    A non-secret query parameter is kept: dropping the whole query made
    ``?api-version=2023`` and ``?api-version=2024`` print identically, hiding
    the drift this checker reports.
    """
    if not isinstance(value, str):
        return value
    try:
        from agent_common import redaction as _redaction
        from agent_common.model_runtime import _credential_key, redact_endpoint_url

        safe = redact_endpoint_url(value)
        try:
            query = urllib.parse.urlsplit(value).query
        except ValueError:
            query = ""
        kept = []
        for key, item in urllib.parse.parse_qsl(
            query.replace(";", "&"), keep_blank_values=True
        ):
            decoded_key = _redaction._decode_repeated(key)
            decoded_value = _redaction._decode_repeated(item)
            if (
                decoded_key is None
                or decoded_value is None
                or _credential_key(key)
                or _credential_key(decoded_key)
            ):
                continue
            kept.append(
                (
                    key,
                    _redaction._redact_value_text(
                        item, _credential_key, _redaction._authorization_key
                    ),
                )
            )
        if kept:
            safe += "?" + urllib.parse.urlencode(kept, doseq=True)
        return safe
    except Exception:  # noqa: BLE001 - a checker reports, never crashes
        # Last-resort textual scrub: keep the scheme/host/path and drop
        # userinfo/query, including the malformed triple-slash spelling.
        text = value.split("#", 1)[0].split("?", 1)[0]
        if "://" in text:
            scheme, _, rest = text.partition("://")
            rest = rest.lstrip("/")
            authority, separator, tail = rest.partition("/")
            authority = authority.rsplit("@", 1)[-1]
            return scheme + "://" + authority + separator + tail
        if "@" in text:
            return text.rsplit("@", 1)[-1]
        return text


def _safe_string(value: str) -> str:
    safe = _redacted_url(value)
    if not isinstance(safe, str):
        safe = str(safe)
    try:
        from agent_common import recovery

        safe = recovery.redact_text(safe)
    except Exception:  # noqa: BLE001 - a checker reports, never crashes
        pass
    return safe


def _safe_repr(value: object) -> str:
    """A display repr for an untrusted catalog value with credentials masked."""
    try:
        if isinstance(value, str):
            return repr(_safe_string(value))
        if isinstance(value, list):
            return "[%s]" % ", ".join(_safe_repr(item) for item in value)
        if isinstance(value, tuple):
            if len(value) == 1:
                return "(%s,)" % _safe_repr(value[0])
            return "(%s)" % ", ".join(_safe_repr(item) for item in value)
        if isinstance(value, dict):
            return "{%s}" % ", ".join(
                "%s: %s" % (_safe_repr(key), _safe_repr(item))
                for key, item in value.items()
            )
        if isinstance(value, (set, frozenset)):
            return "{%s}" % ", ".join(_safe_repr(item) for item in value)
        if isinstance(value, (bytes, bytearray)):
            return repr(_safe_string(bytes(value).decode("utf-8", "replace")))
    except Exception:  # noqa: BLE001 - a checker reports, never crashes
        return "<unprintable>"
    return repr(value)


def _iso_date(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _level_evidence_problems(model_id: str, entry: dict) -> list:
    """Why a served default is not backed by a recorded measurement."""
    problems = []
    safe_id = _safe_string(model_id)
    evidence = entry.get("default_reasoning_evidence")
    if not isinstance(evidence, dict):
        return [
            "%s: default_reasoning_level %s has no default_reasoning_evidence "
            "object; a served default is a measurement, not a literal"
            % (
                safe_id,
                _safe_repr(entry.get("default_reasoning_level")),
            )
        ]
    for field in LEVEL_EVIDENCE_FIELDS:
        value = evidence.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(
                "%s: default_reasoning_evidence is missing a non-empty %r"
                % (safe_id, field)
            )
    measured_at = evidence.get("measured_at")
    if isinstance(measured_at, str) and measured_at.strip() and not _iso_date(
        measured_at
    ):
        problems.append(
            "%s: default_reasoning_evidence measured_at %s is not a date"
            % (safe_id, _safe_repr(measured_at))
        )
    return problems


def _runtime_catalog_problems() -> list:
    """Problems the shared runtime's own loader reports for this catalog.

    The check used to compare JSON text only, so a field the runtime rejects (or
    silently ignores) was invisible to it.  Importing the loader in-process makes
    the check exercise the code that ships.
    """
    if str(COMMON) not in sys.path:
        sys.path.insert(0, str(COMMON))
    try:
        from agent_common import model_runtime
    except Exception as exc:  # the loader raises ConfigError on a bad document
        return ["the shared runtime cannot load this catalog: %s" % (exc,)]
    global_models = getattr(model_runtime, "AGENT_MODELS", None)
    if not isinstance(global_models, dict) or not global_models:
        return ["the shared runtime loaded an empty AGENT_MODELS table"]
    runtime_ids = {
        str(entry.get("id"))
        for entry in global_models.values()
        if isinstance(entry, dict) and entry.get("id")
    }
    problems = []
    for model_id in sorted(EXPECTED_MODEL_IDS - runtime_ids):
        problems.append(
            "the shared runtime AGENT_MODELS table is missing model id %s"
            % _safe_string(model_id)
        )
    for model_id in sorted(runtime_ids - EXPECTED_MODEL_IDS):
        problems.append(
            "the shared runtime AGENT_MODELS table has unexpected model id %s"
            % _safe_string(model_id)
        )
    return problems


def main() -> int:
    problems = []
    if not CANONICAL.is_file():
        print("missing canonical catalog: %s" % CANONICAL)
        return 1
    try:
        expected = digest(CANONICAL)
        document = json.loads(CANONICAL.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        # RecursionError is not a ValueError; a deeply nested document used to
        # escape this guard and crash the checker before it could print FAIL.
        print("FAIL cannot read canonical catalog %s: %s" % (CANONICAL, exc))
        return 1
    if not isinstance(document, dict):
        print("FAIL canonical catalog is not a JSON object")
        return 1
    updated_at = document.get("updated_at")
    if not _iso_date(updated_at):
        problems.append("bad updated_at %s" % _safe_repr(updated_at))
    models = document.get("models", [])
    if not isinstance(models, list):
        print("FAIL canonical catalog models is not a list")
        return 1
    schema_version = document.get("schema_version")
    # ``True == 1`` in Python, so an equality test alone accepted a boolean
    # schema_version as the integer 1.
    if type(schema_version) is not int or schema_version != 1:
        problems.append(
            "unsupported schema_version %s" % _safe_repr(schema_version)
        )
    seen = set()
    for entry in models:
        if not isinstance(entry, dict):
            problems.append(
                "catalog entry is not an object: %s" % _safe_repr(entry)
            )
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            problems.append("bad model id %s" % _safe_repr(model_id))
            continue
        if model_id in seen:
            problems.append(
                "duplicate model id %s" % _safe_repr(model_id)
            )
            continue
        seen.add(model_id)
        safe_id = _safe_string(model_id)
        context = entry.get("context_window")
        output = entry.get("max_tokens")
        if type(context) is not int or context <= 0:
            problems.append(
                "%s: bad context_window %s" % (safe_id, _safe_repr(context))
            )
        if type(output) is not int or output <= 0:
            problems.append(
                "%s: bad max_tokens %s" % (safe_id, _safe_repr(output))
            )
        elif type(context) is int and output >= context:
            problems.append(
                "%s: max_tokens %d does not fit context_window %d"
                % (safe_id, output, context)
            )
        sources = entry.get("source")
        if (
            not isinstance(sources, list)
            or not sources
            or not all(isinstance(item, str) and item.strip() for item in sources)
        ):
            problems.append("%s: missing source provenance" % safe_id)
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append("%s: bad name %s" % (safe_id, _safe_repr(name)))
        verified_at = entry.get("verified_at")
        if not verified_at:
            problems.append("%s: missing verified_at" % safe_id)
        elif not _iso_date(verified_at):
            problems.append(
                "%s: bad verified_at %s" % (safe_id, _safe_repr(verified_at))
            )
        # The runtime treats a missing chat_max_tokens as optional (and removes
        # it from the table); the checker used to require it, so a catalog the
        # runtime accepted was rejected here.
        chat = entry.get("chat_max_tokens")
        if chat is not None:
            if type(chat) is not int or chat <= 0:
                problems.append(
                    "%s: bad chat_max_tokens %s" % (safe_id, _safe_repr(chat))
                )
            elif type(context) is int and chat >= context:
                problems.append(
                    "%s: chat_max_tokens %d does not fit context_window %d"
                    % (safe_id, chat, context)
                )
            elif type(output) is int and chat < output:
                problems.append(
                    "%s: chat_max_tokens %d is below max_tokens %d"
                    % (safe_id, chat, output)
                )
        # The runtime rejects these at import; the checker used to report OK
        # and exit 0 for a catalog the runtime could not load.
        base_url = entry.get("base_url")
        if base_url is not None:
            if not isinstance(base_url, str) or not base_url.strip():
                problems.append(
                    "%s: bad base_url %s" % (safe_id, _safe_repr(base_url))
                )
            else:
                try:
                    parsed = urllib.parse.urlsplit(base_url)
                    host = parsed.hostname
                    port = parsed.port
                except ValueError:
                    problems.append(
                        "%s: bad base_url %r (invalid URL or port)"
                        % (safe_id, _redacted_url(base_url))
                    )
                else:
                    if not host:
                        problems.append(
                            "%s: base_url has no host: %r"
                            % (safe_id, _redacted_url(base_url))
                        )
                    elif port is not None and not 0 < port <= 65535:
                        problems.append(
                            "%s: base_url has an invalid port: %r"
                            % (safe_id, _redacted_url(base_url))
                        )
                    else:
                        try:
                            from agent_common.endpoint import (
                                split_endpoint_credentials,
                                _stored_endpoint_problem,
                            )

                            safe_base, _secret = split_endpoint_credentials(
                                base_url
                            )
                            problem = _stored_endpoint_problem(safe_base)
                        except Exception:  # noqa: BLE001 - checker reports, never crashes
                            problem = ""
                        if problem:
                            problems.append(
                                "%s: base_url is not a usable endpoint: %r"
                                % (safe_id, _redacted_url(base_url))
                            )
        for field in ("api_key_env", "provider"):
            value = entry.get(field)
            if value is not None and (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                problems.append(
                    "%s: bad %s %s"
                    % (safe_id, field, _safe_repr(value))
                )
            elif (
                field == "api_key_env"
                and isinstance(value, str)
                and not _ENV_KEY_NAME_RE.match(value)
            ):
                problems.append(
                    "%s: bad api_key_env %s"
                    % (safe_id, _safe_repr(value))
                )
        level = entry.get("default_reasoning_level")
        # Check the type before set membership: a list/dict level is
        # unhashable and used to abort the checker with a TypeError.
        if level is not None and (
            not isinstance(level, str) or level not in ALLOWED_DEFAULT_LEVELS
        ):
            problems.append(
                "%s: bad default_reasoning_level %s"
                % (safe_id, _safe_repr(level))
            )
        elif level is not None:
            problems.extend(_level_evidence_problems(model_id, entry))
        elif model_id not in MODEL_DEFAULT_IDS:
            problems.append(
                "%s: missing default_reasoning_level; a served model must "
                "declare its default reasoning level" % safe_id
            )
        if model_id in MODEL_DEFAULT_IDS and level is not None:
            problems.append(
                "%s: GPT and Claude keep the model's own default, so the entry "
                "must not carry default_reasoning_level %s"
                % (safe_id, _safe_repr(level))
            )
    problems.extend(_runtime_catalog_problems())
    compare_copies = "--copies" in sys.argv[1:]
    for path in COPIES if compare_copies else ():
        if not path.is_file():
            problems.append("missing copy: %s" % path)
            continue
        try:
            copy_digest = digest(path)
        except OSError as exc:
            # An unreadable copy is a specific FAIL, not a traceback that
            # aborts every other check.
            problems.append("cannot read copy %s: %s" % (path, exc))
            continue
        if copy_digest != expected:
            problems.append("copy differs from canonical: %s" % path)
    for model_id in sorted(EXPECTED_MODEL_IDS - seen):
        problems.append("missing expected model id %s" % model_id)
    for model_id in sorted(seen - EXPECTED_MODEL_IDS):
        problems.append("unexpected model id %s" % _safe_string(model_id))
    # Finally, exercise the loader this checker protects rather than only the
    # JSON shape: a catalog the runtime rejects (or interprets differently) must
    # not print OK.
    if not problems:
        try:
            from agent_common import model_runtime as runtime

            models_table = {
                name: dict(entry) for name, entry in runtime.AGENT_MODELS.items()
            }
            old_path = runtime._MODEL_CATALOG_PATH
            old_secrets = dict(runtime._CATALOG_BASE_SECRETS)
            try:
                runtime._MODEL_CATALOG_PATH = CANONICAL
                runtime._apply_model_catalog(models_table)
            finally:
                runtime._MODEL_CATALOG_PATH = old_path
                runtime._CATALOG_BASE_SECRETS = old_secrets
        except Exception as exc:  # noqa: BLE001 - a checker reports, never crashes
            problems.append(
                "the shared runtime does not accept this catalog: %s: %s"
                % (type(exc).__name__, exc)
            )
    try:
        from agent_common import redaction as _redaction_check

        if _redaction_check.VOCABULARY_PROBLEM:
            problems.append(
                "credential vocabulary problem: %s"
                % _redaction_check.VOCABULARY_PROBLEM
            )
    except Exception as exc:  # noqa: BLE001 - a checker reports, never crashes
        problems.append(
            "cannot check credential vocabulary: %s: %s"
            % (type(exc).__name__, exc)
        )
    if problems:
        for problem in problems:
            print("FAIL %s" % problem)
        return 1
    levels = {
        entry.get("id"): entry.get("default_reasoning_level")
        for entry in models
        if isinstance(entry, dict) and entry.get("default_reasoning_level")
    }
    if compare_copies:
        print(
            "OK %d models; defaults %s; canonical and %d submodule checkout(s) "
            "share sha256 %s"
            % (
                len(seen),
                ", ".join("%s=%s" % pair for pair in sorted(levels.items())),
                len(COPIES),
                expected[:16],
            )
        )
    else:
        print(
            "OK %d models; defaults %s; catalog sha256 %s (copies not compared: "
            "pass --copies at release time)"
            % (
                len(seen),
                ", ".join("%s=%s" % pair for pair in sorted(levels.items())),
                expected[:16],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
