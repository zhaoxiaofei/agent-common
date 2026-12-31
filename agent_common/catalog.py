"""The model catalog: validation and the overlay onto the runtime's model table.

``model_catalog.json`` is the one place a model's context window, output caps,
default reasoning level, provider route and base URL are declared.  This module
validates that document and overlays it onto the caller's table; it owns no
state -- the caller passes the table and the missing-catalog policy in -- so the
runtime stays the single owner of ``AGENT_MODELS``.

Example:
    ``overlay_catalog(table, path, missing_is_fatal=True)`` raises
    ``ConfigError`` for a malformed document instead of leaving a half-updated
    table.

Counterexample:
    A tolerated missing catalog returns ``None`` and changes nothing; do not read
    that as an empty secret map.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .endpoint import _stored_endpoint_problem, split_endpoint_credentials
from .errors import config_error
from .recovery import redact_value

#: An environment variable name (POSIX shell identifier shape).
_ENV_KEY_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


#: Facts owned by the shared catalog.  Every reload drops them before applying
#: the new document, so a value the new catalog no longer supplies cannot
#: survive as a stale overlay.
_CATALOG_OWNED_MODEL_KEYS = (
    "context_window",
    "max_tokens",
    "chat_max_tokens",
    "default_reasoning_level",
    "dsh_provider",
    "base_url",
    "api_key_env",
)

#: Levels a catalog may name as a model's default.  ``off`` is a per-run
#: override, not a deployment default (``check_model_catalog`` pins the same
#: vocabulary).  Defined before the import-time catalog load below, which
#: cannot yet use ``REASONING_EFFORT_LEVELS`` declared later in the module.
_CATALOG_DEFAULT_LEVELS = frozenset(
    # "none"/"off" are levels a deployment may serve: a model that reasons
    # until the completion budget runs out must be able to declare "off".
    {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}
)

#: Evidence fields every served default must record
#: (``check_model_catalog.LEVEL_EVIDENCE_FIELDS`` pins the same contract).
_LEVEL_EVIDENCE_FIELDS = (
    "measured_at",
    "method",
    "observations",
    "counterevidence",
)


def _reasoning_evidence_problem(
    name: str, entry: Dict[str, Any], path: Path
) -> str:
    """Why a served default lacks its measurement record, or ``""``."""
    evidence = entry.get("default_reasoning_evidence")
    if not isinstance(evidence, dict):
        return (
            "model %r: default_reasoning_level %r has no "
            "default_reasoning_evidence object; a served default is a "
            "measurement, not a literal in %s"
            % (name, entry.get("default_reasoning_level"), path)
        )
    for field in _LEVEL_EVIDENCE_FIELDS:
        value = evidence.get(field)
        if not isinstance(value, str) or not value.strip():
            return (
                "model %r: default_reasoning_evidence is missing a "
                "non-empty %r in %s" % (name, field, path)
            )
    measured_at = evidence.get("measured_at")
    try:
        datetime.date.fromisoformat(measured_at)
    except (TypeError, ValueError):
        return (
            "model %r: default_reasoning_evidence measured_at %r is not a "
            "date in %s" % (name, measured_at, path)
        )
    return ""


def _entry_metadata_problem(
    name: str, entry: Dict[str, Any], path: Path
) -> str:
    """Why an entry lacks the provenance metadata the checker requires, or ``""``."""
    sources = entry.get("source")
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(item, str) and item.strip() for item in sources)
    ):
        return "model %r: missing source provenance in %s" % (name, path)
    model_name = entry.get("name")
    if not isinstance(model_name, str) or not model_name.strip():
        return "model %r: name must be a non-empty string in %s" % (name, path)
    verified_at = entry.get("verified_at")
    if not isinstance(verified_at, str) or not verified_at.strip():
        return "model %r: missing verified_at in %s" % (name, path)
    try:
        datetime.date.fromisoformat(verified_at)
    except ValueError:
        return (
            "model %r: verified_at %r is not a date in %s"
            % (name, verified_at, path)
        )
    return ""


def overlay_catalog(
    models: Dict[str, Dict[str, Any]], path: Path, *, missing_is_fatal: bool
) -> Optional[Dict[str, str]]:
    """Overlay the catalog at ``path`` onto ``models``; return its base-url secrets.

    Nothing is written until every model has been validated, so a later invalid
    entry cannot leave an earlier model half-updated.  ``models`` is the caller's
    table (this module owns no state), and ``missing_is_fatal`` is the caller's
    policy for a checkout that has no catalog yet.

    Returns ``{model: secret}`` for the endpoints whose credential was split out
    of a catalog ``base_url``, or ``None`` when a missing catalog was tolerated
    (nothing was applied, so the caller must keep its previous secrets).

    Example:
        ``overlay_catalog(AGENT_MODELS, Path("model_catalog.json"),
        missing_is_fatal=False)`` returns ``{}`` for a catalog whose base URLs
        carry no credential.

    Counterexample:
        ``None`` is not "no secrets": it means the overlay did not run, and a
        caller that read it as ``{}`` and overwrote its stored secrets would lose
        the credential of an endpoint it already configured.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, dict):
            # ``document.get`` on a list/string/null raised a raw AttributeError,
            # which is not in the malformed-catalog tuple below and escaped the
            # documented ConfigError contract.
            raise config_error(
                "the shared model catalog %s must be a JSON object, not %s"
                % (path, type(document).__name__)
            )
        # The checker rejects an unsupported schema_version, but the runtime
        # used to ignore it: a future document could load with silently
        # different semantics while check_model_catalog passed on another
        # file.  Require the same exact integer contract here.
        if type(document.get("schema_version")) is not int or document.get(
            "schema_version"
        ) != 1:
            raise config_error(
                "unsupported schema_version %r in %s"
                % (document.get("schema_version"), path)
            )
        try:
            datetime.date.fromisoformat(document.get("updated_at"))
        except (TypeError, ValueError):
            raise config_error("bad updated_at date in %s" % path) from None
        by_id: Dict[str, Dict[str, Any]] = {}
        base_secrets: Dict[str, str] = {}
        if not isinstance(document.get("models"), list):
            raise config_error("model catalog models must be a list in %s" % path)
        for entry in document["models"]:
            model_id = entry["id"]
            if not isinstance(model_id, str) or not model_id:
                raise config_error("model id must be a non-empty string in %s" % path)
            if model_id in by_id:
                # check_model_catalog rejects duplicates, but the runtime used
                # to keep whichever entry came last.
                raise config_error(
                    "duplicate model id %r in %s"
                    % (model_id, path)
                )
            by_id[model_id] = entry
        pending: Dict[str, Dict[str, Any]] = {}
        stale: Dict[str, Tuple[str, ...]] = {}
        referenced_ids = set()

        def validate_entry(name: str, facts: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
            base_secret = ""
            # ``int(...)`` used to accept 32768.9 and "150000", silently
            # changing the cap while check_model_catalog rejected the same
            # document.  Require the exact JSON integer type both places accept.
            for capacity in ("context_window", "max_tokens"):
                if type(facts[capacity]) is not int:
                    raise config_error(
                        "model %r: %s %r must be an integer in %s"
                        % (
                            name,
                            capacity,
                            facts[capacity],
                            path,
                        )
                    )
            metadata_problem = _entry_metadata_problem(name, facts, path)
            if metadata_problem:
                raise config_error(metadata_problem)
            context_window = facts["context_window"]
            max_tokens = facts["max_tokens"]
            if max_tokens <= 0 or context_window <= max_tokens:
                raise config_error(
                    "model %r: max_tokens %d must be positive and below "
                    "context_window %d in %s"
                    % (name, max_tokens, context_window, path)
                )
            update: Dict[str, Any] = {
                "context_window": context_window,
                "max_tokens": max_tokens,
            }
            chat_max_tokens = facts.get("chat_max_tokens")
            if chat_max_tokens is not None:
                if type(chat_max_tokens) is not int:
                    raise config_error(
                        "model %r: chat_max_tokens %r must be an integer in %s"
                        % (
                            name,
                            chat_max_tokens,
                            path,
                        )
                    )
                if (
                    chat_max_tokens <= 0
                    or chat_max_tokens < max_tokens
                    or chat_max_tokens >= context_window
                ):
                    raise config_error(
                        "model %r: chat_max_tokens %d must be positive, at "
                        "least max_tokens %d and below context_window %d in %s"
                        % (
                            name,
                            chat_max_tokens,
                            max_tokens,
                            context_window,
                            path,
                        )
                    )
                update["chat_max_tokens"] = chat_max_tokens
            default_level = facts.get("default_reasoning_level")
            # Only a missing/None field is absent.  A present but falsy value
            # (``[]``, ``0``, ``False``, ``{}``) was silently dropped here while
            # check_model_catalog rejected it, leaving the model on a hard-coded
            # fallback instead of failing the atomic reload.
            if default_level is not None:
                if (
                    not isinstance(default_level, str)
                    or default_level not in _CATALOG_DEFAULT_LEVELS
                ):
                    raise config_error(
                        "model %r: default_reasoning_level %r is not one of %s "
                        "in %s"
                        % (
                            name,
                            default_level,
                            ", ".join(sorted(_CATALOG_DEFAULT_LEVELS)),
                            path,
                        )
                    )
                evidence_problem = _reasoning_evidence_problem(
                    name, facts, path
                )
                if evidence_problem:
                    raise config_error(evidence_problem)
                update["default_reasoning_level"] = default_level
            # The catalog is also the one source for the provider route: the
            # runtime used to keep separate QWEN_/DOTS_ base-URL and key-env
            # literals that a catalog edit could not reach.
            # Only a missing/None field is absent.  A present but falsy value
            # (``[]``, ``0``, ``""``) was silently dropped by a truthiness
            # guard, leaving the model on a hard-coded fallback provider.
            if "provider" in facts and facts["provider"] is not None:
                provider = facts["provider"]
                # A list/dict provider used to become its repr and reach the
                # generated patch as a bogus provider id.  The catalog is the
                # routing source of truth, so reject it on reload.
                if (
                    not isinstance(provider, str)
                    or not provider.strip()
                    or provider != provider.strip()
                ):
                    raise config_error(
                        "model %r: provider %r must be a non-empty string "
                        "without surrounding whitespace in %s"
                        % (name, redact_value(provider), path)
                    )
                update["dsh_provider"] = provider
            if "base_url" in facts and facts["base_url"] is not None:
                # Only absent/None means absent.  A present falsy value
                # (``[]``, ``0``, ``False``, ``""``) was dropped by the old
                # truthiness guard, so the import kept the built-in localhost
                # fallback instead of rejecting the malformed catalog.
                raw_base = facts["base_url"]
                if not isinstance(raw_base, str) or not raw_base.strip():
                    raise config_error(
                        "model %r: base_url %r must be a non-empty string in %s"
                        % (name, redact_value(raw_base), path)
                    )
                # The catalog is a shared, agent-readable artifact.  Keep the
                # public table and the exported constants credential-free and
                # carry the live secret separately.
                safe_base, base_secret = split_endpoint_credentials(raw_base)
                # Validate the URL shape at load time; the DSH route fails on
                # a bad base only when a run is configured, while the Claude
                # route silently exported it to the child.  Raised directly
                # rather than through try/except: the error class is the host's
                # (rebindable) one, which this module cannot name in a clause.
                problem = _stored_endpoint_problem(safe_base)
                if problem:
                    raise config_error(
                        "model %r: base_url in %s is not a usable endpoint: %s"
                        % (name, path, problem)
                    ) from None
                update["base_url"] = safe_base
            if "api_key_env" in facts and facts["api_key_env"] is not None:
                key_env = facts["api_key_env"]
                # 123 used to become the environment variable name "123";
                # a non-string key env cannot name a usable credential source.
                if (
                    not isinstance(key_env, str)
                    or not key_env.strip()
                    or key_env != key_env.strip()
                ):
                    raise config_error(
                        "model %r: api_key_env must be a non-empty string "
                        "without surrounding whitespace in %s"
                        % (name, path)
                    )
                if not _ENV_KEY_NAME_RE.match(key_env):
                    raise config_error(
                        "model %r: api_key_env must be an environment variable "
                        "name (letters, digits or underscore, not starting with "
                        "a digit) in %s" % (name, path)
                    )
                update["api_key_env"] = key_env
            return update, base_secret

        for name, entry in models.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                # A table entry without an id used to reach ``entry["id"]`` and
                # surface as "the catalog is malformed: 'id'" -- blaming the
                # document for the caller's table.
                raise config_error(
                    "the model table entry %r has no string 'id'; it cannot be "
                    "matched against %s" % (name, path)
                )
            facts = by_id.get(entry["id"])
            if facts is None:
                raise config_error(
                    "model %r (%s) is missing from %s"
                    % (name, entry["id"], path)
                )
            referenced_ids.add(entry["id"])
            update, base_secret = validate_entry(name, facts)
            pending[name] = update
            # A field the previous catalog supplied must disappear when the new
            # catalog omits it; an overlay would otherwise leave it stale and
            # _refresh_catalog_constants would re-export the old value.
            stale[name] = tuple(
                key for key in _CATALOG_OWNED_MODEL_KEYS if key not in update
            )
            if base_secret:
                base_secrets[name] = base_secret
        # Validate every catalog entry, not only those referenced by the
        # caller's table: a reduced/empty table must not accept a malformed
        # document that the full runtime would reject.
        for model_id, facts in by_id.items():
            if model_id not in referenced_ids:
                validate_entry(model_id, facts)
        for name, update in pending.items():
            for key in stale[name]:
                models[name].pop(key, None)
            models[name].update(update)
        return dict(base_secrets)
    except FileNotFoundError as exc:
        # A checkout refreshed from upstream may not carry the catalog yet (the
        # adapter fallbacks below already document that case). Keep the table's
        # documented default capacities instead of failing the import, so setup
        # can still report a genuinely missing asset rather than dying in a
        # raw traceback before its own manifest check runs.
        if missing_is_fatal:
            raise config_error(
                "cannot read the shared model catalog %s: %s (copy it beside "
                "model_runtime.py)" % (path, exc)
            ) from exc
        return None
    except OSError as exc:
        raise config_error(
            "cannot read the shared model catalog %s: %s (copy it beside "
            "model_runtime.py)" % (path, exc)
        ) from exc
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise config_error(
            "the shared model catalog %s is malformed: %s"
            % (path, exc)
        ) from exc
