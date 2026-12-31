#!/usr/bin/env python3
"""Verify the shared LLM retry/compaction policy in every checkout.

Canonical files: ``repos/agent-common/agent_common/llm_policy.json`` and
``repos/agent-common/agent_common/llm_retry.py``.  Each checkout mounts this
repository as the ``agent-common/`` submodule and imports the inner
``agent_common`` package.  This script also checks the derived
behaviour that matters:

* the schedule is 10s, 20s, ... capped at 3600s (ten retries);
* the compaction route names a second Dots key;
* the embedded ``DEFAULT_POLICY`` fallback matches the canonical JSON;
* the paper-refine adapters import the shared model runtime and use its retry
  schedule / DSH patch generator rather than carrying a second copy.

    python3 repos/agent-common/check_llm_policy.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping

COMMON = Path(__file__).resolve().parent
ROOT = COMMON.parent
CANONICAL_DIR = COMMON / "agent_common"
CANONICAL_JSON = CANONICAL_DIR / "llm_policy.json"
CANONICAL_MODULE = CANONICAL_DIR / "llm_retry.py"
COPIES = (
    ROOT / "generic-debug-pipeline" / "agent-common" / "agent_common",
    ROOT / "paper-refine" / "agent-common" / "agent_common",
    ROOT / "paper-refine-eval" / "agent-common" / "agent_common",
)
# ``$HOME/generic_debug_pipeline_working_copy`` is a disposable checkout that the
# next ``git pull && git checkout .`` overwrites, so it is deliberately not
# checked here (and not treated as a maintained copy by sync_llm_policy.sh).


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _ModelRuntimeAliases(set):
    """Module aliases (set-like, for backward compatibility) plus symbols."""

    def __init__(self, modules=(), symbols=()):
        super().__init__(modules)
        # Local imported name -> original symbol, so an aliased from-import can
        # still be resolved back to the attribute it provides.
        self.symbols = dict(symbols)


def _model_runtime_aliases(tree: ast.AST) -> _ModelRuntimeAliases:
    """Module aliases and directly imported symbols for ``model_runtime``.

    Handles ``import model_runtime``, ``import pkg.model_runtime [as m]``,
    ``from pkg import model_runtime``, and
    ``from pkg.model_runtime import RETRY_SCHEDULE, dsh_patch_text`` including
    aliased imports (the local name maps to the original symbol).
    """
    modules = set()
    symbols = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "model_runtime" or alias.name.endswith(
                    ".model_runtime"
                ):
                    modules.add(alias.asname or alias.name.split(".")[0])
                    modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if alias.name == "model_runtime":
                    # ``from pkg import model_runtime``
                    modules.add(alias.asname or alias.name)
                elif module == "model_runtime" or module.endswith(
                    ".model_runtime"
                ):
                    # ``from pkg.model_runtime import SYMBOL [as LOCAL]``
                    symbols[alias.asname or alias.name] = alias.name
    return _ModelRuntimeAliases(modules, symbols)


def _dotted_name(node: ast.AST) -> str:
    """The dotted spelling of a Name/Attribute chain, or ``""``."""
    parts = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return ""
    parts.append(current.id)
    return ".".join(reversed(parts))


def _uses_symbol(tree: ast.AST, name: str) -> bool:
    """Whether ``name`` is loaded somewhere outside an import statement."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
        ):
            return True
    return False


def _uses_attribute(tree: ast.AST, aliases: set, attribute: str) -> bool:
    symbols = getattr(aliases, "symbols", {})
    for local, original in symbols.items():
        if original == attribute and _uses_symbol(tree, local):
            return True
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and node.attr == attribute):
            continue
        dotted = _dotted_name(node.value)
        if not dotted:
            continue
        if any(
            dotted == module
            or dotted.endswith("." + module)
            or module.endswith("." + dotted)
            for module in aliases
        ):
            return True
    return False


def main() -> int:
    problems = []
    if not CANONICAL_JSON.is_file():
        print("missing canonical policy: %s" % CANONICAL_JSON)
        return 1
    if not CANONICAL_MODULE.is_file():
        print("missing canonical helper: %s" % CANONICAL_MODULE)
        return 1

    # An equal sha256 only proves the copies agree.  Compile and execute the
    # canonical module so a syntactically invalid or unimportable helper fails
    # the check instead of being reported as OK.
    try:
        code = compile(
            CANONICAL_MODULE.read_text(encoding="utf-8"),
            str(CANONICAL_MODULE),
            "exec",
        )
        exec(
            code,
            {"__name__": "_checked_llm_retry", "__file__": str(CANONICAL_MODULE)},
        )
    except Exception as exc:  # noqa: BLE001 - a checker reports, never crashes
        problems.append(
            "%s is not importable Python: %s: %s"
            % (CANONICAL_MODULE, type(exc).__name__, exc)
        )

    try:
        policy_digest = digest(CANONICAL_JSON)
        document = json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        # RecursionError is not a ValueError; a deeply nested document used to
        # escape this guard and crash the checker before it could print FAIL.
        print("FAIL cannot read canonical policy %s: %s" % (CANONICAL_JSON, exc))
        return 1
    if not isinstance(document, dict):
        print("FAIL canonical policy is not a JSON object")
        return 1
    # A future/incompatible schema is not a tuning refresh; the runtime merge
    # ignores schema_version, so the checker must pin it.
    if type(document.get("schema_version")) is not int or document.get(
        "schema_version"
    ) != 1:
        problems.append(
            "unsupported schema_version %r" % (document.get("schema_version"),)
        )
    description = document.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("the policy must carry a non-empty description")
    # The checker must not accept a policy that load_policy would reject and
    # silently replace with the defaults.  Import here, after the syntax check,
    # so an invalid canonical module is reported instead of crashing the checker
    # before it can print anything.
    try:
        from agent_common import llm_retry as _llm_retry
    except Exception as exc:  # noqa: BLE001 - a checker reports, never crashes
        problems.append(
            "cannot import agent_common.llm_retry: %s: %s"
            % (type(exc).__name__, exc)
        )
        _llm_retry = None
    if _llm_retry is None:
        for problem in problems:
            print("FAIL %s" % problem)
        return 1
    try:
        merged_policy = _llm_retry._merge_policy(document, _require_schema=True)
    except (TypeError, ValueError, OverflowError) as exc:
        problems.append("the runtime rejects this policy: %s" % exc)
        # The derived schedule below reads the same unvalidated values; a
        # rejected policy must be reported, not crash float()/int().
        for problem in problems:
            print("FAIL %s" % problem)
        return 1
    # Derive the schedule from the merged policy: the runtime treats a null
    # field as absent and fills it from the defaults, so reading the raw
    # document here used to crash int()/float() on a policy the runtime accepts.
    retry = merged_policy.get("retry")
    if not isinstance(retry, Mapping):
        retry = {}
    expected = [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 3600]
    initial = float(retry.get("initial_delay_seconds", 0))
    multiplier = float(retry.get("multiplier", 0))
    maximum = float(retry.get("max_delay_seconds", 0))
    max_retries = int(retry.get("max_retries", 0))
    try:
        schedule = [
            min(initial * multiplier ** index, maximum)
            for index in range(max_retries)
        ]
    except (OverflowError, TypeError, ValueError) as exc:
        # ``_merge_policy`` accepts a finite but huge multiplier such as 1e308;
        # the runtime's RetrySchedule.delay handles the overflow, so the
        # checker must report it rather than crash.
        problems.append("cannot derive the retry schedule: %s" % exc)
        schedule = None
    if schedule is not None and schedule != expected:
        problems.append("retry schedule is %r, expected %r" % (schedule, expected))
    if "RATE_LIMIT" not in (retry.get("retryable_error_codes") or []):
        problems.append("RATE_LIMIT is not retryable")
    if 429 not in (retry.get("retryable_http_statuses") or []):
        problems.append("HTTP 429 is not retryable")

    dots = document.get("dots")
    if not isinstance(dots, Mapping):
        # Report the actual shape error.  Substituting {} here compared two
        # missing values and told the operator the two key variables were the
        # same, hiding the real cause.
        problems.append("dots must be a mapping, got %r" % (dots,))
        dots = {}
    else:
        if dots.get("regular_api_key_env") == dots.get("compaction_api_key_env"):
            problems.append("regular and compaction Dots keys are the same variable")
        if not dots.get("compaction_provider"):
            problems.append("no dedicated compaction provider is declared")
    # ``llm_retry.py`` documents DEFAULT_POLICY as the fallback to keep in sync
    # with this file; compare it (the metadata keys are intentionally absent).
    for section in ("retry", "dots", "compaction"):
        if document.get(section) != _llm_retry.DEFAULT_POLICY.get(section):
            problems.append(
                "canonical %s differs from llm_retry.DEFAULT_POLICY; keep the "
                "embedded fallback in sync" % section
            )
    compaction = document.get("compaction")
    if not isinstance(compaction, Mapping):
        compaction = {}
    if int(compaction.get("summarization_max_tokens") or 0) <= 0:
        problems.append("summarization_max_tokens is not a positive bound")

    # Comparing the three submodule copies is a release-time operation
    # (--copies): while a canonical edit is rolled out each checkout pins the
    # previous commit, and a gate that fails during every bump is ignored.
    for directory in (COPIES if "--copies" in sys.argv[1:] else ()):
        for name in ("llm_policy.json", "llm_retry.py"):
            copy = directory / name
            if not copy.is_file():
                problems.append("missing copy: %s" % copy)
                continue
            try:
                copy_digest = digest(copy)
                canonical_copy_digest = digest(CANONICAL_DIR / name)
            except OSError as exc:
                problems.append(
                    "cannot read %s copy %s: %s" % (name, copy, exc)
                )
                continue
            if copy_digest != canonical_copy_digest:
                problems.append("copy differs from canonical: %s" % copy)

    # The paper-refine adapters now consume the shared runtime rather than
    # carrying a second copy of the retry constants/provider YAML.
    for name in ("paper_dots_agent.py", "paper_qwen_agent.py",
                 "paper_model_agent.py"):
        adapter = ROOT / "paper-refine" / name
        if not adapter.is_file():
            # An initialized paper-refine checkout must carry the adapter; a
            # missing file used to be silently skipped, so the final OK claimed
            # the shared-runtime wiring had been inspected when it had not.
            if (ROOT / "paper-refine").is_dir():
                problems.append("missing adapter: %s" % adapter)
            continue
        try:
            text = adapter.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            # A binary or unreadable adapter is the malformed-repository case a
            # checker must report as FAIL, not abort with a traceback.
            problems.append("cannot read adapter %s: %s" % (adapter, exc))
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            problems.append("cannot parse adapter %s: %s" % (adapter, exc))
            continue
        aliases = _model_runtime_aliases(tree)
        if not aliases and not aliases.symbols:
            problems.append("%s does not import the shared model runtime" % adapter)
            continue
        # Parse the wiring instead of searching for one exact spelling: a
        # comment/dead string used to satisfy the check while a valid alias
        # failed it.
        # Every adapter must generate its DSH patch through the shared
        # runtime; paper_model_agent.py used to be checked only for importing
        # the runtime, so replacing its wrapper with a local copy still passed.
        if not _uses_attribute(tree, aliases, "dsh_patch_text"):
            problems.append("%s does not generate its DSH patch via common" % adapter)
        if name in ("paper_dots_agent.py", "paper_qwen_agent.py"):
            if not _uses_attribute(tree, aliases, "RETRY_SCHEDULE"):
                problems.append("%s does not use the shared retry schedule" % adapter)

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
    if "--copies" in sys.argv[1:]:
        print(
            "OK schedule %r; canonical and %d submodule checkout(s) share sha256 %s"
            % (expected, len(COPIES), policy_digest[:16])
        )
    else:
        print(
            "OK schedule %r; canonical sha256 %s (copies not compared: pass "
            "--copies at release time)" % (expected, policy_digest[:16])
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
