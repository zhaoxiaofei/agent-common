# agent_common public API

This is the supported surface for another repository that mounts
`agent-common` as a submodule.  The import package is `agent_common`; the
project directory is `agent-common` (hyphenated).

```python
import sys
sys.path.insert(0, "/path/to/checkout/agent-common")

from agent_common import (
    agent_cli, catalog, chat, components, dsh_events, endpoint, errors,
    llm_retry, model_runtime, pausetime, proxy, recovery, redaction, testperf,
)
```

Every public function and callable method has a docstring with at least one
`Example` and one `Counterexample`; public properties are documented with the
same `Example`/`Counterexample` contract, and `test_public_api_docs.py`
enforces it.  The complete list of public module-level functions and classes
is in the public symbol index below, and `test_public_api_docs.py` checks that
every one is named there.  Names beginning with `_` are private and may change
without notice.

## Package identity

A run must be able to name the runtime that produced it.  `describe()` returns
the JSON-safe identity every consumer is expected to write into its run record;
`python3 -m agent_common --version` prints it from a frozen root.

```python
import agent_common

record = agent_common.describe()
# {"name": "agent-common", "version": "0.9.10", "commit": "...",
#  "dirty": False, "source": "git"}
```

The commit is resolved from `AGENT_COMMON_COMMIT`, then a `COMMIT` file beside
the package, then *this package's own* git work tree -- never an outer repository
that merely contains the copy, which would attribute the copy to code it never
came from.  A copy that can resolve neither reports `"unknown"` (never `None`),
and `source_dirty()` reports `False` when it cannot tell, so an unknown state
cannot make every run look modified.

Counterexample: `describe()["commit"] == "unknown"` is a fact about the copy, not
a licence to omit the field — record it and investigate why the copy lost its
provenance.

## `components` — the component manifest of a copy

A frozen root carries copies of a driver repository and its submodules, and no
copy has a `.git`, so `collect_components(checkout)` reads the commits from the
checkout with git and `write_manifest(root, rows)` writes `repo-commits.json` at
the copy's **top level** (never inside a digest-covered asset directory).  The
document carries the per-copy `copy_id` (a U-ID generated once and preserved
across rewrites) and one `{path, commit, dirty}` row per repository.

```python
from agent_common import components

rows = components.collect_components(Path("repos/paper-refine"))
document = components.write_manifest(Path("root"), rows)
# {"copy_id": "f2c9…", "generated_at": "...", "repos": [{"path": ".", ...}, ...]}
components.manifest_problems(Path("root"))   # [] when the manifest matches git
```

`describe()` does **not** read the manifest: a package can be copied anywhere, so
an implicit ancestor walk would make its identity depend on the layout around it.
The manifest is the root's record; `check_repo_commits.py` (in `make check`) is
what keeps it honest in a checkout that still has git.

Counterexample: a manifest inside `agent-common/` is wrong -- the bundle digest
covers that directory, so the file would make the copy disagree with its source.

## `catalog` — the model catalog's validation and overlay

`model_catalog.json` is the one place a model's context window, output caps,
default reasoning level, provider route and base URL are declared.
`overlay_catalog(models, path, missing_is_fatal=...)` validates the document and
overlays it onto the caller's table; it owns no state, so the runtime stays the
single owner of `AGENT_MODELS`.

```python
from pathlib import Path
from agent_common import catalog, model_runtime

# The caller supplies the catalog path; no private runtime name is needed.
catalog_path = Path("/path/to/checkout/agent-common/agent_common/model_catalog.json")
secrets = catalog.overlay_catalog(
    model_runtime.AGENT_MODELS, catalog_path,
    missing_is_fatal=False,
)
# {} (or {model: base_url_credential}); None when a missing catalog was tolerated
```

Counterexample: `None` is not "no secrets".  It means the overlay did not run (a
checkout without a catalog and a non-fatal policy), and the caller must keep its
previous secrets instead of overwriting them with an empty map.

## `proxy` — loopback request-preparation and compaction proxies

`start_prep_proxy(target_base, prep)` starts a `127.0.0.1` server that merges a
provider's `prep` object into the child's outgoing JSON; it returns the base URL
the child should be pointed at.  `start_compaction_proxy(target_base)` does the
same for the Dots summariser with the shared retry schedule.

```python
from agent_common import proxy

base, err = proxy.start_prep_proxy("https://host/v1", {"temperature": 0})
# ("http://127.0.0.1:41234/v1", "")
proxy.stop_prep_proxy(base)
```

Both refuse redirects and hop-by-hop headers, bound the request body, and never
forward a credential-bearing query.  The module reads the two stateful facts it
needs (the selection's provider settings and the retry schedule) through a
call-time import of `model_runtime`, which is why it can live outside it.

Counterexample: a proxied base URL is not a record value -- it names loopback
and a live port, not the provider.

## `endpoint` — endpoint URLs, credential splitting and record redaction

An endpoint URL is where a credential hides in plain sight: userinfo, a
credential-named query parameter, a fragment.  `split_endpoint_credentials`
returns the URL a live request may carry plus the secret moved to the key
channel; `endpoint_credentials` says what a URL still carries (the rejection
message); `redact_endpoint_url` is the record-safe form; `endpoint_base`
normalizes a `/chat/completions` URL to the provider base.

```python
from agent_common import endpoint

endpoint.split_endpoint_credentials("https://u:pw@host/v1?api_key=S")
# ("https://host/v1", "pw")
endpoint.endpoint_credentials("https://host/v1#api_key=S")
# "fragment parameter 'api_key'"
endpoint.endpoint_base("https://host/v1/chat/completions")
# "https://host/v1"
```

The module lives beside `redaction` rather than inside `model_runtime` so a
provider module can use it without the runtime's catalog state; it raises
through `errors.config_error`, so a host that rebinds
`model_runtime.ConfigError` still catches a bad endpoint.

Counterexample: `redact_endpoint_url` is for records, not for a live request --
it drops the query, and the request may need `model=`.

## `errors` — the shared error taxonomy

`ConfigError` is the one configuration error the package raises.  It lives in
`agent_common/errors.py` rather than in `model_runtime` so a sibling module
(endpoint parsing, provider generation) can raise the same class without
importing the runtime, and so the host repository's rebinding of
`model_runtime.ConfigError` keeps applying to every raise site.

```python
from agent_common import errors, model_runtime

try:
    model_runtime.resolve_agent_selection(model="unknown")
except model_runtime.ConfigError as exc:      # the same class as errors.ConfigError
    print(exc)
```

A host that rebinds `model_runtime.ConfigError` to its own class (GDP does) keeps
its error hierarchy: `model_runtime` raises its module attribute, and a sibling
module raises `errors.config_error(message)`, which resolves that attribute at
call time.  Raising `errors.ConfigError` directly from a sibling would bypass the
rebinding and reach the host as an internal error.

Counterexample: do not identify the class by `type(exc).__module__ ==
"agent_common.model_runtime"`; the class may live in a sibling module, so match
the `agent_common` package and the class name (as GDP's adapter now does).

## `redaction` — the one credential vocabulary

`model_runtime`, `recovery` and `llm_retry` all classify a key as a credential
through this module; the vocabulary is data in `credential_names.json` beside
the package.  Before the module existed each file carried its own frozenset and
they drifted (`tokens` was a credential in two of the three, and the retry proxy
missed a dotted `db.password`), so the same secret could be masked on one path
and written to a journal on another.

```python
from agent_common import redaction

redaction.credential_key("api_key")            # True
redaction.credential_key("X-Amz-Signature")    # True
redaction.credential_key("prompt_tokens")      # False (a usage counter)
redaction.query_carries_credential("a=1;token=S")   # True
```

`load_vocabulary()` returns `(names, suffixes, problem)` and never raises: a
damaged vocabulary falls back to a small embedded set and records why in
`VOCABULARY_PROBLEM`, which the shared check treats as a failure.  A missing file
must never mean "nothing is a credential".

Counterexample: pass `names=`/`suffixes=` only to honour a consumer's live
extension of the vocabulary; do not fork the JSON file, or the drift returns.

## `model_runtime` — model/harness/provider resolution

Use this module when you need to turn operator options into a concrete
provider route, generate a harness patch, or record a secret-free selection.

Typical flow:

```python
selection = model_runtime.resolve_agent_selection(
    harness="dsh", model="dots3-note-preview"
)
patch_yaml = model_runtime.dsh_patch_text(selection)
env = model_runtime.selection_env(selection)
record = selection.to_record()
```

Key entry points:

| Function | Purpose |
| --- | --- |
| `resolve_agent_selection` | Validate `(harness, model, api_key, ...)` and return an `AgentSelection`. |
| `pair_from_options` | Fill a missing harness/model axis from the other axis or the defaults. |
| `dsh_patch_text` | Generate the DSH `--patch` overlay for the selection. |
| `codex_provider_args` | Generate `codex exec -c` provider overrides. |
| `claude_environment` / `claude_model_arg` | Point Claude Code at the selected provider. |
| `selection_env` | Child-process credential environment (never persisted); pass the same `endpoint_api_key_env` given to `dsh_patch_text`. |
| `effective_agent_model` / `AgentSelection.to_record` | Secret-free run record. |
| `default_reasoning_level` | The catalog default level for a named model (`None` when the model keeps its own default). |
| `model_fact` | One catalog fact (context window, caps, default level) for a named model; the way a consumer reads a shared setting. |
| `reasoning_effort_override` | The operator's `--reasoning-effort` value (from `PAPER_AGENT_REASONING_EFFORT`), or `None`. |
| `normalize_reasoning_effort` | The generic level translated to the level a model's wire accepts. |
| `endpoint_base` / `endpoint_query_model` / `endpoint_credentials` | Parse and validate custom endpoints. |
| `redact_endpoint_url` / `redact_prep_object` | Remove credentials from recorded artifacts. |
| `start_prep_proxy` / `stop_prep_proxy` | Merge a prep object into outgoing requests. |
| `start_compaction_proxy` / `stop_compaction_proxy` | Retrying proxy for the Dots compaction route. |

Counterexample: do not feed `AgentSelection.to_record()["model"]` back into a
live request for a custom endpoint — it is redacted.  Keep the live selection.

## `model_runtime` reasoning defaults

`default_reasoning_level(model)` returns the level the shared catalog records
as the deployment's default: `high` for `deepseek-flash`, `high` for
`dots3-note-preview` and `medium` for `qwen38-27b`.  Each served default carries a
`default_reasoning_evidence` record in the catalog (measured_at, method,
observations, counterevidence) and `check_model_catalog.py` refuses a level
without one: a default is a measurement, not a literal.  The qwen entry records why
`medium` is served although it can starve: on long manuscripts it spent the whole
completion budget on reasoning and answered nothing on more than 1,800 logged
calls, so both consumers retry once at `none`. Serving `none` by default was
rejected -- it removes reasoning from every call, including the short ones that
never starved, and leaves the consumers no level to step down to.  It returns `None` for
GPT and Claude (their harness configuration sends no effort, so the model's own
default applies) and for the `default` sentinel or a custom endpoint.

`model_fact(model, field, default=None)` exposes the rest of the catalog the
same way — `context_window`, `max_tokens`, `chat_max_tokens` — and
`default_reasoning_level` is a typed shortcut for the reasoning field.
`dsh_patch_text` and `codex_provider_args` already apply the effort, so a
consumer that only needs the number (for an adapter default, a log line or a
documented table) should call these helpers instead of hard-coding a literal.
The one operator override is `PAPER_AGENT_REASONING_EFFORT`; there are no
per-family reasoning variables.

`reasoning_effort_override()` returns the shared
`PAPER_AGENT_REASONING_EFFORT` value (the channel a consumer's
`--reasoning-effort` flag exports),
and `normalize_reasoning_effort(model, level)` translates the generic
`off|minimal|low|medium|high|xhigh|max` vocabulary to the level the model's
wire accepts.  A consumer should set the environment variable (or pass the
level through) rather than read a family-specific variable.

Counterexample: `default_reasoning_level("gpt-sol") is None` is not an error;
substituting `"high"` for it would override the model's own default.

Policy flags (set before the first real request):

- `REJECT_ENDPOINT_CREDENTIALS` — reject URLs with userinfo/credential query
  parameters.  GDP opts out because it strips them for the generated patch.
- `MISSING_CATALOG_IS_FATAL` — make a missing model catalog fatal.  Consumers
  that change it must call `reload_model_catalog()` so the policy also applies
  to the already-loaded table.

## `llm_retry` — retry schedule, policy and proxy

```python
policy = llm_retry.load_policy()                 # defaults on missing/malformed
schedule = llm_retry.RetrySchedule(policy)
delays = schedule.delays()                       # 10, 20, ..., 3600
proxy, base_url = llm_retry.start_retry_proxy("https://api.example/v1")
...
llm_retry.stop_retry_proxy(proxy)
```

`load_policy(path)` accepts legacy partial user policy files without a schema
version and validates every supplied value. The bundled policy and release
checker require schema version 1. A supplied unsupported schema version
causes the runtime to fall back to the documented defaults.

`retry_policy_yaml`, `dots_compaction`, `compaction_basic_yaml` and
`dots_dsh_overlay` generate DSH configuration text/data.

Counterexample: `RetryProxy` is a loopback HTTP proxy, not an HTTP client; use
`urllib`/your client and point it at the returned base URL.

## `chat` — token budgeting and response validation

```python
budget = chat.completion_budget(context_window=150_000, output_cap=16_384,
                                prompt_chars=len(prompt))
text = chat.message_text(choice["message"]["content"])
problem = chat.finish_reason_error(choice.get("finish_reason"), budget)
```

`classify_answer(choice, max_tokens, effort=...)` returns the typed verdict a
retry decision should be made on: `ANSWER_OK`, `ANSWER_REASONING_STARVED` (the
provider spent the budget on its reasoning channel and returned nothing),
`ANSWER_TRUNCATED`, `ANSWER_EMPTY` or `ANSWER_UNFINISHED`, each with a
self-contained message and the effort to retry at (`retry_effort`, or `None`
when the ladder is exhausted or no effort level was supplied).

```python
problem = chat.classify_answer(choice, budget, effort="medium")
if problem.kind == chat.ANSWER_REASONING_STARVED:
    effort = problem.retry_effort          # "low", then "minimal", then "none"
```

`effort_ladder(level)` and `next_lower_effort(level)` are the ladder: retries
step **down**, never up, because a higher effort cannot fix a starved answer.

Counterexample: a non-empty `reasoning_content` channel is not the requested
answer; `message_text` returns only the visible content, and a completion with
no visible text is never `ANSWER_OK`.  Do not retry a starved answer at the same
effort: the next attempt spends the same budget on the same channel.

## `dsh_events` — parse `dsh --json` streams

```python
event = dsh_events.parse_event(line)
failed = dsh_events.turn_end_failed(event)       # True/False/None
message = dsh_events.turn_end_error(event.get("reason"))
```

A return value of `None` identifies a non-turn-end event. For a turn-end
event, `False` means success and `True` means failure.

## `agent_cli` — one-shot `dsh` argv

```python
argv = agent_cli.build_dsh_argv(patch_path="/tmp/model.yml",
                                extra_args=["--foo", "bar"],
                                session_id="session-01234567-89ab-cdef-0123-456789abcdef")
```

Counterexample: application flags belong in `extra_args`, not in
`patch_path`; the launcher treats the patch argument as a file name.  A
`session_id` is the exact persisted id and is emitted as the app flag
`--session-id` before the task args; a missing id starts a fresh session.

## Public symbol index

The complete list of supported public module-level functions and classes is
below.  Callable methods and properties are documented on their class; names
beginning with `_` are private and not part of this surface.

- `agent_cli`: `agent_cli.build_dsh_argv`
- `catalog`: `catalog.overlay_catalog`
- `chat`: `chat.AnswerProblem`, `chat.classify_answer`, `chat.completion_budget`, `chat.effort_ladder`, `chat.estimated_prompt_tokens`, `chat.finish_reason_error`, `chat.message_text`, `chat.next_lower_effort`, `chat.reasoning_text`
- `components`: `components.collect_components`, `components.is_git_work_tree`, `components.manifest_problems`, `components.read_manifest`, `components.write_manifest`
- `dsh_events`: `dsh_events.AgentFailure`, `dsh_events.classify_turn_end`, `dsh_events.is_turn_end`, `dsh_events.line_turn_end_failed`, `dsh_events.parse_event`, `dsh_events.turn_end_error`, `dsh_events.turn_end_failed`
- `endpoint`: `endpoint.endpoint_base`, `endpoint.endpoint_credentials`, `endpoint.endpoint_query_model`, `endpoint.redact_endpoint_url`, `endpoint.split_endpoint_credentials`
- `errors`: `errors.ConfigError`, `errors.config_error`
- `llm_retry`: `llm_retry.ResponseBodyTooLargeError`, `llm_retry.RetryProxy`, `llm_retry.RetrySchedule`, `llm_retry.compaction_basic_yaml`, `llm_retry.default_log`, `llm_retry.dots_compaction`, `llm_retry.dots_dsh_overlay`, `llm_retry.load_policy`, `llm_retry.policy_paths`, `llm_retry.retry_after_seconds`, `llm_retry.retry_policy_yaml`, `llm_retry.start_retry_proxy`, `llm_retry.stop_retry_proxy`
- `model_runtime`: `model_runtime.AgentSelection`, `model_runtime.agent_choice`, `model_runtime.agent_harness_choice`, `model_runtime.agent_harness_for_model`, `model_runtime.agent_model_choice`, `model_runtime.agent_model_for_harness`, `model_runtime.agent_model_is_endpoint`, `model_runtime.agent_model_label`, `model_runtime.agent_pair_supported`, `model_runtime.agent_selection_label`, `model_runtime.claude_environment`, `model_runtime.claude_model_arg`, `model_runtime.codex_provider_args`, `model_runtime.default_reasoning_level`, `model_runtime.dsh_patch_text`, `model_runtime.effective_agent_model`, `model_runtime.model_fact`, `model_runtime.normalize_agent_model`, `model_runtime.normalize_reasoning_effort`, `model_runtime.pair_from_options`, `model_runtime.parse_prep_json`, `model_runtime.reasoning_effort_override`, `model_runtime.redact_prep_object`, `model_runtime.reload_model_catalog`, `model_runtime.resolve_agent_selection`, `model_runtime.resolve_endpoint_model`, `model_runtime.selection_env`, `model_runtime.selection_problem`
- `pausetime`: `pausetime.ActiveClock`, `pausetime.communicate`, `pausetime.wait`
- `proxy`: `proxy.compaction_proxy_target`, `proxy.deep_merge`, `proxy.start_compaction_proxy`, `proxy.start_prep_proxy`, `proxy.stop_compaction_proxy`, `proxy.stop_prep_proxy`
- `recovery`: `recovery.Diagnostic`, `recovery.FailTierError`, `recovery.FailurePolicy`, `recovery.MarkdownReport`, `recovery.RecoveryController`, `recovery.RecoveryJournal`, `recovery.RecoveryPolicyError`, `recovery.RecoveryRecord`, `recovery.RecoveryResult`, `recovery.ReportWriteError`, `recovery.ThresholdExceeded`, `recovery.audit_gaps`, `recovery.diagnostic_code`, `recovery.fail_tier_help`, `recovery.format_diagnostic`, `recovery.new_run_id`, `recovery.normalize_status`, `recovery.parse_fail_tier`, `recovery.record_sequence`, `recovery.recovery_summary_line`, `recovery.redact_text`, `recovery.redact_value`, `recovery.render_commit_section`, `recovery.render_run_markdown`, `recovery.review_required`, `recovery.threshold_failure_message`, `recovery.tier_name`, `recovery.tier_rank`
- `redaction`: `redaction.credential_key`, `redaction.load_vocabulary`, `redaction.normalize_key`, `redaction.query_carries_credential`, `redaction.query_pairs`, `redaction.vocabulary_json`
- `testperf`: `testperf.dispatch_order`, `testperf.durations_path`, `testperf.is_tmpfs`, `testperf.load_durations`, `testperf.median_of`, `testperf.point_tmpdir_at_scratch`, `testperf.save_durations`, `testperf.scratch_root`

## Compatibility

The public names above are the supported surface.  Adding parameters is
backward-compatible; removing/renaming a public name or changing a documented
return shape is not.  Internal helpers (`_name`) and generated YAML text are
not covered by that promise.

## `recovery` — shared severity tiers, recovery records and `--fail-tier`

Both consumer repositories use this module as the single source of truth for
application diagnostics.  A diagnostic has an ordered tier (`DEBUG` 0,
`INFO` 1, `WARNING` 2, `ERROR` 3, `CRITICAL` 4), a stable code, an affected
operation and a message, and renders as:

```
TIER-<NAME>-<CODE>: <message>
```

Severity describes impact, never recoverability: every tier has a recovery
routine.  The failure policy compares the diagnostic rank strictly against the
configured `--fail-tier`:

```python
from agent_common import recovery as r

tier = r.parse_fail_tier("error")          # 3; names are case-insensitive
policy = r.FailurePolicy(r.parse_fail_tier(None))  # default CRITICAL (always continue)
journal = r.RecoveryJournal("<run>/recovery", "<run-id>")
journal.start({"command": "find-bugs"})
controller = r.RecoveryController(run_id="<run-id>", policy=policy, journal=journal)
result = controller.run_with_recovery(
    r.Diagnostic(r.TIER_ERROR, "INPUT_UNREADABLE", "find-bugs", "Could not read input."),
    "retry with the lenient decoder",
    read_input,
    max_attempts=2,
    fallback=default_input,
    omissions=["the requested input was replaced by the documented default"],
)
# A successful fallback still has degraded=True; do not report it as complete.
status = "completed" if result.ok and not result.degraded else "partial"
journal.finalize(status)
```

`rank > threshold` raises `ThresholdExceeded` only after the diagnostic and its
recovery record were recorded: persisted when a journal is configured and
writable, otherwise retained in memory/pending and reported as an
`AUDIT_WRITE_FAILED` warning (the configured threshold stop is still enforced).
With no journal configured, the record is logged but not persisted.  At or
below the threshold the recovery result is returned and processing continues.
`CRITICAL` is the default threshold, so nothing exceeds it and the default is
always-continue.

Key entry points:

| Function / class | Purpose |
| --- | --- |
| `parse_fail_tier` / `fail_tier_help` | Validate names/ranks 0-4; no silent substitution. |
| `Diagnostic` / `format_diagnostic` | Tier + stable code + operation + message. |
| `RecoveryRecord` | Audit shape: run/event ids, timestamp, attempt, outcome, omissions, affected outputs, validation, uncertainty and review need. |
| `RecoveryJournal` | Incremental JSONL journal, `in_progress`/finalized `run.json`, documented fallback, pending records. |
| `RecoveryController` | Emit, strict threshold evaluation, bounded retries, fallback, work-boundary guard. |
| `normalize_status` | Canonical run status plus the free-text detail (an `interrupted (operator)` run reads as `interrupted`). |
| `review_required` | Whether a human must look at a record, derived from the outcome by exclusion. |
| `audit_gaps` | The audit fields a record leaves empty (degraded result without omissions, affected outputs or validation). |
| `MarkdownReport` | Sectioned report that preserves earlier runs; renders a review checklist. |
| `render_commit_section` / `render_run_markdown` | Repository-specific audit destinations. |

Counterexample: do not treat a `recovered` outcome as proof that every check
ran; skipped checks are recorded as `CHECKS_SKIPPED` with their own omissions.
Do not catch `ThresholdExceeded` and continue — it is the operator-selected
stop, and only cleanup belongs in its handler.

## `pausetime` — pause-aware command timeouts

Use this module wherever a `--timeout`/`--timeout-seconds` budget waits on a
child process.  It mirrors the stdlib signatures, so a call site changes only
its wait expression:

```python
from agent_common import pausetime

rc = pausetime.wait(proc, timeout=600)
out, err = pausetime.communicate(proc, input=prompt, timeout=300)
```

Both raise `subprocess.TimeoutExpired` on expiry (never kill the process).  A
deliberate `kill -STOP`/`kill -CONT` of the agent or of the orchestrator is not
charged to the budget; the caller keeps its existing process-group cleanup.
"Agent" means the watched process and its descendants: a pause of the harness a
thin adapter spawns (for example DSH under `paper_model_agent.py`) also stops
the budget, not only a stop of the direct child.  `ActiveClock` exposes the same
active-time accounting to a caller-owned loop such as GDP's heartbeat loop.

Counterexample: do not compare `time.monotonic()` against a budget after
`SIGSTOP`; the wall clock advances while the process is stopped.  Also pass
`timeout=0`/`None` for "disabled", as the pipeline CLIs document.

## `testperf` — shared test-runner speed helpers

Standard-library-only helpers for the consumer repositories' parallel test
runners: discover a tmpfs scratch root, cache measured per-task durations, and
dispatch the longest tasks first.

```python
from agent_common import testperf

root = testperf.point_tmpdir_at_scratch("GDP_TEST_TMPDIR", "GDP_TEST_KEEP_TMP")
cache = testperf.durations_path("gdp", "GDP_TEST_DURATIONS")
estimates = testperf.load_durations(cache)
order = testperf.dispatch_order(["test_a.py", "test_b.py"], estimates)
```

Counterexample: do not commit a duration table to a repository; the estimates
are per-machine and come only from the local cache.  A missing or corrupt cache
loads as `{}` so the runner keeps its alphabetical order.
