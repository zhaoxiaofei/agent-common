# agent-common — the single source of truth for the shared runtime

This directory is an **independent Git repository** named `agent-common`, mounted
as the `agent-common/` git submodule of the three checkouts
(`generic-debug-pipeline`, `paper-refine` and `paper-refine-eval`).

It owns the files the checkouts used to copy into themselves:

```
agent_common/                 the import package (underscores)
  __init__.py                 identity: __version__, source_commit(), describe()
  VERSION                     the one released version string
  errors.py                   the shared ConfigError and its rebindable helper
  redaction.py                the one credential vocabulary and key predicate
  credential_names.json       that vocabulary, as data
  endpoint.py                 endpoint URLs: credential splitting, record redaction
  catalog.py                  model_catalog.json validation and the table overlay
  components.py               repo-commits.json: every repo's commit + the copy's U-ID
  model_runtime.py            selection, providers and the harness patchers
  proxy.py                    loopback request-preparation and compaction proxies
  model_catalog.json          canonical model-capacity catalog
  llm_policy.json             canonical per-LLM-call retry / dual-key policy
  llm_retry.py                retry schedule, DSH overlay and the retrying loopback proxy
  dsh_events.py               dsh --json turn-end/error parsing and failure classes
  chat.py                     chat token budgeting and typed answer outcomes
                              (paper-refine + paper-refine-eval)
  agent_cli.py                dsh argv construction (GDP + paper-refine)
  recovery.py                 severity tiers, recovery records/journal and fail-tier policy
  pausetime.py                pause-aware command waits (SIGSTOP/SIGCONT of the agent tree excluded)
  testperf.py                 shared tmpfs scratch and longest-first duration cache
Makefile                      make check / make sync-check
check_*.py                    canonical data checks and the release cross-check
tests/test_*.py               the suite; `make check` discovers it from the repo root
```

## A copy names its components

`components.py` builds `repo-commits.json` at the top level of a copy: one row per
repository (the root and every submodule) with its commit and dirty flag, plus a
`copy_id` that identifies the copy itself and survives rewrites.  It is written at
freeze time and never inside `agent-common/` (a digest-covered directory);
`check_repo_commits.py` fails a checkout whose manifest no longer matches git, and
skips one that has no manifest.

## The suite is measured, not appended

`check_test_growth.py` (part of `make check`) prints `modules, cases, lines` and
fails when a **new dated run-named module** appears (`test_fix_bugs_verified_*`,
`test_agent_common_fix_bugs_*`) or when a test module sits outside `tests/`.  The
nine dated modules are the history and stay; a new case goes into the topic
module that owns its area, so the suite's shape does not grow one file per run.

## Why the repository is hyphenated and the package is not

Python project/distribution names may contain hyphens, but **import names must
be valid identifiers**, so the package directory uses an underscore.  This is
the standard split used by projects such as `scikit-learn` (imports as
`sklearn`) and `python-dateutil` (imports as `dateutil`): the repository is
`agent-common`, the import package is `agent_common`.

Consumers therefore add the **`agent-common/` directory** to `sys.path` and
import the inner package:

```python
from agent_common import model_runtime
from agent_common.llm_retry import RetrySchedule
```

No import statement ever contains a hyphen.  Do not rename the package to match
the repository; that would produce a `SyntaxError`/`ModuleNotFoundError`.

## Staging rule — read this before `git add`

**Never stage, copy or commit the files inside `agent-common/` in a host
checkout.**  They are not host-repository source.  They are owned here and are
changed by revising this repository; a vendored copy in a checkout would drift
exactly the way the old per-checkout copies did.

The only things a host checkout may commit are:

* `.gitmodules`;
* the `agent-common` gitlink (the pinned commit id).

In particular, do **not** run `git add agent-common/agent_common/model_runtime.py`
(or any other file under `agent-common/`) in a checkout, and do not copy these
files back into `gdp/`, `pr_eval/` or the paper-refine root.

Only the **`main`** branch of each checkout stages the submodule pointer for a
release, because `main` is the release version.  The **`dev`** branch carries
the same submodule so the code is importable while developing, but a `dev`
pointer is never a release pin: advance it freely and do not treat its files as
host-owned source.  Its submodule files remain versioned *here* in
`agent-common`, never in the host repository.

## Updating the shared runtime

```bash
# 1. Release here: change, gate, commit, tag.
cd repos/agent-common
$EDITOR agent_common/model_runtime.py
make check                                   # compile + data checks + suite
python3 -m unittest tests.test_recovery_signal -v   # one module; the suite
                                            # lives in tests/, so use the
                                            # dotted path (a direct
                                            # `python3 tests/x.py` cannot
                                            # see the repo root)
git commit -am "..." && git tag -a v0.9.2 -m "..."

# 2. Advance each pin (repeat per checkout, on the branch that checkout runs).
cd repos/generic-debug-pipeline
git -C agent-common fetch origin
git -C agent-common checkout v0.9.2
make -C agent-common check                   # the shared gate, after the bump
git add agent-common && git commit -m "Advance the shared runtime to 0.9.2"

# 3. Prove the three checkouts agree.
cd repos/agent-common && make sync-check
```

The submodule's configured `origin` is the GitLab URL; `.gitmodules` names
`../agent-common`.  A release that has not been pushed yet can be pinned by
fetching the local path explicitly
(`git -C agent-common fetch /path/to/repos/agent-common v0.9.2`).

The three checkouts in this installation track `dev`, so the pin is advanced on
`dev`.  Only the gitlink changes in the parent — never the files under
`agent-common/`.

`sync_llm_policy.sh` and `update_model_catalog.sh` remain as convenience
wrappers that check out the pinned submodule commit in all three checkouts.

## Public API and documentation

See [`API.md`](API.md) for the supported imports and usage recipes.  Every
public function and callable method has a docstring with an `Example` and a
`Counterexample`, enforced by `test_public_api_docs.py`; public properties
also carry their own `Example`/`Counterexample` docstrings under the same
contract.

## Default reasoning levels

The catalog's `default_reasoning_level` is the one policy every harness reads
when the operator sets no override; `check_model_catalog.py` validates that
each served value is in the allowed vocabulary and carries recorded measurement
evidence (it does not pin a particular level value).  The
generated DSH overlay and the Codex `-c` overrides resolve the same value
through `model_runtime`, so a level cannot drift between a checkout and an
adapter.  By default the Claude Code route applies the catalog value only where
the Anthropic-compatible endpoint documents the effort field (DeepSeek); the
qwen and dots routes leave Claude Code's own effort setting untouched rather
than send a field those endpoints do not document.  An explicit
`PAPER_AGENT_REASONING_EFFORT` override still reaches Claude Code for every
family, including qwen and dots, as `CLAUDE_CODE_EFFORT_LEVEL`, except
`none`/`off`, which disables effort selection and omits the variable, exactly
as the override contract below states.

| Model | Default level | Where it is applied |
| --- | --- | --- |
| `deepseek-flash` | `high` | the DSH patch names `reasoningEffort: high`, the Codex route passes `model_reasoning_effort=high`, and Claude Code gets `CLAUDE_CODE_EFFORT_LEVEL=high` |
| `dots3-note-prev` | `high` | the Dots API exposes one thinking level; the DSH overlay declares every thinking level against the wire's `max` value and names `reasoningEffort: high`, and the Codex route passes `high` |
| `qwen3.8-27b` | `medium` | reasoning is on, and on a long manuscript this endpoint can spend the whole completion budget on it and answer nothing (more than 1,800 logged calls). Both consumers therefore retry once at `none` (paper-refine with `enable_thinking=False`, pr-eval via its `medium`→`none` fallback); the DSH patch names `reasoningEffort: "medium"`, and a `none` override becomes `off` on DSH and Codex's lowest level, `minimal`, because Codex has no `off` spelling |
| `gpt-6.1-sol` / `gpt-6.1-terra` | the model's own default | no `reasoningEffort` field is sent |
| `claude-opus-5-5` / `claude-sonnet-5-5` | the model's own default | no `reasoningEffort` field is sent |

`model_runtime.default_reasoning_level(model)` returns the catalog value and
`None` for a model that keeps its own default.  The one operator override is
`PAPER_AGENT_REASONING_EFFORT`; `none`/`off` turns Dots thinking off by
disabling effort selection.

A consumer's `--reasoning-effort LEVEL` (gdp, paper-refine and
paper-refine-eval all provide one) exports the single
`PAPER_AGENT_REASONING_EFFORT`, which overrides every family — including GPT
and Claude, whose default is otherwise the model's own.  The
vocabulary is `off|minimal|low|medium|high|xhigh|max` (`none` is accepted for
`off`), and a family that does not document a level uses its nearest one:
DeepSeek's `medium`→`high`; Qwen's `high` and `max`→`xhigh`.  The one table is
`model_runtime.normalize_reasoning_effort(model, level)`; an unknown level is
an error, never a silent fallback.

**Every common model setting lives here.**  Context windows, the harness
output cap, the single-shot chat cap, the default reasoning level, the base
URLs and the model ids are defined in this repository, and a consumer reads
them through `model_fact()`, the exported `QWEN_*`/`DOTS_*`/`DEEPSEEK_*`
constants, `AGENT_MODELS` or the catalog — never through its own copy.
The native DeepSeek Claude/Codex routes additionally pin
`https://api.deepseek.com` and the `deepseek-flash[1m]`/`deepseek-flash`
Claude ids in `agent_common/model_runtime.py`; those literals live in this
repository, but they are not catalog fields, so a catalog edit alone does not
move them.  Changing a value here is therefore a one-repository change: the gdp
runtime, the paper-refine adapters and paper-refine-eval pick it up when their
pinned submodule is advanced.  A literal that duplicates one of these values in
a checkout is a bug; report it so it can be moved here.

## Verification

```bash
make -C repos/agent-common check         # the gate: compile, data checks, suite
make -C repos/agent-common sync-check    # release only: also compares checkouts
```

`make check` is the gate every consumer runs; it validates the canonical data
files, imports the shared loader that consumes them, and runs the suite with a
`mktemp` scratch directory (falling back to `.tmp/` inside the checkout only when
`mktemp` cannot work).  `make sync-check` additionally compares
the three submodule copies and probes their loaders, which is a release-time
operation: while a canonical edit is rolled out the checkouts legitimately pin
the previous commit, and a gate that failed during every bump would be ignored.

Byte identity between a checkout's submodule copy and this repository is
guaranteed in normal operation by the pinned gitlink; the release-time
`make sync-check` additionally hashes the shared data/policy files in each
submodule copy against the canonical ones (`check_model_catalog.py --copies`
compares `model_catalog.json`; `check_llm_policy.py --copies` compares
`llm_policy.json` and `llm_retry.py`) to detect local drift or a mis-copy.

## Shared logic modules

* `errors.py` — the shared `ConfigError` and `config_error()`, which resolves
  `model_runtime.ConfigError` at call time so a host that rebinds the class (GDP
  does) still catches every raise, including one from a sibling module.
* `endpoint.py` — endpoint URL parsing, credential splitting
  (`split_endpoint_credentials`), the rejection message
  (`endpoint_credentials`), the record-safe form (`redact_endpoint_url`) and
  `endpoint_base`.  Split out of `model_runtime` in 0.9.5; every public name is
  re-exported there.
* `catalog.py` — `model_catalog.json` validation and
  `overlay_catalog(models, path, missing_is_fatal=...)`, which owns no state:
  the runtime passes its table in.  Split out in 0.9.6.
* `redaction.py` (with `credential_names.json`) — the one credential
  vocabulary and key predicate.  `model_runtime`, `recovery` and `llm_retry`
  import both; before it existed each carried a hand-mirrored frozenset and the
  three had drifted.
* `proxy.py` — the loopback request-preparation and compaction proxies
  (`start_prep_proxy`/`start_compaction_proxy` and their stop functions).  They
  read the selection's provider settings and retry schedule through a call-time
  `model_runtime` import, which keeps the module outside the runtime.
* `dsh_events.py` — one definition of the two `dsh --json` turn-end shapes,
  the success allowlist, turn-end error extraction and a classified
  `AgentFailure` (transport/rate_limit/timeout/auth/context_window/capacity)
  with a retryable flag, the extracted HTTP status and a redacted message.
  GDP's runner and the paper-refine adapters both use it.
* `chat.py` — prompt-token estimation, completion budgeting,
  `finish_reason`/message validation, and the typed answer outcome
  (`reasoning_starved` vs `truncated`) with the effort ladder a starved answer
  is retried on.  The paper-refine adapters and
  paper-refine-eval's `pr_eval.llm` both use it.
* `agent_cli.py` — `build_dsh_argv` for a one-shot headless run.  GDP's runner
  and the paper-refine adapters both use it.
* `pausetime.py` — pause-aware `wait`/`communicate` replacements and the
  `ActiveClock` used by the consumer timeout loops; a stopped agent tree (the
  watched process or a descendant, such as DSH under its adapter) or
  orchestrator does not consume a `--timeout` budget.
* `recovery.py` — the shared severity taxonomy, `Diagnostic`/`RecoveryRecord`
  shape, the incremental JSONL journal with its documented fallback, the
  `MarkdownReport` commit/run renderer, and the strict `--fail-tier` policy.
  Both consumer repositories use it as the single diagnostic contract.
* `testperf.py` — standard-library-only speed helpers for the parallel test
  runners: tmpfs scratch discovery (`point_tmpdir_at_scratch`), the per-machine
  duration cache (`load_durations`/`save_durations`) and longest-first
  dispatch (`dispatch_order`).
