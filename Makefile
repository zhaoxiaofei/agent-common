# agent-common — one gate, one release check.
#
# ``make check`` is the gate every consumer repository runs (directly or from
# its own ``make test``): it compiles the package, validates the canonical
# data files, imports the shared loader that consumes them, and runs the suite.
#
# ``make sync-check`` is a release-time operation: it also compares the three
# submodule checkouts and probes their loaders.  While a canonical edit is
# being rolled out the checkouts legitimately pin the previous commit, so the
# gate must not fail during every bump -- that is how a gate gets ignored.

PYTHON ?= python3

# The gate must never write bytecode into the checkout: a read-only source tree
# makes the compile/import steps fail, and a writable one collects untracked
# __pycache__ artifacts.  The syntax check below compiles in memory.
PYTHONDONTWRITEBYTECODE ?= 1
export PYTHONDONTWRITEBYTECODE

# A writable scratch directory for the suite.  /tmp is preferred: a scratch root
# *inside* the checkout makes every ``git -C <tmpdir>`` probe in the tests walk
# up to THIS repository, so a temp checkout looked like a versioned one (a stub
# paper-refine reported this repo's tag through git describe).  Fall back to
# ``.tmp/`` only when mktemp cannot work, which is the read-only-sandbox case.
#
# The directory is created by the ``test`` recipe, not at parse time: a
# ``TEST_TMPDIR ?= $(shell mktemp -d)`` line ran for ``make version`` and
# ``make clean`` too and leaked one directory per make invocation.
TEST_TMPDIR ?=

# Shell-quote the raw make value as one single-quoted word.  ``$(value ...)``
# keeps ``$``, backticks and double quotes from being expanded by make, and
# every embedded single quote is closed/escaped/reopened for the shell.
TEST_TMPDIR_QUOTED = '$(subst ','\'',$(value TEST_TMPDIR))'

.PHONY: check checks test check-copies sync-check version clean

check: checks test version

checks:
	@$(PYTHON) -c 'import pathlib; [compile(p.read_text(encoding="utf-8"), str(p), "exec") for root in ("agent_common", "tests") for p in sorted(pathlib.Path(root).rglob("*.py"))]'
	@$(PYTHON) check_model_catalog.py
	@$(PYTHON) check_llm_policy.py
	@$(PYTHON) check_test_growth.py
	@$(PYTHON) check_repo_commits.py

test:
	@scratch=$(TEST_TMPDIR_QUOTED); \
	if [ -z "$$scratch" ]; then \
		scratch=$$(TMPDIR=/tmp mktemp -d 2>/dev/null); \
		if [ -z "$$scratch" ]; then \
			scratch="$(CURDIR)/.tmp"; \
		else \
			trap 'rm -rf "$$scratch"' EXIT INT TERM; \
		fi; \
	fi; \
	mkdir -p "$$scratch" && \
	TMPDIR="$$scratch" $(PYTHON) -m unittest discover -s tests -t . -p 'test_*.py'

version:
	@$(PYTHON) -m agent_common --version

check-copies:
	@$(PYTHON) check_model_catalog.py --copies
	@$(PYTHON) check_llm_policy.py --copies

sync-check: check-copies
	@$(PYTHON) check_cross_repo_consistency.py

clean:
	rm -rf .tmp
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
