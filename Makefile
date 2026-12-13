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

# A writable scratch directory for the suite.  /tmp is preferred: a scratch root
# *inside* the checkout makes every ``git -C <tmpdir>`` probe in the tests walk
# up to THIS repository, so a temp checkout looked like a versioned one (a stub
# paper-refine reported this repo's tag through git describe).  Fall back to
# ``.tmp/`` only when mktemp cannot work, which is the read-only-sandbox case.
TEST_TMPDIR ?= $(shell TMPDIR=/tmp mktemp -d 2>/dev/null)
export TMPDIR := $(if $(TEST_TMPDIR),$(TEST_TMPDIR),$(CURDIR)/.tmp)

.PHONY: check checks test check-copies sync-check version clean

check: checks test version

checks:
	@$(PYTHON) -m compileall -q agent_common tests
	@$(PYTHON) check_model_catalog.py
	@$(PYTHON) check_llm_policy.py
	@$(PYTHON) check_test_growth.py
	@$(PYTHON) check_repo_commits.py

test:
	@mkdir -p $(TMPDIR)
	@$(PYTHON) -m unittest discover -s tests -t . -p 'test_*.py'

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
