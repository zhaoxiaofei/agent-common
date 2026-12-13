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

# Keep the suite's scratch directory inside the checkout: a read-only or tiny
# /tmp is not a reason for a test to fail, and the directory is git-ignored.
export TMPDIR := $(CURDIR)/.tmp

.PHONY: check checks test check-copies sync-check version clean

check: checks test version

checks:
	@$(PYTHON) -m compileall -q agent_common
	@$(PYTHON) check_model_catalog.py
	@$(PYTHON) check_llm_policy.py

test:
	@mkdir -p $(TMPDIR)
	@$(PYTHON) -m unittest discover -s . -p 'test_*.py'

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
