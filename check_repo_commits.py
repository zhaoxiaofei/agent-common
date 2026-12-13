#!/usr/bin/env python3
"""Check a checkout's component manifest against git, when it has one.

`repo-commits.json` records the commit of the root and of every submodule, plus
the copy's U-ID.  A frozen root has no git, so nothing there can be checked; a
checkout does, and a stale manifest would otherwise claim commits it no longer
contains.

    python3 check_repo_commits.py
    python3 check_repo_commits.py --root ../paper-refine

Counterexample: a repository without the file is not a failure -- most checkouts
are not frozen copies -- so an absent manifest prints a skip line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from agent_common import components  # noqa: E402


def _default_root() -> Path:
    """The checkout this script belongs to, or the copy root one level above it.

    The manifest is written at the top level of a frozen copy, never inside the
    ``agent-common/`` asset directory (see ``components``), and ``make check`` runs this
    script from that directory.  Without the parent lookup the gate saw no manifest in every
    consumer checkout and compared nothing.
    """
    parent = ROOT.parent
    if (parent / components.MANIFEST_NAME).is_file():
        return parent
    return ROOT


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        default=None,
        help="checkout to check (default: this checkout's root, i.e. the directory that "
        "carries the manifest, else this repository)",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else _default_root()
    if not root.is_dir():
        # A mistyped --root must not be reported as "this copy has no manifest"; the
        # operator asked for a checkout that was never inspected.
        print("FAIL %s is not an existing directory" % root)
        return 1
    try:
        document = components.read_manifest(root)
    except Exception as exc:
        print("FAIL %s" % exc)
        return 1
    if document is None:
        print("OK no %s at %s (not a frozen copy)" % (components.MANIFEST_NAME, root))
        return 0
    # ``manifest_problems`` validates the document structure even when the copy has no git,
    # so a malformed manifest is a FAIL here instead of a KeyError/TypeError traceback.
    problems = components.manifest_problems(root, document)
    if problems:
        for problem in problems:
            print("FAIL %s" % problem)
        return 1
    repositories = document.get("repos") or []
    copy_id = str(document.get("copy_id") or "")[:12]
    if not components.is_git_work_tree(root):
        print(
            "OK %s read (copy_id %s, %d repositor(ies)); this copy has no git to "
            "compare against" % (components.MANIFEST_NAME, copy_id, len(repositories))
        )
        return 0
    print(
        "OK %s matches %d repositor(ies), copy_id %s"
        % (components.MANIFEST_NAME, len(repositories), copy_id)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
