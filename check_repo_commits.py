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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(ROOT), help="checkout to check (default: this repo)")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        document = components.read_manifest(root)
    except Exception as exc:
        print("FAIL %s" % exc)
        return 1
    if document is None:
        print("OK no %s at %s (not a frozen copy)" % (components.MANIFEST_NAME, root))
        return 0
    if not components.is_git_work_tree(root):
        print(
            "OK %s read (copy_id %s, %d repositor(ies)); this copy has no git to "
            "compare against" % (components.MANIFEST_NAME, document["copy_id"][:12],
                                 len(document["repos"]))
        )
        return 0
    problems = components.manifest_problems(root, document)
    if problems:
        for problem in problems:
            print("FAIL %s" % problem)
        return 1
    print(
        "OK %s matches %d repositor(ies), copy_id %s"
        % (components.MANIFEST_NAME, len(document["repos"]), document["copy_id"][:12])
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
