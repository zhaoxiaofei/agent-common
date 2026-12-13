"""``python -m agent_common`` — print the package identity.

A frozen run root can be interrogated without importing a consumer:

    python3 -m agent_common            # the JSON record
    python3 -m agent_common --version  # one version line
"""

from __future__ import annotations

import sys

from . import describe, record_json


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--version" in args:
        info = describe()
        print(
            "%s %s (%s%s)"
            % (
                info["name"],
                info["version"],
                info["commit"],
                " dirty" if info["dirty"] else "",
            )
        )
        return 0
    print(record_json())
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    raise SystemExit(main())
