"""Optional MCP wrapper around ``embodik.tools``.

The server is outside the control loop and never commands hardware. Install
the extra with ``pip install embodik[mcp]``. If the MCP package is missing,
importing this module still succeeds and ``main`` exits with a clear error.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from .tools import TOOL_SCHEMAS, dispatch_tool

__all__ = ["main", "tool_manifest"]


def tool_manifest() -> list[dict[str, Any]]:
    """Return the typed tool list generated from ``TOOL_SCHEMAS``."""

    return [
        {
            "name": name,
            "description": f"EmbodiK dry-run tool {name}. Never commands hardware.",
            "input_schema": schema,
        }
        for name, schema in TOOL_SCHEMAS.items()
    ]


def main(argv: list[str] | None = None) -> int:
    """Run a stdin/stdout JSON tool loop, or fail if MCP extras are required."""

    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--manifest"]:
        print(json.dumps(tool_manifest(), indent=2))
        return 0
    try:
        import mcp  # noqa: F401
    except ImportError:
        print(
            "The optional MCP extra is not installed. "
            "Install it with `pip install embodik[mcp]`, or call embodik.tools directly.",
            file=sys.stderr,
        )
        return 1
    print(
        "embodik MCP extra is installed. Use embodik.tools.dispatch_tool for JSON calls; "
        "this process does not command hardware.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
