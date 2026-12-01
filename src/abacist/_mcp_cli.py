"""Launch Abacist's optional MCP server."""
from __future__ import annotations


def main(argv: list[str] | None = None) -> None:
    try:
        from .mcp_server import main as serve
    except ModuleNotFoundError as exc:
        if exc.name not in {"mcp", "mcp_types"}:
            raise
        raise SystemExit('MCP support is not installed. Run pip install "abacist[mcp]"') from None
    serve(argv)
