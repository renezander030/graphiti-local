"""Check a stdio server's actual MCP handshake and six-tool read interface.

Usage: uv run python scripts/mcp_smoke.py COMMAND [ARG ...]
The default check needs a prepared database, but does not call an LLM.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters

EXPECTED = {
    "get_entity_edge",
    "get_episode_entities",
    "get_episodes",
    "get_status",
    "search_memory_facts",
    "search_nodes",
}


async def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: mcp_smoke.py COMMAND [ARG ...]")
    parameters = StdioServerParameters(
        command=sys.argv[1], args=sys.argv[2:], env=dict(os.environ)
    )
    for mode in ["legacy", "2026-07-28"]:
        async with Client(parameters, mode=mode) as session:
            names = {tool.name for tool in (await session.list_tools()).tools}
            if names != EXPECTED:
                raise AssertionError(f"unexpected tools: {sorted(names)}")
            status = await session.call_tool("get_status", {})
            payload = status.structured_content or {}
            if status.is_error or payload.get("status") != "ok":
                raise AssertionError(status)
            print(json.dumps({
                "protocol": mode, "tools": sorted(names),
                "status": status.model_dump(mode="json", by_alias=True),
            }))


if __name__ == "__main__":
    asyncio.run(main())
