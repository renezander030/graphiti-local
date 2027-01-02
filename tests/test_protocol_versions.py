"""Exercise both actual stdio wire protocols against the dummy graph fixture."""

import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters


@pytest.mark.parametrize("mode", ["legacy", "2026-07-28"])
async def test_stdio_read_surface_and_argument_refusal(mode):
    command = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("protocol_fixture.py"))],
    )
    async with Client(command, mode=mode, read_timeout_seconds=10) as client:
        tools = await client.list_tools()
        assert len(tools.tools) == 6
        assert all(tool.annotations.read_only_hint for tool in tools.tools)
        result = await client.call_tool("search_nodes", {"query": "Example"})
        assert not result.is_error
        assert result.structured_content["groups"] == ["example"]
        refused = await client.call_tool("search_nodes", {"query": "Example", "group_id": "wrong"})
        assert refused.is_error
        assert "group_id" in refused.content[0].text
