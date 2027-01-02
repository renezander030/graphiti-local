"""Dummy-only wire fixture: no config file, credentials, database or model calls."""

import asyncio
import sys
from types import SimpleNamespace

from kg_mcp import queries, runtime
from kg_mcp.config import Settings
from kg_mcp.server import create_server

runtime.build_graphiti = lambda *a, **k: SimpleNamespace(
    driver=SimpleNamespace(), close=lambda: asyncio.sleep(0)
)


async def no_nodes(*a, **k):
    return [], {"returned": 0}


queries.search_nodes = no_nodes
queries.graph_drivers = lambda *a, **k: [object()]


async def no_count(*a, **k):
    return 0


queries.count_nodes = no_count
settings = Settings.model_validate({"graph": {"groups": ["example"]}})
server = create_server(settings)
if "--http" in sys.argv:
    import uvicorn

    uvicorn.run(server.streamable_http_app(), host="127.0.0.1", port=19331)
else:
    server.run()
