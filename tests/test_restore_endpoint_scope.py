import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from kg_mcp.config import Settings
from kg_mcp.restore import _restore_into


def test_restore_refuses_an_endpoint_from_another_group(monkeypatch):
    saved = []

    class Driver:
        async def execute_query(self, query, **params):
            # Only the foreign group owns this UUID.
            rows = [] if params.get("group_id") == "main" else [{"uuid": "foreign"}]
            return rows, [], None

    class Model:
        source_node_uuid = target_node_uuid = "foreign"

        async def save(self, driver):
            saved.append(self)

    @asynccontextmanager
    async def writing(settings):
        yield SimpleNamespace(graph=SimpleNamespace(driver=Driver(), embedder=None), wrote=False)

    monkeypatch.setattr("kg_mcp.runtime.writing", writing)
    monkeypatch.setattr("kg_mcp.restore.build_model", lambda record, group: Model())
    settings = Settings(database={"provider": "neo4j"})
    counts, failed = asyncio.run(_restore_into(
        settings, [({"kind": "entity_edge", "uuid": "edge"}, "main")], fail_fast=False
    ))
    assert counts["entity_edge"] == 0
    assert len(failed) == 1 and "not in the graph" in failed[0]["error"]
    assert saved == []
