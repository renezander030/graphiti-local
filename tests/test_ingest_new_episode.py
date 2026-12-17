"""A stable import identity works when the pinned core expects an existing episode."""

from types import SimpleNamespace

import pytest
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodicNode

from kg_mcp.config import Settings
from kg_mcp.ingest import _add_episode, episode_uuid


@pytest.mark.parametrize("provider", ["neo4j", "falkordb", "ladybug"])
async def test_first_import_creates_its_stable_episode_in_the_target_graph(monkeypatch, provider):
    saved = []
    calls = []
    target = object()
    driver = SimpleNamespace(clone=lambda database: target if database == "main" else None)

    async def save(node, selected):
        saved.append((node, selected))

    class Graph:
        async def add_episode(self, **kwargs):
            calls.append(kwargs)
            if not saved:
                raise NodeNotFoundError(kwargs["uuid"])
            return SimpleNamespace(episode=saved[0][0], nodes=[], edges=[])

    graph = Graph()
    graph.driver = driver
    monkeypatch.setattr(EpisodicNode, "save", save)
    settings = Settings(database={"provider": provider}, graph={"ingest_max_attempts": 1})
    result, attempts, error = await _add_episode(
        graph, {"name": "README", "body": "Graphiti Local is built on Graphiti.",
                "provenance": "public README", "valid_at": "2026-12-17T00:00:00Z"},
        "main", "a" * 32, settings,
    )
    assert error is None and attempts == 1
    assert len(saved) == 1 and len(calls) == 2 and calls[0] == calls[1]
    episode, selected = saved[0]
    assert selected is (target if provider == "falkordb" else driver)
    assert result.episode.uuid == episode_uuid("a" * 32)
    assert episode.group_id == ("" if provider == "ladybug" else "main")
    assert episode.content == calls[0]["episode_body"]
    assert episode.name == "README" and episode.source_description == "public README"
    assert episode.valid_at.isoformat() == "2026-12-17T00:00:00+00:00"


async def test_missing_other_node_is_not_recreated(monkeypatch):
    saved = []

    async def save(node, driver):
        saved.append(node)

    class Graph:
        async def add_episode(self, **kwargs):
            raise NodeNotFoundError("another-entity")

    monkeypatch.setattr(EpisodicNode, "save", save)
    result, attempts, error = await _add_episode(
        Graph(), {"name": "README", "body": "Fact"}, "main", "a" * 32,
        Settings(graph={"ingest_max_attempts": 1}),
    )
    assert result is None and attempts == 1 and isinstance(error, NodeNotFoundError)
    assert saved == []


async def test_existing_episode_needs_no_placeholder(monkeypatch):
    async def save(*args):
        pytest.fail("existing episode must not be overwritten")

    expected = object()

    class Graph:
        async def add_episode(self, **kwargs):
            return expected

    monkeypatch.setattr(EpisodicNode, "save", save)
    result, attempts, error = await _add_episode(
        Graph(), {"name": "README", "body": "Fact"}, "main", "a" * 32, Settings(),
    )
    assert result is expected and attempts == 1 and error is None
