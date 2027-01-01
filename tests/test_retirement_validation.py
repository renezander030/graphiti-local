import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from graphiti_core.edges import EntityEdge

from kg_mcp import ingest, workspace


@pytest.fixture
def queue(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    config = home / "config.yaml"
    config.write_text(
        f"graph:\n  groups: [example, removed]\n  workspace_dir: {home / 'queue'}\n"
        f"database:\n  provider: ladybug\n  ladybug:\n    layout: per-group\n"
        f"    directory: {home / 'graphs'}\n"
    )
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", str(config))
    return home / "queue"


def approved_items(path, *, operation="retire", invalid=None, edges=None):
    if operation == "retire":
        bad = workspace.retire_facts("example", edges or ["e1", "e2"], reason="Bad retirement.")
    else:
        bad = workspace.add_proposal("example", "Bad fact.", fact_type="source-fact")
        bad.update(operation=operation, supersedes="Old fact.")
    good = [
        workspace.add_proposal("example", f"Good fact {i}.", fact_type="source-fact")
        for i in [1, 2]
    ]
    if invalid == "date":
        bad["valid_at"] = "last week"
    elif invalid == "group":
        bad["domain"] = "removed"
    for item in [bad, *good]:
        workspace._approve(item, by="test")
    (path / "pending.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [bad, *good]))
    return bad, good


def good_extraction(monkeypatch):
    original = ingest.ingest_records

    async def land(records, **kwargs):
        if "Bad fact." in records[0]["body"]:
            return await original(records, **kwargs)
        return {"ingested": 1, "receipts": [{"edges": 1, "episode_uuid": "good"}], "failed": []}

    monkeypatch.setattr(ingest, "ingest_records", land)


@pytest.mark.parametrize("operation", [*workspace.OPERATIONS, "retire"])
@pytest.mark.parametrize("invalid", ["date", "group"])
async def test_invalid_operation_keeps_its_item_and_lands_two_following(
    queue, monkeypatch, operation, invalid
):
    bad, good = approved_items(queue, operation=operation, invalid=invalid)
    good_extraction(monkeypatch)
    if invalid == "group":
        config = queue.parent / "config.yaml"
        config.write_text(
            config.read_text().replace("groups: [example, removed]", "groups: [example]")
        )
    result = await workspace.drain(apply=True)
    assert result["ingested"] == 2
    assert len(result["failed"]) == 1
    assert result["failed"][0]["id"] == bad["id"]
    assert ("valid_at" if invalid == "date" else "not allowed") in result["failed"][0]["error"]
    remaining = workspace._read()
    assert [row["id"] for row in remaining] == [bad["id"]]
    assert not remaining[0].get("draining_at")
    assert {row["id"] for row in workspace._read("archive.jsonl")} == {row["id"] for row in good}
    assert workspace._human_set_status({bad["id"]}, "rejected")["changed"] == 1


async def test_retirement_write_failure_reports_confirmed_and_uncertain_changes(queue, monkeypatch):
    bad, good = approved_items(queue, edges=["e0", "e1", "e2"])
    good_extraction(monkeypatch)
    edges = [
        SimpleNamespace(
            uuid=f"e{i}",
            group_id="example",
            invalid_at=None,
            load_fact_embedding=AsyncMock(),
            save=AsyncMock(),
        )
        for i in [0, 1, 2]
    ]
    edges[0].invalid_at = datetime.now(UTC)
    edges[2].save.side_effect = ValueError("write interrupted")
    driver = object()

    @asynccontextmanager
    async def writing(*args, **kwargs):
        yield SimpleNamespace(graph=SimpleNamespace(driver=driver), wrote=False)

    monkeypatch.setattr("kg_mcp.runtime.writing", writing)
    monkeypatch.setattr("kg_mcp.queries.group_scopes", lambda *args: [(driver, ["example"])])
    monkeypatch.setattr(
        EntityEdge, "get_by_uuids", AsyncMock(return_value=[edges[1], edges[2], edges[0]])
    )
    result = await workspace.drain(apply=True)
    assert result["ingested"] == 2
    error = result["failed"][0]["error"]
    assert "confirmed retired=['e1']" in error
    assert "already invalid=['e0']" in error
    assert "write outcome unknown for e2" in error
    assert [row["id"] for row in workspace._read()] == [bad["id"]]
    assert workspace._read()[0].get("draining_at")
    assert workspace._human_set_status({bad["id"]}, "rejected")["changed"] == 0
    assert {row["id"] for row in workspace._read("archive.jsonl")} == {row["id"] for row in good}


async def test_successful_retirement_still_archives_only_when_complete(queue, monkeypatch):
    bad, good = approved_items(queue)
    good_extraction(monkeypatch)
    monkeypatch.setattr(
        ingest,
        "retire_edges",
        AsyncMock(return_value={"retired": ["e1", "e2"], "already_invalid": [], "missing": []}),
    )
    result = await workspace.drain(apply=True)
    assert result["ingested"] == 3
    assert result["failed"] == []
    assert workspace._read() == []
    archived = workspace._read("archive.jsonl")
    retired = next(row for row in archived if row["id"] == bad["id"])
    assert retired["retired"] == ["e1", "e2"]
    assert {row["id"] for row in archived} == {bad["id"], *(row["id"] for row in good)}


@pytest.mark.parametrize("provider", ["falkordb", "neo4j", "ladybug"])
async def test_removed_retirement_group_is_rejected_before_any_backend_writer(
    queue, monkeypatch, provider
):
    from kg_mcp.config import Settings

    settings = Settings.model_validate(
        {"graph": {"groups": ["example"]}, "database": {"provider": provider}}
    )
    monkeypatch.setattr(ingest, "load_config", lambda: settings)

    def no_writer(*args, **kwargs):
        raise AssertionError("writer opened for a removed group")

    monkeypatch.setattr("kg_mcp.runtime.writing", no_writer)
    with pytest.raises(ValueError, match="not allowed"):
        await ingest.retire_edges("removed", ["e"])
