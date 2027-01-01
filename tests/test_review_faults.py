"""Regressions for the nine faults found in the 0.14.0 review; dummy data only."""

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from graphiti_core.edges import EntityEdge

from kg_mcp import ingest, workspace
from kg_mcp.config import Settings
from kg_mcp.export import export_graph, write_snapshot
from kg_mcp.review import _read_decisions, create_decision_template


@pytest.mark.parametrize("arguments", [["~nosuchuser/x.md"], ["~draft.jsonl"],
                                      ["input.jsonl", "--review-output", "~out.jsonl"]])
def test_01_unknown_home_is_a_json_refusal(monkeypatch, capsys, arguments):
    monkeypatch.setattr("sys.argv", ["kg-ingest", *arguments])
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert exc.value.code != 0
    error = json.loads(capsys.readouterr().err)["error"]
    assert "home directory" in error


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("KG_WORKSPACE_DIR", str(tmp_path / "queue"))
    settings = Settings.model_validate({"graph": {"groups": ["example"]}})
    monkeypatch.setattr(workspace, "_config_for", lambda domain: settings)
    monkeypatch.setattr(ingest, "load_config", lambda: settings)
    return tmp_path / "queue"


def approved_retirement(*, valid_at=None):
    item = workspace.retire_facts("example", ["e1", "e2"], reason="Outdated dummy facts.")
    if valid_at is not None:
        item["valid_at"] = valid_at
    workspace._approve(item, by="test")
    workspace._write("pending.jsonl", [item])
    return item


def interrupted_retirement(monkeypatch):
    driver = object()
    stored = {}
    interrupt = [True]

    async def get_edges(*args):
        found = []
        for uuid in ["e1", "e2"]:
            async def save(driver, uuid=uuid):
                stored[uuid] = datetime.now(UTC)

            async def load(driver, uuid=uuid):
                if uuid == "e2" and interrupt[0]:
                    if isinstance(interrupt[0], BaseException):
                        raise interrupt[0]
                    raise ValueError("dummy interrupted write")

            found.append(SimpleNamespace(uuid=uuid, group_id="example",
                                         invalid_at=stored.get(uuid), save=save,
                                         load_fact_embedding=load))
        return found

    @asynccontextmanager
    async def writing(*args, **kwargs):
        yield SimpleNamespace(graph=SimpleNamespace(driver=driver), wrote=False)

    monkeypatch.setattr("kg_mcp.runtime.writing", writing)
    monkeypatch.setattr("kg_mcp.queries.group_scopes", lambda *args: [(driver, ["example"])])
    monkeypatch.setattr(EntityEdge, "get_by_uuids", get_edges)
    return interrupt


async def test_02_partly_written_retirement_keeps_claim(queue, monkeypatch):
    item = approved_retirement()
    interrupted_retirement(monkeypatch)
    assert (await workspace.drain(apply=True))["failed"]
    assert workspace._read()[0].get("draining_at")
    assert workspace._human_set_status({item["id"]}, "rejected")["changed"] == 0
    # Startup recovery must also keep a partial retirement's claim.
    assert workspace._release() == 0


async def test_02_stopped_drain_keeps_confirmed_retirement_progress(queue, monkeypatch):
    class Stopped(BaseException):
        pass

    item = approved_retirement()
    interrupt = interrupted_retirement(monkeypatch)
    interrupt[0] = Stopped()
    with pytest.raises(Stopped):
        await workspace.drain(apply=True)
    assert workspace._read()[0]["retired"] == ["e1"]
    assert workspace._release() == 0
    assert workspace._human_set_status({item["id"]}, "rejected")["changed"] == 0
    interrupt[0] = False
    assert (await workspace.drain(apply=True))["ingested"] == 1
    assert workspace._read("archive.jsonl")[0]["retired"] == ["e1", "e2"]


async def test_03_empty_retirement_date_uses_drain_time(queue, monkeypatch):
    approved_retirement(valid_at="")
    retire = AsyncMock(return_value={"retired": ["e1", "e2"], "already_invalid": [],
                                    "missing": []})
    monkeypatch.setattr(ingest, "retire_edges", retire)
    result = await workspace.drain(apply=True)
    assert result["ingested"] == 1 and not result["failed"]
    assert retire.call_args.kwargs["ended"] is None
    assert not workspace._read()


@pytest.mark.parametrize("decision", [[], {}, ["accept"]])
def test_04_non_string_decision_is_a_clear_refusal(tmp_path, decision):
    path = tmp_path / "decisions.jsonl"
    rows = [{"kind": "review", "format_version": 1},
            {"kind": "decision", "record_kind": "entity_edge", "decision": decision}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="invalid decision"):
        _read_decisions(path)


async def test_05_repeated_staging_preserves_snapshot_and_decisions(tmp_path, monkeypatch):
    settings = Settings.model_validate({"graph": {"groups": ["example"]}})
    monkeypatch.setattr(ingest, "load_config", lambda: settings)
    monkeypatch.setattr("kg_mcp.ladybug.setup_database", lambda *a, **k: None)
    monkeypatch.setattr(ingest, "ingest_records", AsyncMock(return_value={"ingested": 1,
                                                                          "failed": []}))
    monkeypatch.setattr("kg_mcp.runtime.build_graphiti", lambda *a, **k:
                        SimpleNamespace(close=AsyncMock()))

    async def export(*args, output, **kwargs):
        path = Path(output)
        write_snapshot(path, {"kind": "export", "format_version": 2},
                       [{"kind": "entity_edge", "uuid": "e1", "fact": "Dummy fact."}])
        return {"output": output, "record_count": 1}

    monkeypatch.setattr("kg_mcp.export.export_graph", export)
    snapshot = tmp_path / "review.jsonl"
    records = [{"name": "Dummy", "body": "Dummy fact.", "domain": "example"}]
    await ingest.stage_extraction(records, snapshot)
    decisions = Path(str(snapshot) + ".review.jsonl")
    decisions.write_text(decisions.read_text().replace('"decision":"review"',
                                                    '"decision":"accept"'))
    before = snapshot.read_bytes(), decisions.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        await ingest.stage_extraction(records, snapshot)
    assert (snapshot.read_bytes(), decisions.read_bytes()) == before
    # Direct template creation is also unable to reset a reviewed decision file.
    with pytest.raises(ValueError, match="already exists"):
        create_decision_template(snapshot)
    assert decisions.read_bytes() == before[1]


async def test_06_retry_archive_retains_first_runs_retired_facts(queue, monkeypatch):
    approved_retirement()
    interrupt = interrupted_retirement(monkeypatch)
    assert (await workspace.drain(apply=True))["failed"]
    interrupt[0] = False
    assert (await workspace.drain(apply=True))["ingested"] == 1
    archived = workspace._read("archive.jsonl")[0]
    assert archived["retired"] == ["e1", "e2"]
    assert archived["already_invalid"] == []


def test_07_non_utf8_queue_names_the_file(queue):
    queue.mkdir()
    path = queue / "pending.jsonl"
    path.write_bytes(b'{"id":"dummy"}\n\xff')
    with pytest.raises(RuntimeError, match=str(path)):
        workspace._read()


@pytest.mark.parametrize("spelling", ["configured", "middle", "actual"])
@pytest.mark.parametrize("suffix", [".wal", ".writer.lock", ".writer.open", ".writer.open.probe",
                                    ".embedder.json", ".embedder.json.lock", ".embedder.json.tmp"])
async def test_08_every_link_and_tool_sidecar_is_protected(tmp_path, monkeypatch, spelling, suffix):
    actual = tmp_path / "actual.ladybug"
    actual.write_bytes(b"dummy graph")
    middle = tmp_path / "middle.ladybug"
    middle.symlink_to(actual.name)
    configured = tmp_path / "configured.ladybug"
    configured.symlink_to(middle.name)
    settings = Settings.model_validate({"database": {"provider": "ladybug",
                                                    "ladybug": {"path": str(configured)}}})
    output = Path(str(tmp_path / (spelling + ".ladybug")) + suffix)
    output.write_bytes(b"dummy protected input")
    collect = AsyncMock(return_value=[])
    monkeypatch.setattr("kg_mcp.queries.collect", collect)
    with pytest.raises(ValueError, match="export output"):
        await export_graph(None, settings, ["main"], output=str(output))
    assert output.read_bytes() == b"dummy protected input"
    collect.assert_not_called()


@pytest.mark.parametrize("suffix", ["", ".tmp"])
async def test_08_workspace_embedder_record_is_protected(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv("KG_WORKSPACE_DIR", str(tmp_path))
    output = tmp_path / ("embedders.json" + suffix)
    output.write_bytes(b"dummy embedder record")
    monkeypatch.setattr("kg_mcp.queries.collect", AsyncMock(return_value=[]))
    with pytest.raises(ValueError, match="export output"):
        await export_graph(None, Settings(), ["main"], output=str(output))
    assert output.read_bytes() == b"dummy embedder record"


async def test_09_mcp_provenance_keeps_group_scoped_identities(monkeypatch):
    from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

    from kg_mcp.server import create_server

    class Driver:
        def clone(self, database):
            return SimpleNamespace(group=database)

    async def episodes(driver, uuids):
        return [EpisodicNode(uuid="episode", name="Dummy", group_id=driver.group,
                             source=EpisodeType.text, content="Dummy fact.",
                             source_description="dummy", valid_at=datetime.now(UTC),
                             entity_edges=["edge"])]

    async def edges(driver, uuids):
        return [EntityEdge(uuid="edge", name="USES", group_id=driver.group,
                           created_at=datetime.now(UTC),
                           source_node_uuid="node", target_node_uuid="node", fact="Dummy fact.")]

    async def nodes(driver, episodes):
        return [EntityNode(uuid="node", name="Dummy", group_id=driver.group)] * 2

    monkeypatch.setattr(EpisodicNode, "get_by_uuids", episodes)
    monkeypatch.setattr(EntityEdge, "get_by_uuids", edges)
    monkeypatch.setattr("graphiti_core.search.search_utils.get_mentioned_nodes", nodes)
    graph = SimpleNamespace(driver=Driver(), close=AsyncMock())
    monkeypatch.setattr("kg_mcp.runtime.build_graphiti", lambda *a, **k: graph)
    server = create_server(Settings.model_validate({"graph": {"groups": ["a", "b"]}}))
    async with server._mcp_server.lifespan(server._mcp_server):
        result = await server.call_tool("get_episode_entities", {"episode_uuids": ["episode"]})
    payload = result[1] if isinstance(result, tuple) else result
    if not isinstance(payload, dict):
        payload = json.loads(payload[0].text)
    for kind, uuid in [("nodes", "node"), ("edges", "edge")]:
        assert [(row["group_id"], row["uuid"]) for row in payload[kind]] == [("a", uuid),
                                                                         ("b", uuid)]
