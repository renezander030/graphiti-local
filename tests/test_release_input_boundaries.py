from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from kg_mcp.config import Settings


@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink", "decisions"])
def test_staging_preserves_inputs_before_extraction(tmp_path, monkeypatch, alias):
    import kg_mcp.ingest as ingest

    source = tmp_path / "notes.jsonl"
    source.write_text('{"name":"Aurora","body":"Uses DuckDB"}\n')
    output = source
    if alias == "relative":
        monkeypatch.chdir(tmp_path)
        output = Path("notes.jsonl")
    elif alias in ["symlink", "hardlink"]:
        output = tmp_path / "alias.jsonl"
        getattr(output, "symlink_to" if alias == "symlink" else "hardlink_to")(source)
    elif alias == "decisions":
        output = tmp_path / "review"
        output.with_suffix(".review.jsonl").hardlink_to(source)
    before = source.read_bytes()
    called = []

    async def stage(*a, **k):
        called.append(True)
        raise AssertionError("extraction started")

    monkeypatch.setattr(ingest, "stage_extraction", stage)
    monkeypatch.setattr("sys.argv", ["kg-ingest", str(source), "--review-output", str(output)])
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert exc.value.code == 2
    assert not called
    assert source.read_bytes() == before


@pytest.mark.parametrize("folder", [False, True])
def test_json_date_error_names_file_and_record(tmp_path, folder):
    from kg_mcp.ingest import read_input

    source = tmp_path / "notes.json"
    source.write_text(
        '[{"name":"good","body":"good"},{"name":"bad","body":"bad","valid_at":"soon"}]'
    )
    with pytest.raises(ValueError, match=r"notes.json:2:.*valid_at"):
        read_input(tmp_path if folder else source)


@pytest.mark.parametrize("reason", ["valid_at must be an ISO date", "unconfigured group"])
async def test_queue_landing_isolates_validation_error(monkeypatch, reason):
    from kg_mcp.workspace import _land

    monkeypatch.setattr("kg_mcp.ingest.ingest_records", AsyncMock(side_effect=ValueError(reason)))
    assert await _land({"name": "bad"}) == (None, reason)


@pytest.mark.parametrize("invalid", ["date", "group"])
async def test_drain_keeps_invalid_item_and_lands_next(tmp_path, monkeypatch, invalid):
    import json

    from kg_mcp import ingest, workspace

    config = tmp_path / "config.yaml"
    config.write_text(f"graph:\n  groups: [example]\n  workspace_dir: {tmp_path / 'queue'}\n")
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", str(config))
    bad = workspace.add_proposal("example", "Bad fact.", fact_type="source-fact", provenance="test")
    good = workspace.add_proposal(
        "example", "Good fact.", fact_type="source-fact", provenance="test"
    )
    path = tmp_path / "queue" / "pending.jsonl"
    rows = [bad, good]
    if invalid == "date":
        bad["valid_at"] = "last week"
    else:
        bad["domain"] = "removed"
    for row in rows:
        workspace._approve(row, by="test")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = ingest.ingest_records

    async def land(records, **kwargs):
        # Exercise the real validation for the bad proposal; the valid extraction is a stub.
        if "Bad fact." in records[0]["body"]:
            return await original(records, **kwargs)
        return {"ingested": 1, "receipts": [{"edges": 1, "episode_uuid": "good"}], "failed": []}

    monkeypatch.setattr(ingest, "ingest_records", land)
    result = await workspace.drain(apply=True)
    assert result["ingested"] == 1
    assert len(result["failed"]) == 1
    assert result["failed"][0]["id"] == bad["id"]
    remaining = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["id"] for row in remaining] == [bad["id"]]
    assert not remaining[0].get("landed")


@pytest.mark.parametrize("target", ["config", "database"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
async def test_export_preserves_local_inputs(tmp_path, monkeypatch, target, alias):
    from kg_mcp.export import export_graph

    config = tmp_path / "config.yaml"
    config.write_text("graph: {}")
    database = tmp_path / "graph.ladybug"
    database.write_bytes(b"dummy database")
    settings = Settings.model_validate(
        {"database": {"provider": "ladybug", "ladybug": {"path": str(database)}}}
    )
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", str(config))
    source = config if target == "config" else database
    output = source
    if alias != "same":
        output = tmp_path / "alias"
        getattr(output, "symlink_to" if alias == "symlink" else "hardlink_to")(source)
    before = source.read_bytes()
    collect = AsyncMock(side_effect=AssertionError("graph was read"))
    monkeypatch.setattr("kg_mcp.queries.collect", collect)
    with pytest.raises(ValueError, match="output"):
        await export_graph(None, settings, ["main"], output=str(output))
    assert source.read_bytes() == before
    collect.assert_not_called()


async def test_staging_preserves_config_secret_before_models(tmp_path, monkeypatch):
    from kg_mcp.config import load_config
    from kg_mcp.ingest import stage_extraction

    secret = tmp_path / "key"
    secret.write_text("dummy")
    config = tmp_path / "config.yaml"
    config.write_text("graph:\n  groups: [example]\nllm:\n  model: dummy\n  api_key: ${file:key}\n")
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", str(config))
    assert secret in load_config()._source_paths
    with pytest.raises(ValueError, match="output"):
        await stage_extraction([{"name": "Aurora", "body": "Uses DuckDB"}], secret)
    assert secret.read_text() == "dummy"


@pytest.mark.parametrize("target", ["config", "database", "secret"])
@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink"])
def test_restore_promotion_preserves_configuration_inputs(tmp_path, monkeypatch, target, alias):
    import kg_mcp.ingest as ingest

    secret = tmp_path / "key"
    secret.write_text("dummy")
    database = tmp_path / "graph.ladybug"
    database.write_bytes(b"dummy database")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"database:\n  provider: ladybug\n  ladybug:\n    path: {database}\n"
        "llm:\n  model: dummy\n  api_key: ${file:key}\n"
    )
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", str(config))
    source = {"config": config, "database": database, "secret": secret}[target]
    output = source
    if alias == "relative":
        monkeypatch.chdir(tmp_path)
        output = Path(source.name)
    elif alias != "same":
        output = tmp_path / "alias"
        getattr(output, "symlink_to" if alias == "symlink" else "hardlink_to")(source)
    before = source.read_bytes()
    writer = AsyncMock(side_effect=AssertionError("promotion writer called"))
    monkeypatch.setattr("kg_mcp.review.apply_review_decisions", writer)
    monkeypatch.setattr(
        "sys.argv",
        [
            "kg-ingest",
            str(tmp_path / "snapshot.jsonl"),
            "--restore",
            "--review-decisions",
            str(tmp_path / "decisions.jsonl"),
            "--approved-output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert exc.value.code == 2
    writer.assert_not_called()
    assert source.read_bytes() == before
