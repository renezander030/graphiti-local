"""Snapshots retain identities across graph groups and record kinds."""

from types import SimpleNamespace

from kg_mcp.config import Settings
from kg_mcp.export import export_graph
from kg_mcp.restore import read_snapshot


async def test_export_keeps_same_uuid_in_different_kinds_and_groups(tmp_path, monkeypatch):
    class Driver:
        def __init__(self, group="main"):
            self.group = group

        def clone(self, database):
            return Driver(database)

    async def fetch(driver, groups):
        assert groups == [driver.group]
        return [
            {"kind": kind, "group_id": driver.group, "uuid": "shared", "name": kind}
            for kind in ("entity_node", "episodic_node")
        ]

    monkeypatch.setattr("kg_mcp.export._collect", fetch)
    settings = Settings.model_validate({"graph": {"groups": ["main", "other"]}})
    destination = tmp_path / "snapshot.jsonl"
    result = await export_graph(
        SimpleNamespace(driver=Driver()), settings, ["main", "other"], output=str(destination),
    )
    header, records = read_snapshot(destination)
    assert result["nodes"] == header["record_count"] == len(records) == 4
    assert {(r["kind"], r["group_id"], r["uuid"]) for r in records} == {
        (kind, group, "shared")
        for kind in ("entity_node", "episodic_node")
        for group in ("main", "other")
    }


async def test_export_still_deduplicates_overlapping_ladybug_scopes(tmp_path, monkeypatch):
    async def fetch(driver, groups):
        return [{"kind": "entity_node", "group_id": "", "uuid": "shared", "name": "Aurora"}]

    monkeypatch.setattr("kg_mcp.export._collect", fetch)
    settings = Settings.model_validate({"database": {"provider": "ladybug"}})
    result = await export_graph(
        SimpleNamespace(driver=object()), settings, ["main"], output=str(tmp_path / "s.jsonl"),
    )
    assert result["record_count"] == 1
