import asyncio

import pytest

from kg_mcp.config import Settings
from kg_mcp.export import FORMAT_VERSION, write_snapshot
from kg_mcp.restore import read_snapshot, restore_snapshot


def _snapshot(path, groups):
    records = [{"kind": "entity_node", "uuid": "same", "group_id": group, "name": name}
               for group, name in groups]
    write_snapshot(path, {"kind": "export", "format_version": FORMAT_VERSION}, records)
    return path


def test_snapshot_refuses_conflicting_duplicate_records(tmp_path):
    path = _snapshot(tmp_path / "snapshot.jsonl", [("main", "first"), ("main", "second")])
    with pytest.raises(ValueError, match="duplicate"):
        read_snapshot(path)


def test_snapshot_keeps_same_uuid_in_distinct_groups(tmp_path):
    path = _snapshot(tmp_path / "snapshot.jsonl", [("main", "first"), ("other", "second")])
    assert len(read_snapshot(path)[1]) == 2


def test_restore_override_refuses_identity_collisions_before_opening_backend(tmp_path, monkeypatch):
    path = _snapshot(tmp_path / "snapshot.jsonl", [("main", "first"), ("other", "second")])
    monkeypatch.setattr("kg_mcp.restore.load_config", lambda: Settings())
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(restore_snapshot(path, apply=False, group="main"))
