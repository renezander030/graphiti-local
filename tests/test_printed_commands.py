"""A command printed for copying names the path the shell will read back."""

from __future__ import annotations

import asyncio
import re
import shlex
from pathlib import Path

import pytest

from kg_mcp import doctor
from kg_mcp import ladybug as adapter
from kg_mcp.config import Settings

FOLDERS = ["plain", "one space", "two  spaces", "it's \"quoted\""]


@pytest.fixture(params=FOLDERS)
def folder(request, tmp_path: Path) -> Path:
    path = tmp_path / request.param
    path.mkdir()
    return path


def _path_in(text: str) -> str:
    command = re.search(r"kg-ladybug-setup --database .* --apply", text)
    assert command, text
    name, flag, path, apply = shlex.split(command[0])
    assert (name, flag, apply) == ("kg-ladybug-setup", "--database", "--apply")
    return path


def test_a_plain_path_is_printed_as_before(tmp_path: Path):
    path = tmp_path / "graph.ladybug"
    assert adapter.setup_command(path) == f"kg-ladybug-setup --database {path} --apply"


def test_errors_of_the_graph(folder: Path, monkeypatch):
    path = str(folder / "graph.ladybug")
    monkeypatch.setattr(adapter, "index_state", lambda connection: None)
    assert _path_in(adapter.index_problem(None, path)) == path
    monkeypatch.setattr(adapter, "index_state", lambda connection: adapter.INDEX_WRITING)
    assert _path_in(adapter.index_problem(None, path)) == path

    monkeypatch.setattr(adapter, "load_extensions", lambda connection: ["FTS"])
    assert _path_in(adapter.extension_status(path)["fix"]) == path

    monkeypatch.setattr("kg_mcp.write_lock.writer_may_be_open", lambda path: False)
    for message in (
        "Runtime exception: Cannot open database in read-only mode while checkpoint "
        "recovery is pending.",
        "IO exception: Failed to load library: x",
        f"Runtime exception: Cannot replay WAL {path}.wal: the record at byte 1 is damaged and "
        "intact records follow it, so it is not a torn tail.",
    ):
        assert _path_in(adapter._explain(RuntimeError(message), path)) == path


def test_a_log_beside_a_link(folder: Path):
    path, link = folder / "graph.ladybug", folder / "link.ladybug"
    path.write_bytes(b"graph")
    link.symlink_to(path)
    Path(f"{link}.wal").write_bytes(b"records")
    with pytest.raises(RuntimeError) as stopped:
        adapter.graph_file(link)
    assert _path_in(str(stopped.value)) == str(path)


def test_doctor(folder: Path, monkeypatch):
    path = folder / "graph.ladybug"
    settings = Settings.model_validate(
        {"database": {"provider": "ladybug", "ladybug": {"path": str(path)}}}
    )
    assert _path_in(doctor.check_database(settings)["detail"]) == str(path)
    path.write_bytes(b"graph")
    report = {"missing_extensions": ["FTS"], "missing_indexes": [], "index_problem": None}
    monkeypatch.setattr(adapter, "inspect_database", lambda path: report)
    assert _path_in(doctor.check_database(settings)["detail"]) == str(path)
    report.update(missing_extensions=[], missing_indexes=["episode_content"])
    assert _path_in(doctor.check_database(settings)["detail"]) == str(path)


@pytest.mark.parametrize("reviewed", [True, False])
def test_the_restore_command_after_a_review(folder: Path, monkeypatch, reviewed):
    from kg_mcp.ingest import stage_extraction

    async def ingest(records, **kwargs):
        return {"ingested": 1, "failed": []}

    async def export(graph, settings, groups, *, output):
        if reviewed:
            Path(output).write_text("snapshot")
        return {"output": output, "record_count": 1}

    class Graph:
        async def close(self):
            pass

    decisions = str(folder / "facts.jsonl.review.jsonl")
    settings = Settings.model_validate({"graph": {"groups": ["example"]}})
    monkeypatch.setattr("kg_mcp.ingest.load_config", lambda: settings)
    monkeypatch.setattr("kg_mcp.ingest.ingest_records", ingest)
    monkeypatch.setattr("kg_mcp.runtime.build_graphiti", lambda *args, **kwargs: Graph())
    monkeypatch.setattr("kg_mcp.export.export_graph", export)
    monkeypatch.setattr("kg_mcp.ladybug.setup_database", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "kg_mcp.review.create_decision_template", lambda snapshot: {"output": decisions}
    )
    snapshot = folder / "facts.jsonl"
    record = {"name": "note", "body": "text", "domain": "example"}
    command = asyncio.run(stage_extraction([record], snapshot))["promote"]
    review = ["--review-decisions", decisions, "--approved-output", f"{snapshot}.approved.jsonl"]
    expected = ["kg-ingest", str(snapshot), "--restore", *(review if reviewed else [])]
    expected += ["--group", "example", "--apply"]
    assert shlex.split(command) == expected
    if folder.name == "plain":
        assert command == " ".join(expected)
