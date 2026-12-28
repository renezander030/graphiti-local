"""Embedded graphs after a killed writer, after an upgrade, and under repeated searches."""

from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_ladybug_backend import _extensions_available

pytestmark = pytest.mark.skipif(
    not _extensions_available(), reason="Ladybug search extensions are not installed"
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
# A log record over about 4 KB broke the log before Ladybug 0.21; 768 numbers are more.
WIDTH = 768

WRITER = """
import asyncio, sys
from test_ladybug_crash_and_upgrade import save_city
from kg_mcp.ladybug import build_ladybug_driver

async def main():
    driver = build_ladybug_driver(sys.argv[1])
    for index in range(20):
        await save_city(driver, f"stadt{chr(97 + index)}")  # the index drops digits
    node = await save_city(driver, "Bremen")
    node.name = "Hamburg"
    await node.save(driver)
    print("written", flush=True)
    sys.stdin.read()

asyncio.run(main())
"""


async def save_city(driver, name: str):
    from graphiti_core.nodes import EntityNode

    node = EntityNode(
        name=name, group_id="", summary="", created_at=NOW, name_embedding=[0.1] * WIDTH
    )
    await node.save(driver)
    return node


async def save_fact(driver, source, target, fact: str, vector: list[float]):
    from graphiti_core.edges import EntityEdge

    await EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        group_id="",
        name="NOTE",
        fact=fact,
        created_at=NOW,
        valid_at=NOW,
        fact_embedding=vector,
    ).save(driver)


async def find(driver, word: str) -> list[str]:
    from graphiti_core.search.search_filters import SearchFilters
    from graphiti_core.search.search_utils import node_fulltext_search

    return [node.name for node in await node_fulltext_search(driver, word, SearchFilters())]


async def facts(driver, word: str) -> list[str]:
    from graphiti_core.search.search_filters import SearchFilters
    from graphiti_core.search.search_utils import edge_fulltext_search

    return sorted(e.fact for e in await edge_fulltext_search(driver, word, SearchFilters()))


async def count(driver) -> int:
    rows, _, _ = await driver.execute_query("MATCH (n:Entity) RETURN count(n) AS c")
    return rows[0]["c"]


@pytest.fixture
def graph(tmp_path: Path) -> Path:
    from kg_mcp.ladybug import build_ladybug_driver

    path = tmp_path / "graph.ladybug"

    async def build():
        driver = build_ladybug_driver(str(path))
        for name in ("Köln", "Müller", "Lisbon"):
            await save_city(driver, name)
        await driver.close()

    asyncio.run(build())
    return path


@pytest.fixture
def writer(graph: Path):
    process = subprocess.Popen(
        [sys.executable, "-c", WRITER, str(graph)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).parent,  # so the script can import this file
    )
    assert process.stdout.readline() == "written\n"
    yield process
    process.kill()
    process.communicate()


def _kill(process: subprocess.Popen) -> None:
    process.kill()
    assert process.wait() == -signal.SIGKILL


def _set_state(path: Path, state: str) -> None:
    import ladybug

    database = ladybug.Database(str(path))
    connection = ladybug.Connection(database)
    connection.execute(f"COMMENT ON TABLE Entity IS '{state}'")
    connection.close()
    database.close()


def _found(path: Path, *words: str) -> list[list[str]]:
    from kg_mcp.ladybug import build_ladybug_driver

    async def run():
        driver = build_ladybug_driver(str(path), read_only=True)
        try:
            return [await find(driver, word) for word in words]
        finally:
            await driver.close()

    return asyncio.run(run())


def test_killed_writer_keeps_its_records_and_setup_repairs_search(graph: Path, writer):
    from kg_mcp.ladybug import build_ladybug_driver, inspect_database, setup_database

    _kill(writer)

    with pytest.raises(RuntimeError, match=r"stopped without closing.*kg-ladybug-setup"):
        build_ladybug_driver(str(graph), read_only=True)
    assert "kg-ladybug-setup" in inspect_database(str(graph))["index_problem"]

    setup_database(graph, quiet=True)
    assert inspect_database(str(graph))["index_problem"] is None
    assert _found(graph, "stadth", "stadtt", "Hamburg", "Bremen", "Köln") == [
        ["stadth"],
        ["stadtt"],
        ["Hamburg"],
        [],
        ["Köln"],
    ]
    driver = build_ladybug_driver(str(graph), read_only=True)
    assert asyncio.run(count(driver)) == 3 + 21
    asyncio.run(driver.close())


def test_the_next_writer_repairs_search_too(graph: Path, writer):
    from kg_mcp.ladybug import build_ladybug_driver

    _kill(writer)
    asyncio.run(build_ladybug_driver(str(graph)).close())
    assert _found(graph, "stadtt", "Hamburg", "Bremen") == [["stadtt"], ["Hamburg"], []]


def test_reader_beside_a_writer_works_and_notices_when_it_is_killed(graph: Path, writer):
    from kg_mcp.ladybug import build_ladybug_driver, setup_database

    reader = build_ladybug_driver(str(graph), read_only=True)
    try:
        assert asyncio.run(count(reader)) == 3 + 21
        assert reader.reopen_if_changed() is False
        _kill(writer)
        for _ in range(3):
            with pytest.raises(RuntimeError, match="kg-ladybug-setup"):
                reader.reopen_if_changed()
        setup_database(graph, quiet=True)
        assert reader.reopen_if_changed() is True
        assert asyncio.run(find(reader, "Hamburg")) == ["Hamburg"]
        assert reader.reopen_if_changed() is False
    finally:
        asyncio.run(reader.close())


def test_running_server_refuses_until_setup_and_needs_no_restart(graph: Path, writer, monkeypatch):
    import graphiti_core.embedder.openai as openai_embedder
    from test_v05_multi_user import _call

    from kg_mcp.config import Settings
    from kg_mcp.ladybug import setup_database
    from kg_mcp.server import create_server

    class Unrelated(openai_embedder.OpenAIEmbedder):
        """Close to no stored vector, so only the full-text index can find a name."""

        async def create(self, input_data):
            return [1.0, -1.0] * (WIDTH // 2)

    monkeypatch.setattr(openai_embedder, "OpenAIEmbedder", Unrelated)
    settings = Settings.model_validate(
        {
            "graph": {"groups": ["example"]},
            "database": {"provider": "ladybug", "ladybug": {"path": str(graph)}},
            "llm": {"model": "test", "api_key": "test"},
            "embedder": {"model": "nomic-embed-text", "dimensions": WIDTH, "api_key": "test"},
        }
    )
    server = create_server(settings)

    async def scenario():
        async with server.settings.lifespan(server):
            assert "error" not in await _call(server, "search_nodes", {"query": "Lisbon"})
            _kill(writer)
            for _ in range(3):
                answer = await _call(server, "search_nodes", {"query": "Hamburg"})
                assert "kg-ladybug-setup" in answer["error"]
            setup_database(graph, quiet=True)
            return await _call(server, "search_nodes", {"query": "Hamburg"})

    answer = asyncio.run(scenario())
    assert "Hamburg" in [node["name"] for node in answer["nodes"]]


def test_reader_keeps_trying_after_an_open_failed(graph: Path, monkeypatch):
    """Whatever stopped the reopening, the old handle must not answer afterwards."""
    from kg_mcp import ladybug as adapter

    reader = adapter.build_ladybug_driver(str(graph), read_only=True)
    try:
        driver = adapter.build_ladybug_driver(str(graph))
        asyncio.run(save_city(driver, "Porto"))
        asyncio.run(driver.close())
        with monkeypatch.context() as patch:

            def unreadable(path, *, read_only):
                raise RuntimeError("IO exception: Cannot open file: Permission denied")

            patch.setattr(adapter, "_open_file", unreadable)
            for _ in range(3):
                with pytest.raises(RuntimeError, match="Permission denied"):
                    reader.reopen_if_changed()
        assert reader.reopen_if_changed() is True
        assert asyncio.run(find(reader, "Porto")) == ["Porto"]
    finally:
        asyncio.run(reader.close())


def test_a_failed_client_does_not_hide_a_finished_writers_record(graph: Path, monkeypatch):
    import ladybug

    from kg_mcp.ladybug import build_ladybug_driver

    reader = build_ladybug_driver(str(graph), read_only=True)
    try:
        driver = build_ladybug_driver(str(graph))
        asyncio.run(save_city(driver, "Porto"))
        asyncio.run(driver.close())
        with monkeypatch.context() as patch:

            def fail(*args, **kwargs):
                raise RuntimeError("no client this time")

            patch.setattr(ladybug, "AsyncConnection", fail)
            with pytest.raises(RuntimeError, match="no client this time"):
                reader.reopen_if_changed()
        for _ in range(3):
            reader.reopen_if_changed()
            assert asyncio.run(find(reader, "Porto")) == ["Porto"]
    finally:
        asyncio.run(reader.close())


def test_a_commit_while_the_reader_opens_is_not_missed(graph: Path, monkeypatch):
    from kg_mcp import ladybug as adapter

    look = adapter.missing_indexes

    def commit_meanwhile(connection):
        found = look(connection)
        monkeypatch.setattr(adapter, "missing_indexes", look)
        driver = adapter.build_ladybug_driver(str(graph))
        asyncio.run(save_city(driver, "Porto"))
        asyncio.run(driver.close())
        return found

    monkeypatch.setattr(adapter, "missing_indexes", commit_meanwhile)
    reader = adapter.build_ladybug_driver(str(graph), read_only=True)
    try:
        reader.reopen_if_changed()
        assert asyncio.run(count(reader)) == 3 + 1
    finally:
        asyncio.run(reader.close())


def test_an_unfinished_save_names_setup_only_when_the_writer_is_gone(tmp_path: Path, monkeypatch):
    import ladybug

    from kg_mcp import ladybug as adapter
    from kg_mcp.write_lock import hold_open_lock

    def pending(*args, **kwargs):
        raise RuntimeError(
            "Runtime exception: Cannot open database in read-only mode while checkpoint "
            "recovery is pending."
        )

    path = tmp_path / "graph.ladybug"
    monkeypatch.setattr(ladybug, "Database", pending)
    lock = hold_open_lock(path)
    with pytest.raises(RuntimeError, match=r"is saving.*try again"):
        adapter.open_database(str(path), read_only=True)
    lock.release()
    with pytest.raises(RuntimeError, match=r"stopped while it was saving.*kg-ladybug-setup"):
        adapter.open_database(str(path), read_only=True)


def test_following_the_rename_advice_can_be_undone(graph: Path, writer, monkeypatch, tmp_path):
    """The advice was wrong here: the log is healthy and only memory was short."""
    import shutil

    import ladybug

    from kg_mcp.ladybug import build_ladybug_driver, setup_database

    _kill(writer)
    log = Path(f"{graph}.wal")

    open_engine = ladybug.Database

    def fail(path=":memory:", *args, **kwargs):
        if path == ":memory:":
            return open_engine(path, *args, **kwargs)
        raise MemoryError("std::bad_alloc")

    with monkeypatch.context() as patch:
        patch.setattr(ladybug, "Database", fail)
        with pytest.raises(RuntimeError, match=r"copy .* together .* rename the log"):
            build_ladybug_driver(str(graph), read_only=True)

    copies = tmp_path / "copies"
    copies.mkdir()
    for file in (graph, log):
        shutil.copy(file, copies)
    log.rename(f"{log}.broken")
    setup_database(graph, quiet=True)
    assert _found(graph, "Hamburg", "Lisbon") == [[], ["Lisbon"]]
    driver = build_ladybug_driver(str(graph))
    asyncio.run(save_city(driver, "Porto"))
    asyncio.run(driver.close())

    for file in (graph, log):
        shutil.copy(copies / file.name, file)
    setup_database(graph, quiet=True)
    assert _found(graph, "Hamburg", "stadth", "Lisbon") == [["Hamburg"], ["stadth"], ["Lisbon"]]
    reader = build_ladybug_driver(str(graph), read_only=True)
    assert asyncio.run(count(reader)) == 3 + 21
    asyncio.run(reader.close())


def test_a_link_to_the_graph_shows_a_killed_writers_records(graph: Path, writer, tmp_path):
    from kg_mcp.ladybug import build_ladybug_driver, inspect_database, setup_database

    link = tmp_path / "link.ladybug"
    link.symlink_to(graph)
    _kill(writer)
    with pytest.raises(RuntimeError, match=r"stopped without closing.*kg-ladybug-setup"):
        build_ladybug_driver(str(link), read_only=True)
    assert inspect_database(str(link))["index_problem"]
    setup_database(link, quiet=True)
    assert _found(link, "Hamburg", "stadth") == [["Hamburg"], ["stadth"]]


@pytest.mark.parametrize("state", ["", "graphiti-local full-text 0 ready"])
def test_graph_from_an_older_version_is_noticed_until_setup_has_finished(
    graph: Path, monkeypatch, state
):
    from kg_mcp import ladybug as adapter

    _set_state(graph, state)
    with pytest.raises(RuntimeError, match=r"older version.*kg-ladybug-setup"):
        adapter.build_ladybug_driver(str(graph), read_only=True)

    def stop(connection):
        raise KeyboardInterrupt

    # Stop the rebuild after the old indexes are gone and before the new ones exist.
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "ensure_indexes", stop)
        with pytest.raises(KeyboardInterrupt):
            adapter.setup_database(graph, quiet=True)
    with pytest.raises(RuntimeError, match="kg-ladybug-setup"):
        adapter.build_ladybug_driver(str(graph), read_only=True)

    # Stop it after the new indexes exist and before the graph is marked.
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "mark_indexes_ready", stop)
        with pytest.raises(KeyboardInterrupt):
            adapter.setup_database(graph, quiet=True)
    with pytest.raises(RuntimeError, match="kg-ladybug-setup"):
        adapter.build_ladybug_driver(str(graph), read_only=True)

    adapter.setup_database(graph, quiet=True)
    assert _found(graph, "Köln", "Müller", "Lisbon") == [["Köln"], ["Müller"], ["Lisbon"]]


def test_unreadable_log_names_the_cause_and_the_safe_steps(graph: Path, writer):
    from kg_mcp.ladybug import build_ladybug_driver, setup_database

    _kill(writer)
    log = Path(f"{graph}.wal")
    content = bytearray(log.read_bytes())
    content[len(content) // 2] ^= 0xFF
    log.write_bytes(content)

    for attempt in (
        lambda: build_ladybug_driver(str(graph), read_only=True),
        lambda: build_ladybug_driver(str(graph)),
        lambda: setup_database(graph, quiet=True),
    ):
        with pytest.raises(RuntimeError, match=r"cannot be read.*copy.*rename the log"):
            attempt()
    assert log.read_bytes() == content

    log.rename(f"{log}.broken")
    setup_database(graph, quiet=True)
    assert _found(graph, "Köln", "stadth") == [["Köln"], []]


def test_repeated_searches_on_one_connection_do_not_mix(tmp_path: Path):
    """Ladybug 0.20.4 added the hits of earlier searches to every later answer."""
    from graphiti_core.search.search_filters import SearchFilters
    from graphiti_core.search.search_utils import edge_similarity_search

    from kg_mcp.ladybug import build_ladybug_driver

    def axis(position: int) -> list[float]:
        return [1.0 if index == position else 0.0 for index in range(WIDTH)]

    words = ["Köln", "Müller", "Lisbon", "Oslo", "Zürich", "Porto", "Bremen", "Malmö"]

    async def check(driver, known: list[str]) -> None:
        for word in [*known, *reversed(known), known[0], known[0]]:
            assert await facts(driver, word) == [f"{word} has a harbour"]
            assert await facts(driver, "Atlantis") == []
            hits = await edge_similarity_search(
                driver, axis(words.index(word)), None, None, SearchFilters(), min_score=0.9
            )
            assert [hit.fact for hit in hits] == [f"{word} has a harbour"]

    async def run():
        path = str(tmp_path / "graph.ladybug")
        driver = build_ladybug_driver(path)
        a, b = await save_city(driver, "a"), await save_city(driver, "b")
        for position, word in enumerate(words):
            await save_fact(driver, a, b, f"{word} has a harbour", axis(position))
            await check(driver, words[: position + 1])
        await driver.close()
        reader = build_ladybug_driver(path, read_only=True)
        await check(reader, words)
        await reader.close()

    asyncio.run(run())
