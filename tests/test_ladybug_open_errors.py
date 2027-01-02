"""Why a graph does not open: the engine's own errors, whatever the files are called.

Real engine errors: a second writer, a damaged log, a missing graph, an unreadable log or
graph, an unknown file. Simulated, because the engine cannot be made to give them on demand:
a failed allocation, an unfinished checkpoint, a missing extension library, a refused download.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kg_mcp import ladybug as adapter
from kg_mcp import write_lock
from kg_mcp.write_lock import writer_may_be_open

SAVED = 3
# A program that is not graphiti-local: it holds the engine's lock and no lock of ours.
FOREIGN_WRITER = """
import sys, ladybug
held = []
for path in sys.argv[1:]:
    database = ladybug.Database(path)
    connection = ladybug.Connection(database)
    for number in range(3):
        connection.execute("CREATE (:T {id: $id, text: $text})", {"id": number, "text": "x" * 900})
    held.append((database, connection))
print("written", flush=True)
sys.stdin.read()
"""
NAMES = [
    ("wal", "graph.ladybug"),
    ("WAL", "graph.wal.ladybug"),
    ("lock", "graph.lock"),
    ("checksum", "checksum.ladybug"),
    ("read only", "READ ONLY.ladybug"),
    ("404", "std::bad_alloc"),
    ("Could not set lock on file : ", "is damaged and intact records follow it"),
]


def _writer(*paths: Path) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-c", FOREIGN_WRITER, *map(str, paths)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout.readline() == "written\n"
    return process


def _kill(process: subprocess.Popen) -> None:
    process.kill()
    process.communicate()


def _damage(path: Path) -> None:
    log = Path(f"{path}.wal")
    content = bytearray(log.read_bytes())
    content[len(content) // 2] ^= 0xFF
    log.write_bytes(content)


def _records(path: str, *, read_only: bool = True) -> int:
    import ladybug

    database = adapter._open_file(adapter.graph_file(path), read_only=read_only)
    connection = ladybug.Connection(database)
    try:
        return connection.execute("MATCH (t:T) RETURN count(t)").get_next()[0]
    finally:
        connection.close()
        database.close()


def _error(path: str, *, read_only: bool) -> str:
    with pytest.raises((RuntimeError, MemoryError)) as stopped:
        adapter._open_file(adapter.graph_file(path), read_only=read_only)
    return str(stopped.value)


@pytest.fixture(scope="module")
def empty_graph(tmp_path_factory) -> Path:
    import ladybug

    path = tmp_path_factory.mktemp("seed") / "graph.ladybug"
    database = ladybug.Database(str(path))
    connection = ladybug.Connection(database)
    connection.execute("CREATE NODE TABLE T(id INT64 PRIMARY KEY, text STRING)")
    connection.execute("CHECKPOINT")
    connection.close()
    database.close()
    return path


@pytest.fixture
def named(tmp_path: Path, empty_graph: Path, monkeypatch) -> dict[Path, list[str]]:
    """Every awkward name, and the ways to write its path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    found = {}
    for number, (folder, name) in enumerate(NAMES):
        path = tmp_path / folder / name
        path.parent.mkdir()
        shutil.copy(empty_graph, path)
        links = tmp_path / f"links {number}"
        links.mkdir()
        (links / "wal.lock").symlink_to(path)
        (links / "wal").symlink_to(path.parent)
        found[path] = [
            str(path),
            f"./{folder}/{name}",
            f"{folder}/../{folder}/{name}",
            f"~/{folder}/{name}",
            f"{path}/",
            f"{path}/.",
            str(links / "wal.lock"),
            str(links / "wal" / name),
        ]
    return found


def test_beside_a_healthy_writer(named):
    writer = _writer(*named)
    try:
        for path, forms in named.items():
            for form in forms:
                assert _records(form) == SAVED, form
                message = _error(form, read_only=False)
                assert "another process holds" in message, form
                assert "rename" not in message, form
            assert Path(f"{path}.wal").stat().st_size
    finally:
        _kill(writer)


def test_a_damaged_log_beside_a_living_writer_is_left_alone(named):
    writer = _writer(*named)
    try:
        for path, forms in named.items():
            _damage(path)
            for form in forms:
                message = _error(form, read_only=True)
                assert "may have it open for writing" in message, form
                assert "Leave the files as they are" in message, form
                assert "rename" not in message, form
                assert "is damaged and intact records follow it" in message, form
                assert "truncate" not in message, form
                assert "another process holds" in _error(form, read_only=False), form
    finally:
        _kill(writer)


def test_after_a_killed_writer(named):
    _kill(_writer(*named))
    for path, forms in named.items():
        for form in forms:
            assert _records(form) == SAVED, form
        _damage(path)
        for form in (forms[1], forms[6]):
            for read_only in (True, False):
                message = _error(form, read_only=read_only)
                assert f"copy {path} and {path}.wal together" in message, form
                assert f"rename the log to {path}.wal.broken" in message, form
                assert "put both copies back" in message, form
                assert "truncate" not in message, form


needs_permissions = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="NOT CHECKED: root and Windows ignore the file permissions this test sets",
)


@needs_permissions
def test_a_graph_without_permission_beside_a_healthy_writer(named):
    writer = _writer(*named)
    try:
        for path, forms in named.items():
            path.chmod(0)
            for form in forms:
                for read_only in (True, False):
                    message = _error(form, read_only=read_only)
                    assert "Permission denied" in message, form
                    assert "another process" not in message, form
                    assert "log" not in message.replace(str(path), ""), form
            path.chmod(0o644)
            assert _records(forms[1]) == SAVED
    finally:
        _kill(writer)


@needs_permissions
def test_an_unreadable_file_keeps_the_engines_words(named):
    _kill(_writer(*named))
    for path, forms in named.items():
        for blocked in (Path(f"{path}.wal"), path):
            blocked.chmod(0)
            for read_only in (True, False):
                message = _error(forms[1], read_only=read_only)
                assert message.startswith("IO exception: Cannot open file"), message
                assert "rename" not in message and "another process" not in message
            blocked.chmod(0o644)
        assert _records(forms[1]) == SAVED


def test_no_graph_and_no_graph_file(named):
    for path, forms in named.items():
        path.unlink()
        assert "not found" in _error(forms[1], read_only=True)
        path.write_bytes(b"something else" * 500)
        Path(f"{path}.wal").write_bytes(b"records")
        message = _error(forms[1], read_only=True)
        assert "not a valid" in message and "rename" not in message


SIMULATED = [
    (MemoryError("std::bad_alloc"), "rename the log"),
    (RuntimeError("std::bad_alloc"), "rename the log"),
    (RuntimeError("Runtime exception: Cannot open database in read-only mode while checkpoint "
                  "recovery is pending."), "stopped while it was saving"),
    (RuntimeError("IO exception: Failed to load library: /wal/lock/libfts.lbug_extension"),
     "extensions that are not installed"),
    # The engine asks for these files to be kept; they may hold committed pages.
    (RuntimeError("Runtime exception: Cannot recover checkpoint WAL /g.wal: shadow file /g.shadow "
                  "is missing. Do not delete the WAL or shadow files; they hold committed pages."),
     "Do not delete the WAL"),
    (RuntimeError("Runtime exception: Cannot replay WAL {path}.wal: the record at byte 9 matches "
                  "its checksum but cannot be replayed, so it is not a torn tail. The WAL is kept. "
                  "To open the database without the transactions from that point on, truncate "
                  "the WAL to 9 bytes. Error: x"), "matches its"),
    (RuntimeError("Runtime exception: Found a shadow file for database {path} but no valid "
                  "database header. The database is corrupted, please recreate it."),
     "is corrupted"),
    (RuntimeError("Something about a lock, a WAL checksum and READ ONLY 404"), "Something about"),
]


@pytest.mark.parametrize("living", [False, True])
def test_simulated_errors(named, monkeypatch, living):
    import ladybug

    writer = _writer(*named)
    if not living:
        _kill(writer)
    try:
        for error, expected in SIMULATED:

            def fail(path, *args, error=error, **kwargs):
                raise type(error)(str(error).replace("{path}", path))

            with monkeypatch.context() as patch:
                patch.setattr(ladybug, "Database", fail)
                for forms in list(named.values())[:3]:
                    message = _error(forms[1], read_only=True)
                    if living and expected == "rename the log":
                        assert "may have it open for writing" in message
                    else:
                        assert expected in message
                    assert "truncate" not in message and "recreate" not in message
                    wanted = expected == "rename the log" and not living
                    assert ("rename the log" in message) == wanted
    finally:
        _kill(writer)


def test_a_failed_allocation_without_a_log_blames_no_log(named, monkeypatch):
    import ladybug

    def fail(*args, **kwargs):
        raise MemoryError("std::bad_alloc")

    monkeypatch.setattr(ladybug, "Database", fail)
    with pytest.raises(MemoryError):
        adapter._open_file(str(next(iter(named))), read_only=True)


def test_who_may_be_writing(tmp_path: Path, empty_graph: Path, monkeypatch):
    import ladybug

    path = tmp_path / "graph.ladybug"
    shutil.copy(empty_graph, path)
    assert writer_may_be_open(path) is False
    writer = _writer(path)
    assert writer_may_be_open(path) is True  # another program, without our lock
    _kill(writer)
    assert writer_may_be_open(path) is False
    own = ladybug.Database(str(path))
    assert writer_may_be_open(path) is True  # this very process
    assert writer_may_be_open(path) is True  # and asking did not release its lock
    own.close()
    assert writer_may_be_open(path) is False
    assert writer_may_be_open(tmp_path / "missing") is True  # cannot tell
    monkeypatch.setattr(sys, "executable", str(tmp_path / "no-python"))
    assert writer_may_be_open(path) is True  # cannot tell


def test_asking_for_a_writer_never_stops_one(tmp_path: Path, empty_graph: Path):
    path = tmp_path / "graph.ladybug"
    shutil.copy(empty_graph, path)
    # Paused after the question, with the file still open: the longest it can be in the way.
    paused = write_lock._ASK_ENGINE_LOCK + "sys.stdout.flush()\nsys.stdin.read()\n"
    question = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", paused, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert question.stdout.readline() == "free\n"
        writer = _writer(path)
        _kill(writer)
    finally:
        _kill(question)


@pytest.mark.parametrize("command", ["ask", "doctor", "setup", "server"])
def test_no_command_shows_the_engines_advice(tmp_path, empty_graph, command):
    import json

    path = tmp_path / "graph.ladybug"
    shutil.copy(empty_graph, path)
    config = tmp_path / "config.yaml"
    nobody = "http://127.0.0.1:9/v1"
    config.write_text(
        json.dumps(
            {
                "graph": {"groups": ["example"], "workspace_dir": str(tmp_path / "ws")},
                "database": {"provider": "ladybug", "ladybug": {"path": str(path)}},
                "llm": {"model": "test", "api_key": "test", "api_url": nobody},
                "embedder": {"model": "test", "api_key": "test", "api_url": nobody},
            }
        )
    )
    call = {
        "ask": "from kg_mcp.cli import main; sys.argv = ['kg', 'ask', 'x', 'example', '--keyword']",
        "doctor": "from kg_mcp.cli import main; sys.argv = ['kg', 'doctor']",
        "setup": "from kg_mcp.ladybug import setup_main as main; "
        f"sys.argv = ['setup', '--database', {str(path)!r}, '--apply']",
        "server": "from kg_mcp.server import main; sys.argv = ['graphiti-local']",
    }[command]
    writer = _writer(path)
    _damage(path)
    _kill(writer)
    shown = subprocess.run(
        [sys.executable, "-c", f"import sys; {call}; main()"],
        env=dict(os.environ, GRAPHITI_LOCAL_CONFIG=str(config), KG_WORKSPACE_DIR=str(tmp_path)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    text = shown.stdout + shown.stderr
    assert "put both copies back" in text
    assert "truncate" not in text
    with pytest.raises(RuntimeError) as stopped:
        adapter.open_database(str(path), read_only=True)
    assert "truncate" in str(stopped.value.__context__)  # the full text is still there


def test_a_log_beside_a_link_is_named_not_passed_over(tmp_path: Path, empty_graph: Path):
    path, link = tmp_path / "graph.ladybug", tmp_path / "link.ladybug"
    shutil.copy(empty_graph, path)
    link.symlink_to(path)
    _kill(_writer(link))  # the engine itself, like older versions, logs beside the link
    assert Path(f"{link}.wal").stat().st_size
    with pytest.raises(RuntimeError, match=r"is a link to.*copy.*move the log there"):
        adapter.graph_file(link)
    with pytest.raises(RuntimeError, match="is a link to"):
        adapter.setup_database(link, quiet=True)
    Path(f"{link}.wal").rename(f"{path}.wal")
    assert _records(str(link)) == SAVED


RECREATE = ", please recreate it"
TRUNCATE = (
    " To open the database without the transactions from that point on, "
    "truncate the WAL to 9 bytes."
)
DELETE = " If it is safe to do so, please delete this file and restart the database."
# (folder, file): the engine's advice, whole or in part, also around a line break.
ADVICE_NAMES = [
    ("plain", f"cause{RECREATE}"),
    (f"folder{RECREATE}.", "graph.ladybug"),
    ("plain too", f"graph{TRUNCATE}"),
    (f"folder{TRUNCATE}", "graph.ladybug"),
    (" To open the database without the transactions ", f"graph{DELETE}"),
    (f"two\nlines{TRUNCATE}", f"graph\n{RECREATE}."),
    (".wal: the record at byte 1 is damaged and intact records follow it, so it", "x.wal: y"),
]


@pytest.fixture(params=ADVICE_NAMES, ids=range(len(ADVICE_NAMES)))
def advised(request, tmp_path: Path, empty_graph: Path) -> Path:
    folder, name = request.param
    path = tmp_path / folder / name
    path.parent.mkdir()
    shutil.copy(empty_graph, path)
    return path


def _failure(path: Path, *, read_only: bool) -> BaseException:
    with pytest.raises((RuntimeError, MemoryError)) as stopped:
        adapter._open_file(adapter.graph_file(path), read_only=read_only)
    return stopped.value


def _shown(error: BaseException, path: Path) -> str:
    """Everything a traceback prints, without the path, whose name is the user's own."""
    import traceback

    return "".join(traceback.format_exception(error)).replace(str(path), "PATH")


@needs_permissions
def test_a_path_with_advice_and_no_permission(advised: Path):
    for read_only in (True, False):
        advised.chmod(0)
        error = _failure(advised, read_only=read_only)
        advised.chmod(0o644)
        assert str(error) == f"IO exception: Cannot open file {advised}: Permission denied"


def test_a_path_with_advice_beside_a_writer(advised: Path):
    writer = _writer(advised)
    try:
        assert _records(str(advised)) == SAVED
        error = _failure(advised, read_only=False)
        assert str(error).startswith(f"another process holds {advised} open for writing")
        # Nothing was cut, so the engine's own words are still chained and shown.
        assert f"file : {advised} (Lock is held by PID {writer.pid})" in str(error.__cause__)
        _damage(advised)
        error = _failure(advised, read_only=True)
        assert str(error).startswith(f"the graph {advised} does not open now")
        assert "Checksum verification failed" in str(error)
        assert "truncate the WAL" not in _shown(error, advised)
    finally:
        _kill(writer)
    for read_only in (True, False):
        error = _failure(advised, read_only=read_only)
        assert f"copy {advised} and {advised}.wal together" in str(error)
        assert f"Cannot replay WAL {advised}.wal: the record at byte" in str(error)
        assert "Checksum verification failed" in str(error)
        assert "truncate the WAL" not in _shown(error, advised)
        assert "truncate the WAL" in str(error.__context__).replace(str(advised), "")


def test_a_path_with_advice_and_an_unknown_error(advised: Path, monkeypatch):
    import ladybug

    advised.unlink()
    advised.mkdir()
    for read_only in (True, False):
        error = _failure(advised, read_only=read_only)
        assert str(error) == f"Runtime exception: Database path cannot be a directory: {advised}"
    text = f"Runtime exception: Something new about {advised}{TRUNCATE}{RECREATE}. Why: x"

    def fail(*args, **kwargs):
        raise RuntimeError(text)

    monkeypatch.setattr(ladybug, "Database", fail)
    assert str(_failure(advised, read_only=True)) == text


def test_a_log_of_another_graph_is_not_to_be_deleted(advised: Path):
    """Real: the graph file was replaced by a new one while its log was left."""
    _kill(_writer(advised))
    advised.write_bytes(b"")
    for read_only in (True, False):
        error = _failure(advised, read_only=read_only)
        assert f"temporary file '{advised}.wal' does not match" in str(error)
        assert "please delete" not in _shown(error, advised)
        assert "please delete" in str(error.__context__).replace(str(advised), "")


@pytest.mark.parametrize("what", ["a shadow file", "checkpoint recovery artifacts"])
def test_a_graph_without_header_is_not_to_be_recreated(advised: Path, monkeypatch, what):
    """Simulated: both messages are in the engine, but no file made it give them."""
    import ladybug

    start = f"Runtime exception: Found {what} for database {advised} but no valid database header."

    def fail(*args, **kwargs):
        raise RuntimeError(f"{start} The database is corrupted, please recreate it.")

    monkeypatch.setattr(ladybug, "Database", fail)
    error = _failure(advised, read_only=True)
    assert str(error) == f"{start} The database is corrupted."
    assert "recreate" not in _shown(error, advised)


def test_a_missing_library_keeps_its_cause(advised: Path, monkeypatch):
    import ladybug

    cause = f"IO exception: Failed to load library: {advised}/libfts which is needed: Why"

    def fail(*args, **kwargs):
        raise RuntimeError(cause)

    monkeypatch.setattr(ladybug, "Database", fail)
    error = _failure(advised, read_only=True)
    assert "kg-ladybug-setup" in str(error) and str(error).endswith(f"Cause: {cause}")


async def test_an_mcp_answer_keeps_the_cause_and_drops_the_advice(tmp_path: Path, empty_graph):
    from kg_mcp.config import Settings
    from kg_mcp.server import create_server

    folder = tmp_path / f"graphs{RECREATE}"
    settings = Settings.model_validate(
        {
            "graph": {"groups": ["example"], "workspace_dir": str(tmp_path / "ws")},
            "database": {
                "provider": "ladybug",
                "ladybug": {"layout": "per-group", "directory": str(folder)},
            },
            "llm": {"model": "test", "api_key": "test"},
            "embedder": {"model": "test", "api_key": "test", "api_url": "http://127.0.0.1:9/v1"},
        }
    )
    path = Path(settings.database.ladybug.path_for("example"))
    path.parent.mkdir()
    shutil.copy(empty_graph, path)
    _kill(_writer(path))
    _damage(path)
    server = create_server(settings)
    async with server.settings.lifespan(server):
        result = await server.call_tool("search_nodes", {"query": "x"})
        answer = result.structured_content
    assert f"copy {path} and {path}.wal together" in answer["error"]
    assert "truncate the WAL" not in answer["error"]
