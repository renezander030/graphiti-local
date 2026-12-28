"""LadybugDB adapter: read-only opens for readers, full-text indexes for everyone.

Ladybug accepts one read-write process at a time, plus any number of read-only
processes alongside it. Readers (the MCP server, ``kg ask``, ``kg export``) therefore
open the database read-only, so an ingest or a drain can run while the server is up.

Graphiti's Kuzu driver, which Ladybug rides on, declares its full-text indexes but its
``build_indices_and_constraints`` is a no-op, so nothing ever created them and every
hybrid search failed with a Binder exception. They are created here instead: by
``kg-ladybug-setup --apply`` and by any read-write open. A read-only open cannot create
them and refuses to start without them, naming the command that fixes it.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EXTENSIONS = ("FTS", "VECTOR")
SETUP_HINT = "run kg-ladybug-setup --database PATH --apply"
# Whether the full-text indexes match the data, stored in the graph as the comment of the
# Entity table. READY is written only after a checkpoint, by a setup or a writer that closed
# cleanly. A killed writer leaves WRITING: the engine brings its records back but not their
# index entries (LadybugDB/ladybug#1241, #2027). A graph from an older release has neither;
# its indexes miss non-ASCII words (LadybugDB/ladybug#1092). Raise the number when a new
# engine needs the indexes rebuilt again.
INDEX_READY = "graphiti-local full-text 1 ready"
INDEX_WRITING = "graphiti-local full-text 1 writing"
_INDEX_STATEMENT = re.compile(r"CREATE_FTS_INDEX\('([^']+)',\s*'([^']+)'")


def setup_command(path: str | Path) -> str:
    """The command that prepares or repairs this graph, ready to paste into a shell."""
    return f"kg-ladybug-setup --database {shlex.quote(str(path))} --apply"


def _alias_kuzu() -> Any:
    """Graphiti imports the predecessor package by its old name."""
    import ladybug

    sys.modules.setdefault("kuzu", ladybug)
    return ladybug


def engine_version() -> str:
    """The installed Ladybug engine's version; extensions are installed per version."""
    return str(getattr(_alias_kuzu(), "__version__", "unknown"))


def group_database_path(directory: str | Path, group: str) -> Path:
    """The file that holds one group in the per-group layout.

    The name is the SHA-256 of the group, so no group or user id, however hostile, can
    name a path outside ``directory``: ``../x``, an absolute path, a NUL byte and a
    5000-character id all map to 64 hex characters inside it.
    """
    if not isinstance(group, str) or not group:
        raise ValueError("group must be a non-empty string")
    root = Path(directory).expanduser().resolve()
    digest = hashlib.sha256(group.encode("utf-8", "surrogatepass")).hexdigest()
    target = root / f"{digest}.ladybug"
    if target.parent != root:  # cannot happen with a hex name; kept as a second guard
        raise ValueError(f"group file escapes {root}")
    return target


def extension_status(database: str | Path | None = None) -> dict[str, Any]:
    """Whether the FTS and VECTOR extensions are installed for the running engine.

    Ladybug installs extensions per engine version, so an upgrade of the ``ladybug``
    package leaves them missing until they are installed again. The check loads them
    into a throwaway in-memory database and never touches a graph file. ``fix`` is the
    command that installs them, or ``None`` when nothing is missing.
    """
    ladybug = _alias_kuzu()
    database_handle = ladybug.Database(":memory:")
    connection = ladybug.Connection(database_handle)
    try:
        missing = load_extensions(connection)
    finally:
        connection.close()
        database_handle.close()
    target = str(Path(database).expanduser().resolve()) if database else "PATH"
    return {
        "engine_version": engine_version(),
        "installed": [name for name in EXTENSIONS if name not in missing],
        "missing": missing,
        "ok": not missing,
        "fix": setup_command(target) if missing else None,
    }


def fulltext_indexes() -> list[tuple[str, str, str]]:
    """``(table, index, statement)`` for every full-text index upstream search queries.

    Derived from graphiti's own index list so the two cannot drift apart.
    """
    _alias_kuzu()
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_fulltext_indices

    found = []
    for statement in get_fulltext_indices(GraphProvider.KUZU):
        match = _INDEX_STATEMENT.search(statement)
        if match:
            found.append((match.group(1), match.group(2), statement.strip().rstrip(";")))
    return found


def _rows(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, list):
        return [row for item in result for row in item.rows_as_dict()]
    return list(result.rows_as_dict())


def load_extensions(connection: Any) -> list[str]:
    """Load the search extensions; returns the names that are not installed."""
    missing = []
    for extension in EXTENSIONS:
        try:
            connection.execute(f"LOAD EXTENSION {extension}")
        except Exception:
            missing.append(extension)
    return missing


def install_extension(connection: Any, extension: str) -> None:
    """Install and load one extension, or say which one failed, for which engine, and why."""
    try:
        connection.execute(f"INSTALL {extension}")
        connection.execute(f"LOAD EXTENSION {extension}")
    except Exception as exc:
        if str(exc).startswith(_NOT_DOWNLOADABLE):
            advice = (
                "this extension is not offered for download for this ladybug version and "
                "platform; upgrade graphiti-local to a release that uses a newer ladybug, "
                "then run this command again"
            )
        else:
            advice = (
                "check that this machine can reach https://extension.ladybugdb.com and can "
                "write to the home directory, then run this command again"
            )
        raise RuntimeError(
            f"Ladybug extension {extension} could not be installed for ladybug "
            f"{engine_version()}: {advice}. Cause: {exc}"
        ) from exc


def present_indexes(connection: Any) -> set[tuple[str, str]]:
    rows = _rows(connection.execute("CALL SHOW_INDEXES() RETURN *"))
    return {(row["table_name"], row["index_name"]) for row in rows}


def missing_indexes(connection: Any) -> list[str]:
    present = present_indexes(connection)
    return [index for table, index, _ in fulltext_indexes() if (table, index) not in present]


def ensure_indexes(connection: Any) -> list[str]:
    """Create every full-text index that does not exist yet; returns the names created."""
    present = present_indexes(connection)
    created = []
    for table, index, statement in fulltext_indexes():
        if (table, index) in present:
            continue
        connection.execute(statement)
        created.append(index)
    return created


def index_state(connection: Any) -> str | None:
    for row in _rows(connection.execute("CALL SHOW_TABLES() RETURN *")):
        if row["name"] == "Entity":
            return row["comment"] or None
    return None


def _set_index_state(connection: Any, state: str) -> None:
    connection.execute(f"COMMENT ON TABLE Entity IS '{state}'")


def mark_indexes_ready(connection: Any) -> None:
    # The checkpoint comes first: a kill in between must leave the graph marked as writing.
    connection.execute("CHECKPOINT")
    _set_index_state(connection, INDEX_READY)
    connection.execute("CHECKPOINT")


def prepare_indexes(connection: Any) -> tuple[list[str], list[str]]:
    """Create missing full-text indexes, and rebuild all of them unless marked ready.

    Returns the names created and the names rebuilt. The mark is not set here, so an
    interrupted rebuild starts again on the next setup or write open.
    """
    if index_state(connection) == INDEX_READY:
        return ensure_indexes(connection), []
    present = present_indexes(connection)
    rebuilt = []
    for table, index, _ in fulltext_indexes():
        if (table, index) in present:
            connection.execute(f"CALL DROP_FTS_INDEX('{table}', '{index}')")
            rebuilt.append(index)
    created = ensure_indexes(connection)
    return [index for index in created if index not in rebuilt], rebuilt


def index_problem(connection: Any, path: str) -> str | None:
    """Why searches on this graph would miss facts, or ``None`` when they would not."""
    state = index_state(connection)
    if state == INDEX_READY:
        return None
    fix = f"run {setup_command(path)} to rebuild its search indexes"
    if state == INDEX_WRITING:
        return (
            f"a writer stopped without closing the ladybug database {path}, so searches would "
            f"miss facts; {fix}"
        )
    return (
        f"the ladybug database {path} was written by an older version, so searches would "
        f"miss facts; {fix}"
    )


# How the engine (0.24) begins its messages. A path only ever comes after these words, so no
# folder or file name can be taken for one of them. An error that is not listed is unknown.
_NOT_FOUND = "Cannot create an empty database under READ ONLY mode."
_EXTENSION = "IO exception: Failed to load library: "
_LOCKED = "IO exception: Could not set lock on file : "
_PENDING = (
    "Runtime exception: Cannot open database in read-only mode while checkpoint recovery is pending"
)
_NOT_REPLAYED = "Runtime exception: Cannot replay WAL "
_DAMAGED = re.compile(
    r"\.wal: (?:the record at byte \d+|the WAL header) "
    r"is damaged and intact records follow it, so it is not a torn tail"
)
# The engine also fails this way on some logs, among them logs of killed 0.19 writers.
_NO_MEMORY = "std::bad_alloc"
# Messages that end in advice nobody can undo: cut the log, delete it, or create the graph
# anew. Each is the engine's beginning, the graph's path, and the engine's words after it, in
# which the advice stands between the two groups.
_NO_HEADER = re.compile(
    r"( but no valid database header\. The database is corrupted), please recreate it(\.)"
)
_WITH_ADVICE = (
    (
        _NOT_REPLAYED,
        re.compile(
            r"(\.wal(?:\.checkpoint)?: .*?) To open the database without the transactions from "
            r"that point on, truncate the WAL to \d+ bytes\.(.*)",
            re.S,
        ),
    ),
    (
        "Runtime exception: Database ID for temporary file '",
        re.compile(
            r"((?:\.[a-z]+)+' does not match the current database\..*?) If it is safe to do so, "
            r"please delete this file and restart the database\.()"
        ),
    ),
    ("Runtime exception: Found a shadow file for database ", _NO_HEADER),
    ("Runtime exception: Found checkpoint recovery artifacts for database ", _NO_HEADER),
)
_NOT_DOWNLOADABLE = "IO exception: HTTP Returns: 404,"


def graph_file(path: str | Path) -> str:
    """The graph file behind ``path``. The engine keeps the log beside the name it is given.

    Opened through a link, a graph would come up without the records in its log, so the link
    is followed first. A log that already lies beside a link is named, never passed over.
    """
    if str(path) == ":memory:":
        return ":memory:"
    given = os.path.abspath(os.path.expanduser(path))
    real = os.path.realpath(given)
    stray = Path(f"{given}.wal")
    if os.path.realpath(stray) != f"{real}.wal" and stray.exists() and stray.stat().st_size:
        raise RuntimeError(
            f"{given} is a link to {real}, but records are waiting in the log {stray} beside "
            f"the link. Stop every program that uses this graph and copy {real} and every "
            f"file named {real}.* or {given}.* to another folder. If there is no {real}.wal, "
            f"move the log there, then run {setup_command(real)}"
        )
    return real


def _without_advice(message: str, path: str) -> str:
    """The engine's message without its irreversible advice; any other text as it is.

    Only what stands after the graph's path is looked at, so the path decides nothing.
    """
    for beginning, words in _WITH_ADVICE:
        if message.startswith(beginning + path):
            found = words.fullmatch(message, len(beginning + path))
            if found:
                return beginning + path + found[1] + found[2]
    return message


def _explain(exc: Exception, path: str) -> str | None:
    """What a failed open means and what to do, or ``None`` when the engine's words stand."""
    from kg_mcp.write_lock import writer_is_open, writer_may_be_open

    message = _without_advice(str(exc), path)
    setup = f"run {setup_command(path)}"
    if message.startswith(_NOT_FOUND):
        return f"ladybug database not found at {path}; {SETUP_HINT}"
    if message.startswith(_EXTENSION):
        return (
            f"the log of {path} needs Ladybug extensions that are not installed; {setup}. "
            f"Cause: {message}"
        )
    if message.startswith(_LOCKED):
        return (
            f"another process holds {path} open for writing (an ingest, a drain or a "
            "server older than 0.3.0); wait for it to finish"
        )
    if message.startswith(_PENDING):
        if writer_is_open(path):
            return f"a writer is saving the ladybug database {path}; try again in a moment"
        return (
            f"a writer stopped while it was saving the ladybug database {path}; "
            f"{setup} to finish that"
        )
    no_memory = isinstance(exc, MemoryError) or message == _NO_MEMORY
    log = Path(f"{path}.wal")
    known = _NOT_REPLAYED + path
    damaged = message.startswith(known) and _DAMAGED.match(message, len(known))
    if not (damaged or (no_memory and log.exists() and log.stat().st_size)):
        return None if message == str(exc) else message
    cause = f"Cause: {message or type(exc).__name__}"
    if writer_may_be_open(path):
        return (
            f"the graph {path} does not open now, and a program may have it open for writing. "
            "Wait until that program has finished, or stop it, then try again. Leave the files "
            f"as they are. {cause}"
        )
    first = "If this machine is short of memory, free some and try again. " if no_memory else ""
    return (
        f"the write-ahead log {log} cannot be read, so the graph does not open. A writer was "
        f"stopped before it closed the graph. {first}To open the graph without that log: stop "
        f"every program that uses the graph, copy {path} and {log} together to another "
        f"folder, rename the log to {log}.broken, then {setup}. The graph then opens as of its "
        "last checkpoint; ingest what was written after that again with --no-resume. To undo "
        f"this, stop every program again and put both copies back, which also drops what was "
        f"written since. {cause}"
    )


def _open_file(path: str, *, read_only: bool) -> Any:
    """Open the graph file; a failure the engine describes clearly also names the way out."""
    ladybug = _alias_kuzu()
    try:
        return ladybug.Database(path, read_only=read_only)
    except Exception as exc:
        explained = _explain(exc, path)
        if explained is None:
            raise
        if _without_advice(str(exc), path) != str(exc):
            # A traceback would show the advice; the full text is still in ``__context__``.
            raise RuntimeError(explained) from None
        raise RuntimeError(explained) from exc


def open_database(path: str, *, read_only: bool) -> tuple[Any, Any]:
    """Open the file and load the extensions; the messages name the fix, not the symptom."""
    ladybug = _alias_kuzu()
    path = graph_file(path)
    database = _open_file(path, read_only=read_only)
    connection = ladybug.Connection(database)
    missing = load_extensions(connection)
    if missing:
        raise RuntimeError(
            f"Ladybug extension(s) not installed: {', '.join(missing)}; {SETUP_HINT}"
        )
    return database, connection


def signature(path: str) -> tuple[Any, ...]:
    """What a read-only handle saw at open time: the file and its write-ahead log."""
    parts: list[Any] = []
    for candidate in (path, f"{path}.wal"):
        try:
            stat = os.stat(candidate)
        except FileNotFoundError:
            parts.append(None)
        else:
            parts.append((stat.st_mtime_ns, stat.st_size))
    return tuple(parts)


def inspect_database(path: str) -> dict[str, Any]:
    """Read-only look at a database for ``kg doctor``: extensions and indexes."""
    ladybug = _alias_kuzu()
    from kg_mcp.write_lock import writer_is_open

    path = graph_file(path)
    database = _open_file(path, read_only=True)
    connection = ladybug.Connection(database)
    try:
        report: dict[str, Any] = {
            "missing_extensions": load_extensions(connection),
            "missing_indexes": [],
            "index_problem": None,
        }
        if not report["missing_extensions"]:
            report["missing_indexes"] = missing_indexes(connection)
            if not (index_state(connection) == INDEX_WRITING and writer_is_open(path)):
                report["index_problem"] = index_problem(connection, path)
        return report
    finally:
        connection.close()
        database.close()


def build_ladybug_driver(path: str, *, read_only: bool = False):
    ladybug = _alias_kuzu()
    from graphiti_core.driver.kuzu_driver import KuzuDriver

    from kg_mcp.write_lock import hold_open_lock, writer_is_open

    class LadybugDriver(KuzuDriver):
        def __init__(self, database_path: str, *, read_only: bool):
            self.path = graph_file(database_path)
            self.read_only = read_only
            self.open_lock = None
            self.beside_writer = False
            self.closed = False
            # KuzuDriver.__init__ wires the driver's operation objects, but it also opens
            # the path read-write and runs schema DDL, which a read-only open refuses. Wire
            # the operations against a throwaway in-memory database, then attach the file.
            super().__init__(db=":memory:")
            self.client.close()
            self._attach()

        def _attach(self) -> None:
            # A second look, because a writer may close cleanly between opening the file
            # and asking whether that writer still lives.
            for last_look in (False, True):
                # Before the open, so a commit made meanwhile counts as a change.
                seen = signature(self.path)
                database, connection = open_database(self.path, read_only=self.read_only)
                try:
                    problem = self._prepare(database, connection)
                    if problem and last_look:
                        raise RuntimeError(problem)
                except BaseException:
                    connection.close()
                    database.close()
                    if self.open_lock is not None:
                        self.open_lock.release()
                    raise
                connection.close()
                if not problem:
                    break
                database.close()
            client = ladybug.AsyncConnection(database, max_concurrent_queries=1)
            self.db, self.client, self.opened = database, client, seen

        def _prepare(self, database: Any, connection: Any) -> str | None:
            """Ready a writer's graph, or say why a reader's searches would miss facts."""
            if not self.read_only:
                self.db = database
                self.setup_schema()
                prepare_indexes(connection)
                self.open_lock = hold_open_lock(self.path)
                _set_index_state(connection, INDEX_WRITING)
                return None
            missing = missing_indexes(connection)
            if missing:
                raise RuntimeError(
                    f"ladybug database {self.path} has no full-text index for "
                    f"{', '.join(missing)}; {SETUP_HINT}"
                )
            writing = index_state(connection) == INDEX_WRITING
            self.beside_writer = writing and writer_is_open(self.path)
            return None if self.beside_writer else index_problem(connection, self.path)

        def reopen_if_changed(self) -> bool:
            """Pick up commits made by another process since this handle was opened.

            A read-only handle sees the database as it was when it was opened; a drain
            that lands facts is invisible to a running server until the file is reopened.
            The previous handle is not closed explicitly: a query still awaiting on it
            keeps it alive, and it is released when that query finishes.
            """
            if not self.read_only:
                return False
            current = signature(self.path)
            # A killed writer changes nothing in the file, so its end is looked for as well.
            writer_ended = self.beside_writer and not writer_is_open(self.path)
            if current == self.opened and not writer_ended:
                return False
            # Until an attach succeeds, every call tries again: the old handle would answer
            # without the records that made this one necessary.
            self.opened = None
            self._attach()
            return True

        def clone(self, database: str | None = None, **kwargs: Any):
            del database, kwargs
            return self

        async def execute_query(self, cypher_query_: str, **kwargs: Any):
            kwargs.pop("database_", None)
            kwargs.pop("routing_", None)
            results = await self.client.execute(cypher_query_, parameters=kwargs)
            if not results:
                return [], None, None
            return _rows(results), None, None

        async def close(self) -> None:
            # Release the file promptly: a writer waiting on the lock should not have to
            # wait for garbage collection.
            closing, self.closed = not self.closed, True
            if closing and not self.read_only:
                try:
                    connection = ladybug.Connection(self.db)
                    try:
                        mark_indexes_ready(connection)
                    finally:
                        connection.close()
                except Exception as exc:
                    # Still marked as writing, so the next open rebuilds or names setup.
                    logger.warning("could not mark %s as cleanly closed: %s", self.path, exc)
            for handle in (self.client, self.db):
                try:
                    handle.close()
                except Exception:
                    continue
            if self.open_lock is not None:
                self.open_lock.release()

    return LadybugDriver(path, read_only=read_only)


def setup_main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a LadybugDB graph: search extensions, schema and full-text indexes"
    )
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--lock-timeout", type=float, default=30.0)
    args = parser.parse_args()
    target = args.database.expanduser().absolute()
    if not args.apply:
        print(
            "would install the FTS and VECTOR extensions, create the schema and the "
            f"full-text indexes for {target}"
        )
        print("dry run only; add --apply in a trusted network-enabled environment")
        return

    try:
        setup_database(target, lock_timeout=args.lock_timeout)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")


def setup_database(
    target: Path,
    *,
    quiet: bool = False,
    lock_timeout: float = 30.0,
) -> list[str]:
    """Install the search extensions, create the schema and the full-text indexes.

    Split out of :func:`setup_main` so callers that already know the path, such as the
    shipped demo, can prepare a database without going through argv.
    """

    def say(message: str) -> None:
        if not quiet:
            print(message)

    ladybug = _alias_kuzu()
    from graphiti_core.driver.kuzu_driver import SCHEMA_QUERIES

    from kg_mcp.write_lock import ladybug_path_lock

    target = Path(graph_file(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    with ladybug_path_lock(target, lock_timeout):
        # Install before the graph is opened. A write-ahead log left by an older engine asks
        # for the extensions while the file opens, and a failed install must not leave the
        # file changed to the new engine's format.
        scratch = ladybug.Database(":memory:")
        installer = ladybug.Connection(scratch)
        try:
            for extension in EXTENSIONS:
                install_extension(installer, extension)
        finally:
            installer.close()
            scratch.close()
        database = _open_file(str(target), read_only=False)
        connection = ladybug.Connection(database)
        try:
            for extension in EXTENSIONS:
                connection.execute(f"LOAD EXTENSION {extension}")
                say(f"{extension}: installed and loaded")
            connection.execute(SCHEMA_QUERIES)
            created, rebuilt = prepare_indexes(connection)
            mark_indexes_ready(connection)
            say("schema: ready")
            if rebuilt:
                say(f"full-text indexes rebuilt: {', '.join(rebuilt)}")
            say(f"full-text indexes created: {', '.join(created) or 'none (already present)'}")
        finally:
            connection.close()
            database.close()
    return created
