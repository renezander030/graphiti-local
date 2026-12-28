"""Cross-process serialization for the embedded graph's single writer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

from kg_mcp.config import Settings


def lock_path(database_path: str | Path) -> Path:
    target = Path(database_path).expanduser().resolve()
    return target.with_name(target.name + ".writer.lock")


def hold_open_lock(database_path: str | Path) -> FileLock | None:
    """Held while a writer has the graph open; the system releases it if the writer dies."""
    lock = FileLock(str(_open_lock_path(database_path)), timeout=5, thread_local=False)
    try:
        lock.acquire()
    except (Timeout, OSError):
        return None
    return lock


def writer_is_open(database_path: str | Path) -> bool:
    """Whether a living process has the graph open for writing.

    Readers ask one at a time, under a lock of their own. Asking takes the writer's lock for
    a moment, so without this a second reader would see the first one and report a writer.
    """
    path = _open_lock_path(database_path)
    if not path.exists():
        return False
    turn = FileLock(str(path.with_name(path.name + ".probe")), timeout=5, thread_local=False)
    try:
        with (
            turn.acquire(poll_interval=0.002),
            FileLock(str(path), timeout=0, thread_local=False),
        ):
            return False
    except Timeout as exc:
        # Not getting a turn says nothing about a writer; only the writer's own lock does.
        return exc.lock_file == str(path)
    except OSError:
        return False


def _open_lock_path(database_path: str | Path) -> Path:
    target = Path(database_path).expanduser().resolve()
    return target.with_name(target.name + ".writer.open")


@contextmanager
def ladybug_path_lock(database_path: str | Path, timeout: float) -> Iterator[None]:
    path = lock_path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(path), timeout=timeout):
            yield
    except Timeout as exc:
        raise RuntimeError(
            f"timed out after {timeout:g}s waiting for the Ladybug writer lock {path}; "
            "another ingest, restore, drain, or setup command is still writing"
        ) from exc


@contextmanager
def graph_writer_lock(settings: Settings) -> Iterator[None]:
    if settings.database.provider != "ladybug":
        yield
        return
    with ladybug_path_lock(
        settings.database.ladybug.path,
        settings.graph.writer_lock_timeout_seconds,
    ):
        yield
