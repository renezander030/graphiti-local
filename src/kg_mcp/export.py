"""Portable JSONL snapshot of a graph.

The snapshot is backend-independent: it is written from the graphiti models rather than
from backend rows, so a graph captured on FalkorDB can be replayed into Neo4j or Ladybug.
Embeddings are omitted — they are derived from the text and re-created on import, and a
vector written back under a different embedding model would be silently wrong.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT_VERSION = 2
EMBEDDING_FIELDS = {"name_embedding", "fact_embedding"}


def _serialize(record: Any, kind: str) -> dict[str, Any]:
    payload = record.model_dump(mode="json", exclude=EMBEDDING_FIELDS)
    payload["kind"] = kind
    return payload


def default_output() -> Path:
    from kg_mcp.workspace import workspace_dir

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return workspace_dir() / f"export-{stamp}.jsonl"


def record_models() -> dict[str, Any]:
    """The graphiti model behind each snapshot record kind, in snapshot order."""
    from graphiti_core.edges import EntityEdge, EpisodicEdge
    from graphiti_core.nodes import EntityNode, EpisodicNode

    return {
        "entity_node": EntityNode,
        "episodic_node": EpisodicNode,
        "entity_edge": EntityEdge,
        "episodic_edge": EpisodicEdge,
    }


async def _collect(driver: Any, groups: list[str]) -> list[dict[str, Any]]:
    from graphiti_core.errors import GroupsEdgesNotFoundError

    collected: list[dict[str, Any]] = []
    for kind, model in record_models().items():
        try:
            records = await model.get_by_group_ids(driver, groups)
        except GroupsEdgesNotFoundError:
            # graphiti reports "no edges in these groups" as an error; it is an empty
            # result, not a partial collection.
            records = []
        except Exception as exc:
            raise RuntimeError(f"snapshot export could not collect {kind}: {exc}") from exc
        collected.extend(_serialize(record, kind) for record in records or [])
    return collected


def _json_line(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _atomic_snapshot(
    destination: Path, header: dict[str, Any], records: list[dict[str, Any]]
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(_json_line(header))
            for record in records:
                handle.write(_json_line(record))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_snapshot(destination: Path, header: dict[str, Any], records: list[dict]) -> str:
    """Write a checksummed snapshot: the header gains record_count and sha256."""
    digest = hashlib.sha256(b"".join(_json_line(record) for record in records)).hexdigest()
    header.update(record_count=len(records), sha256=digest)
    _atomic_snapshot(destination, header, records)
    return digest


def json_rows(path: Path) -> Iterator[tuple[int, str, dict[str, Any]]]:
    """Each non-blank line of a JSONL file: its number, its text and its object."""
    for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number}: each line must be an object")
        yield line_number, line, item


def _database_spellings(path: Path) -> set[Path]:
    """Every path in a symlink chain, including links in parent directories."""
    resolved = path.resolve()  # Refuse a cycle before walking the spellings.
    spellings = {resolved}
    current = path.absolute()
    while current not in spellings:
        spellings.add(current)
        for component in (*reversed(current.parents), current):
            if component.is_symlink():
                target = component.readlink()
                if not target.is_absolute():
                    target = component.parent / target
                current = Path(os.path.abspath(target / current.relative_to(component)))
                break
        else:
            break
    return spellings


def source_files(settings: Any) -> list[Path]:
    """Local inputs that a snapshot must preserve."""
    from kg_mcp.config import config_path, database_paths
    from kg_mcp.fingerprint import FILE
    from kg_mcp.workspace import workspace_dir

    sources = list(settings._source_paths) or [config_path()]
    metadata = workspace_dir(settings) / FILE
    sources.extend([metadata, metadata.with_name(metadata.name + ".tmp")])
    # StorageUtils and StorageConstants in the pinned engine define these sidecars.
    suffixes = (
        "",
        ".wal",
        ".wal.checkpoint",
        ".shadow",
        ".tmp",
        ".pinned.tmp",
        ".checkpoint.intent.lock",
        ".checkpoint.apply.lock",
        ".writer.lock",
        ".writer.open",
        ".writer.open.probe",
        ".embedder.json",
        ".embedder.json.lock",
        ".embedder.json.tmp",
    )
    paths = dict.fromkeys([*settings._database_paths, *database_paths(settings)])
    for path in paths:
        for spelling in _database_spellings(path):
            sources.extend(Path(f"{spelling}{suffix}") for suffix in suffixes)
    return sources


async def export_graph(
    graph: Any,
    settings: Any,
    groups: list[str],
    *,
    output: str | None = None,
) -> dict[str, Any]:
    provider = settings.database.provider
    destination = Path(output).expanduser() if output else default_output()

    from kg_mcp.queries import collect
    from kg_mcp.review import _separate_output

    _separate_output(destination, *source_files(settings), kind="export")
    records = await collect(graph, settings, groups, _collect)

    header = {
        "kind": "export",
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "provider": provider,
        "groups": groups,
        "embeddings": "omitted; derived from the text under the embedder in use",
    }
    digest = write_snapshot(destination, header, records)

    counts: dict[str, int] = {}
    for record in records:
        counts[record["kind"]] = counts.get(record["kind"], 0) + 1
    return {
        "output": str(destination),
        "groups": groups,
        "provider": provider,
        "nodes": counts.get("entity_node", 0) + counts.get("episodic_node", 0),
        "edges": counts.get("entity_edge", 0) + counts.get("episodic_edge", 0),
        "by_kind": counts,
        "format_version": FORMAT_VERSION,
        "sha256": digest,
        "record_count": len(records),
    }
