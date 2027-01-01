"""Typed, auditable decisions over a staged extraction snapshot."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kg_mcp.export import _atomic_snapshot, json_rows, write_snapshot
from kg_mcp.restore import read_snapshot

REVIEW_FORMAT_VERSION = 1
DECISIONS = {"accept", "refuse", "contested", "review"}


def _snapshot_digest(header: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """Bind legacy snapshots to their content as well as checksummed snapshots."""
    if header.get("sha256") and header.get("format_version") != 1:
        return header["sha256"]
    import json

    canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def default_decisions_path(snapshot: Path) -> Path:
    return snapshot.with_suffix(snapshot.suffix + ".review.jsonl")


def default_approved_path(snapshot: Path) -> Path:
    return snapshot.with_suffix(snapshot.suffix + ".approved.jsonl")


def _review_edges(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format-1 decisions name a UUID, so two groups cannot share that identity."""
    edges = [record for record in records if record["kind"] == "entity_edge"]
    seen: set[str] = set()
    for edge in edges:
        uuid = edge["uuid"]
        if uuid in seen:
            raise ValueError(
                f"ambiguous fact edge UUID {uuid!r} across groups; export groups separately "
                "before reviewing"
            )
        seen.add(uuid)
    return edges


def _separate_output(destination: Path, *inputs: Path, kind: str = "review") -> None:
    """Refuse output aliases before an atomic replacement can overwrite an input."""
    destination = destination.expanduser()
    for source in inputs:
        source = source.expanduser()
        if destination.resolve() == source.resolve() or (
            destination.exists() and source.exists() and destination.samefile(source)
        ):
            raise ValueError(f"{kind} output must be a different file from every input")


def create_decision_template(snapshot: Path, output: Path | None = None) -> dict[str, Any]:
    """Write one explicit decision row for every extracted fact edge."""
    snapshot = snapshot.expanduser()
    header, records = read_snapshot(snapshot)
    destination = (output or default_decisions_path(snapshot)).expanduser()
    _separate_output(destination, snapshot)
    edges = _review_edges(records)
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"review output already exists: {destination}; choose a new output file")
    review_header = {
        "kind": "review",
        "format_version": REVIEW_FORMAT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "snapshot_sha256": _snapshot_digest(header, records),
        "snapshot_record_count": len(records),
        "decision_scope": "entity_edge",
        "instructions": "change each decision from review to accept, refuse, or contested",
    }
    decision_rows = [
        {
            "kind": "decision",
            "record_kind": "entity_edge",
            "uuid": edge["uuid"],
            "fact": edge.get("fact", ""),
            "decision": "review",
            "reason": "",
        }
        for edge in edges
    ]
    _atomic_snapshot(destination, review_header, decision_rows)
    return {
        "output": str(destination),
        "facts": len(edges),
        "snapshot_sha256": _snapshot_digest(header, records),
    }


def _read_decisions(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for line_number, _, item in json_rows(path):
        if header is None:
            if item.get("kind") != "review":
                raise ValueError(f"{path}: not a review decision file")
            if item.get("format_version") != REVIEW_FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported review format {item.get('format_version')}")
            header = item
            continue
        if item.get("kind") != "decision":
            raise ValueError(f"{path}:{line_number}: expected a decision row")
        if item.get("record_kind") != "entity_edge":
            raise ValueError(f"{path}:{line_number}: decisions are scoped to entity_edge")
        if not isinstance(item.get("decision"), str) or item["decision"] not in DECISIONS:
            raise ValueError(f"{path}:{line_number}: invalid decision {item.get('decision')!r}")
        if item.get("decision") == "refuse" and not str(item.get("reason") or "").strip():
            raise ValueError(f"{path}:{line_number}: refused facts require a reason")
        rows.append(item)
    if header is None:
        raise ValueError(f"{path}: empty review decision file")
    return header, rows


def apply_review_decisions(
    snapshot: Path,
    decisions: Path,
    output: Path | None = None,
) -> dict[str, Any]:
    """Create a checksum-valid promotion snapshot containing accepted fact edges only."""
    snapshot, decisions = snapshot.expanduser(), decisions.expanduser()
    destination = (output or default_approved_path(snapshot)).expanduser()
    _separate_output(destination, snapshot, decisions, kind="restore promotion")
    snapshot_header, records = read_snapshot(snapshot)
    edges = _review_edges(records)
    review_header, rows = _read_decisions(decisions)
    if review_header.get("snapshot_sha256") != _snapshot_digest(snapshot_header, records):
        raise ValueError(
            f"{decisions}: decisions target snapshot {review_header.get('snapshot_sha256')}, "
            f"not {snapshot_header.get('sha256')}"
        )

    expected = {record["uuid"] for record in edges}
    by_uuid: dict[str, dict[str, Any]] = {}
    for row in rows:
        uuid = str(row.get("uuid") or "")
        if uuid in by_uuid:
            raise ValueError(f"{decisions}: duplicate decision for {uuid}")
        if uuid not in expected:
            raise ValueError(f"{decisions}: decision references unknown fact edge {uuid}")
        by_uuid[uuid] = row
    missing = sorted(expected - set(by_uuid))
    if missing:
        raise ValueError(f"{decisions}: no decision for fact edge {missing[0]}")

    unresolved = [row for row in rows if row["decision"] in {"review", "contested"}]
    if unresolved:
        first = unresolved[0]
        raise ValueError(
            f"{decisions}: {len(unresolved)} fact decision(s) are unresolved; "
            f"first is {first['uuid']} ({first['decision']})"
        )

    refused = {uuid for uuid, row in by_uuid.items() if row["decision"] == "refuse"}
    selected: list[dict[str, Any]] = []
    for original in records:
        record = dict(original)
        if record.get("kind") == "entity_edge" and record.get("uuid") in refused:
            continue
        if record.get("kind") == "episodic_node" and isinstance(
            record.get("entity_edges"), list
        ):
            record["entity_edges"] = [
                uuid for uuid in record["entity_edges"] if uuid not in refused
            ]
        selected.append(record)

    decisions_digest = hashlib.sha256(decisions.read_bytes()).hexdigest()
    promotion_header = dict(snapshot_header)
    promotion_header.update(
        created_at=datetime.now(UTC).isoformat(),
        review={
            "source_sha256": snapshot_header.get("sha256"),
            "decisions_sha256": decisions_digest,
            "accepted": len(expected) - len(refused),
            "refused": len(refused),
        },
    )
    digest = write_snapshot(destination, promotion_header, selected)
    return {
        "output": str(destination),
        "source_sha256": snapshot_header.get("sha256"),
        "sha256": digest,
        "decisions_sha256": decisions_digest,
        "accepted": len(expected) - len(refused),
        "refused": len(refused),
        "record_count": len(selected),
    }
