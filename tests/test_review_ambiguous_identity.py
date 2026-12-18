"""A UUID-only decision cannot choose between two groups' facts."""

import json

import pytest

from kg_mcp.export import write_snapshot
from kg_mcp.review import apply_review_decisions, create_decision_template


def snapshot(path, groups):
    records = [
        {"kind": "entity_edge", "uuid": "shared", "group_id": group,
         "fact": f"{group} uses DuckDB."}
        for group in groups
    ]
    write_snapshot(path, {"kind": "export", "format_version": 2}, records)
    return path


def test_template_refuses_ambiguous_facts_and_preserves_existing_output(tmp_path):
    source = snapshot(tmp_path / "snapshot.jsonl", ["main", "other"])
    output = tmp_path / "decisions.jsonl"
    output.write_text("existing decisions\n")
    with pytest.raises(ValueError, match=r"ambiguous.*export groups separately"):
        create_decision_template(source, output)
    assert output.read_text() == "existing decisions\n"


def test_promotion_refuses_one_decision_for_two_groups_and_preserves_output(tmp_path):
    source = snapshot(tmp_path / "snapshot.jsonl", ["main", "other"])
    from kg_mcp.restore import read_snapshot
    from kg_mcp.review import _snapshot_digest

    header, records = read_snapshot(source)
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text("\n".join(json.dumps(row) for row in [
        {"kind": "review", "format_version": 1,
         "snapshot_sha256": _snapshot_digest(header, records)},
        {"kind": "decision", "record_kind": "entity_edge", "uuid": "shared",
         "decision": "accept"},
    ]) + "\n")
    output = tmp_path / "approved.jsonl"
    output.write_text("existing approved snapshot\n")
    with pytest.raises(ValueError, match=r"ambiguous.*export groups separately"):
        apply_review_decisions(source, decisions, output)
    assert output.read_text() == "existing approved snapshot\n"


def test_single_group_reviews_keep_their_existing_format(tmp_path):
    source = snapshot(tmp_path / "snapshot.jsonl", ["main"])
    template = create_decision_template(source)
    decisions = tmp_path / "snapshot.jsonl.review.jsonl"
    rows = [json.loads(line) for line in decisions.read_text().splitlines()]
    rows[1]["decision"] = "accept"
    decisions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert template["facts"] == apply_review_decisions(source, decisions)["accepted"] == 1
