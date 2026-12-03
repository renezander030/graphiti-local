import json

import pytest

from kg_mcp.review import apply_review_decisions, create_decision_template


@pytest.mark.parametrize("changed", [True, False])
def test_legacy_snapshot_review_is_bound_to_actual_content(tmp_path, changed):
    source = tmp_path / "snapshot.jsonl"
    header = {"kind": "export", "format_version": 1}
    edge = {"kind": "entity_edge", "uuid": "edge", "fact": "approved fact"}
    source.write_text(json.dumps(header) + "\n" + json.dumps(edge) + "\n")
    decisions = create_decision_template(source)
    path = tmp_path / "snapshot.jsonl.review.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["decision"] = "accept"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if changed:
        edge["fact"] = "different fact"
    source.write_text(json.dumps(header) + "\n" + json.dumps(edge) + "\n")
    if changed:
        with pytest.raises(ValueError, match="snapshot"):
            apply_review_decisions(source, path)
    else:
        assert apply_review_decisions(source, path)["accepted"] == 1
    assert decisions["facts"] == 1
