import json

import pytest

from kg_mcp.export import write_snapshot
from kg_mcp.review import apply_review_decisions, create_decision_template


def snapshot(tmp_path, filename="source.jsonl"):
    path = tmp_path / filename
    write_snapshot(path, {'kind': 'export', 'format_version': 2},
                   [{'kind': 'entity_edge', 'uuid': 'edge', 'fact': 'Aurora uses DuckDB.'}])
    return path


@pytest.mark.parametrize("filename", ["source.jsonl", r"C:\snapshots\source.jsonl"])
@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
def test_review_template_preserves_snapshot_when_output_aliases_it(tmp_path, alias, filename):
    source = snapshot(tmp_path, filename)
    output = source
    if alias != 'same':
        output = tmp_path / 'alias.jsonl'
        if alias == 'symlink':
            output.symlink_to(source)
        else:
            output.hardlink_to(source)
    before = source.read_bytes()
    with pytest.raises(ValueError, match='output'):
        create_decision_template(source, output)
    assert source.read_bytes() == before


@pytest.mark.parametrize('overwrite', ['snapshot', 'decisions'])
def test_promotion_preserves_both_inputs(tmp_path, overwrite):
    source = snapshot(tmp_path)
    result = create_decision_template(source)
    from pathlib import Path
    decisions = Path(result['output'])
    rows = [json.loads(row) for row in decisions.read_text().splitlines()]
    rows[1]['decision'] = 'accept'
    decisions.write_text(''.join(json.dumps(row) + '\r\n' for row in rows))
    before = {p: p.read_bytes() for p in (source, decisions)}
    with pytest.raises(ValueError, match='output'):
        apply_review_decisions(source, decisions, source if overwrite == 'snapshot' else decisions)
    assert all(p.read_bytes() == content for p, content in before.items())
