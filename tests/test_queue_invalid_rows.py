import json

import pytest

from kg_mcp import workspace


@pytest.mark.parametrize('invalid', [[], None, 'text', 42, False])
def test_approval_refuses_non_object_rows_without_rewriting_queue(tmp_path, monkeypatch, invalid):
    monkeypatch.setenv('KG_WORKSPACE_DIR', str(tmp_path))
    path = tmp_path / 'pending.jsonl'
    content = (json.dumps({'id': 'one', 'status': 'pending', 'text': 'Aurora uses DuckDB.'}) +
               '\r\n' + json.dumps(invalid) + '\r\n').encode()
    path.write_bytes(content)
    with pytest.raises(RuntimeError, match='object'):
        workspace._human_set_status({'one'}, 'approved')
    assert path.read_bytes() == content
    assert not (tmp_path / 'archive.jsonl').exists()
