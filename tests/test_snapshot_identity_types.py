import json

import pytest

from kg_mcp.restore import read_snapshot


@pytest.mark.parametrize('field,value', [
    ('uuid', None), ('uuid', ''), ('uuid', []), ('uuid', 42),
    ('group_id', []), ('group_id', {}), ('group_id', 42),
])
def test_snapshot_refuses_missing_or_non_text_identities(tmp_path, field, value):
    path = tmp_path / 'snapshot.jsonl'
    row = {'kind': 'entity_node', 'uuid': 'node', 'group_id': 'main', field: value}
    path.write_text(json.dumps({'kind': 'export', 'format_version': 1}) + '\n' +
                    json.dumps(row) + '\n')
    with pytest.raises(ValueError, match=field):
        read_snapshot(path)


def test_legacy_record_without_group_and_empty_embedded_group_are_supported(tmp_path):
    path = tmp_path / 'legacy.jsonl'
    rows = [{'kind': 'export', 'format_version': 1},
            {'kind': 'entity_node', 'uuid': 'one'},
            {'kind': 'entity_node', 'uuid': 'two', 'group_id': ''}]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    assert len(read_snapshot(path)[1]) == 2
