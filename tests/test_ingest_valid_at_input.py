import json

import pytest

from kg_mcp.config import Settings
from kg_mcp.ingest import ingest_records, read_input


@pytest.mark.parametrize('value', [[], {}, 42, True, '', 'not-a-date', '2026-99-99'])
@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_input_refuses_invalid_reference_time(tmp_path, value, suffix):
    path = tmp_path / ('source.' + suffix)
    path.write_text(json.dumps({'name': 'Aurora', 'body': 'Uses DuckDB.', 'valid_at': value}))
    with pytest.raises((ValueError, SystemExit), match='valid_at'):
        read_input(path)


async def test_dry_run_checks_reference_time_before_backend_access(tmp_path, monkeypatch):
    monkeypatch.setenv('KG_WORKSPACE_DIR', str(tmp_path))
    with pytest.raises(ValueError, match='valid_at'):
        await ingest_records([{'name': 'Aurora', 'body': 'Uses DuckDB.', 'valid_at': []}],
                             apply=False, settings=Settings())


@pytest.mark.parametrize('value', [None, '2026-01-02', '2026-01-02T03:04:05Z'])
def test_valid_reference_time_keeps_existing_record_keys(tmp_path, value):
    path = tmp_path / 'source.json'
    path.write_text(json.dumps({'name': 'Aurora', 'body': 'Uses DuckDB.', 'valid_at': value}))
    assert read_input(path)[0]['valid_at'] == value
