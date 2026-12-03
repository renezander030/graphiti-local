import json

import pytest

from kg_mcp.ingest import read_input


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("field", ["name", "body"])
@pytest.mark.parametrize("value", [None, [], {}, 123, True])
def test_ingestion_refuses_non_text_fields(tmp_path, suffix, field, value):
    path = tmp_path / f"input.{suffix}"
    record = {"name": "Example", "body": "Fact", field: value}
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises((ValueError, SystemExit), match=field):
        read_input(path)
