import hashlib

from kg_mcp.ingest import record_key


def test_record_key_distinguishes_delimiters_inside_fields():
    first = {"name": "a\x1fb", "body": "c"}
    second = {"name": "a", "body": "b\x1fc"}
    assert record_key(first, "main") != record_key(second, "main")


def test_record_key_preserves_existing_normal_resume_keys():
    expected = hashlib.sha256(b"main\x1fname\x1fbody\x1f").hexdigest()[:32]
    assert record_key({"name": "name", "body": "body"}, "main") == expected
