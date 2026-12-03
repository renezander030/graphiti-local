from kg_mcp.config import Settings
from kg_mcp.doctor import check_workspace


def test_workspace_check_preserves_existing_probe_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KG_WORKSPACE_DIR", str(tmp_path))
    existing = tmp_path / ".doctor-write-probe"
    existing.write_text("user content")
    assert check_workspace(Settings())["status"] == "ok"
    assert existing.read_text() == "user content"
    assert list(tmp_path.iterdir()) == [existing]
