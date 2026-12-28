"""kg-ladybug-setup names the extension it could not install and what to do. No network."""

from __future__ import annotations

import sys

import pytest

from kg_mcp import ladybug as adapter

NOT_OFFERED = (
    'IO exception: HTTP Returns: 404, Failed to download extension: "vector" from '
    "https://extension.ladybugdb.com/v0.19.0/linux_amd64/vector/libvector.lbug_extension."
)
OFFLINE = "IO exception: Could not establish connection"
HOME_404 = "IO exception: Cannot open file /home/404/fts: Permission denied"


@pytest.mark.parametrize(
    ("cause", "advice"),
    [(NOT_OFFERED, "upgrade graphiti-local"), (OFFLINE, "can reach"), (HOME_404, "can reach")],
)
def test_setup_names_the_missing_extension(tmp_path, monkeypatch, capsys, cause, advice):
    import ladybug

    class Connection:
        def __init__(self, database):
            pass

        def execute(self, statement):
            if statement == "INSTALL VECTOR":
                raise RuntimeError(cause)

        def close(self):
            pass

    monkeypatch.setattr(ladybug, "Connection", Connection)
    monkeypatch.setattr(adapter, "engine_version", lambda: "9.9.9")
    target = tmp_path / "graph.ladybug"
    monkeypatch.setattr(sys, "argv", ["kg-ladybug-setup", "--database", str(target), "--apply"])

    with pytest.raises(SystemExit) as stopped:
        adapter.setup_main()

    assert stopped.value.code == 1
    message = capsys.readouterr().err
    assert "extension VECTOR could not be installed for ladybug 9.9.9" in message
    assert advice in message
    assert cause in message
    # the graph is not opened, so an older file keeps its format when the install fails
    assert not target.exists()
