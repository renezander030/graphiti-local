from types import SimpleNamespace

import pytest

from kg_mcp.duplicates import cluster, cluster_facts, normalized_name


@pytest.mark.parametrize("name", ["❤️", "✈️", "☀️", "⚠️", "☎️", "\u0301", "\U000e0100"])
def test_symbols_have_no_duplicate_name(name):
    assert normalized_name(name) == ""


@pytest.mark.parametrize(
    "left,right",
    [
        ("Launch ✈️ plan", "Launch plan"),
        ("Acme ❤️", "Acme"),
        ("Acme ❤️", "Acme ❤"),
        ("Aurora uses DuckDB ❤️", "Aurora uses DuckDB"),
        ("1️⃣", "1"),
    ],
)
def test_symbols_do_not_hide_duplicates(left, right):
    assert normalized_name(left) == normalized_name(right)
    nodes = [
        SimpleNamespace(uuid=str(i), group_id="main", name=n, summary="")
        for i, n in enumerate([left, right])
    ]
    assert cluster(nodes)[0]["count"] == 2
    edges = [
        SimpleNamespace(
            uuid=str(i),
            group_id="main",
            fact=n,
            source_node_uuid="s",
            target_node_uuid="t",
            invalid_at=None,
            expired_at=None,
            created_at=None,
        )
        for i, n in enumerate([left, right])
    ]
    assert cluster_facts(edges)[0]["count"] == 2


@pytest.mark.parametrize(
    "name",
    [
        "München",
        "Tiếng Việt",
        "北京",
        "العَرَبِيَّة",
        "की",
        "한글",
        "Αθήνα",
        "İstanbul",
        "क\u093f\u0902",
    ],
)
def test_letters_and_consecutive_vowel_marks(name):
    import unicodedata

    assert normalized_name(name) == normalized_name(unicodedata.normalize("NFD", name))
    assert normalized_name(name)
    assert normalized_name("क\u093f\u0902") == "क\u093f\u0902"
