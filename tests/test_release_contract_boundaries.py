import itertools
from pathlib import Path

from graphiti_core.utils.maintenance import dedup_helpers as helpers


def test_short_name_documentation_matches_pinned_core():
    names = [
        "".join(n) for n in itertools.product("abcdefghijklmnopqrstuvwxyz0123456789", repeat=2)
    ]
    assert not any(helpers._has_high_entropy(helpers._normalize_name_for_fuzzy(n)) for n in names)
    for filename in ["README.md", "CHANGELOG.md", "docs/reference.md"]:
        text = " ".join(Path(filename).read_text().split())
        assert "two Latin letters (a-z) or digits" in text
        assert "does not change which entities are merged" in text
