from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kg_mcp.config import Settings


@pytest.mark.parametrize("groups", [["c", "a"], ["a", "c"]])
@pytest.mark.parametrize("leak", [False, True])
async def test_verification_compares_group_and_uuid(monkeypatch, groups, leak):
    import kg_mcp.config as config
    import kg_mcp.queries as queries
    import kg_mcp.runtime as runtime
    from kg_mcp.verify import check_retrieval

    settings = Settings.model_validate({"graph": {"groups": groups}})
    ended = SimpleNamespace(
        uuid="ae2",
        group_id="a",
        fact="Aurora uses DuckDB",
        invalid_at=datetime.now(UTC) - timedelta(days=1),
        expired_at=None,
    )
    current = SimpleNamespace(
        uuid="ae2", group_id="c", fact=ended.fact, invalid_at=None, expired_at=None
    )
    monkeypatch.setattr(config, "load_config", lambda: settings)
    monkeypatch.setattr(
        runtime, "build_graphiti", lambda *a, **k: SimpleNamespace(close=AsyncMock())
    )
    monkeypatch.setattr(queries, "collect", AsyncMock(return_value=[ended, current]))
    monkeypatch.setattr(
        queries, "search_facts", AsyncMock(return_value=([(ended if leak else current, 1)], {}))
    )
    result = await check_retrieval("Aurora")
    check = next(c for c in result if c["check"] == "invalidation")
    assert check["status"] == ("fail" if leak else "ok")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("states", [(False, True), (True, True), (False, False)])
async def test_ranking_prefers_current_copy_without_extra_queries(monkeypatch, reverse, states):
    from kg_mcp import group_ranking as ranking
    from kg_mcp.retrieval import current_edges

    now = datetime.now(UTC)
    copies = [
        SimpleNamespace(
            uuid="shared", group_id=g, invalid_at=None if current else now - timedelta(days=1)
        )
        for g, current in zip(["a", "c"], states, strict=True)
    ]
    if reverse:
        copies.reverse()
    fused = AsyncMock(return_value={})
    monkeypatch.setattr(ranking, "_fused_scores", fused)
    found = await ranking._ranked_kind(
        ranking.KINDS["edges"], None, copies, [1, 1], [], "Aurora", None, None, 1
    )
    current, suppressed = current_edges([item for item, _ in found], include_invalidated=False)
    assert len(current) == int(any(states))
    assert suppressed == int(not any(states))
    if states == (True, True):
        assert found[0][0] is copies[0]
    fused.assert_not_called()
