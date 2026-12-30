"""A search over several FalkorDB groups gives the best match first.

graphiti-core searches each FalkorDB group on its own and joins the results
(https://github.com/getzep/graphiti/issues/2014). The scores it returns are positions inside
one group: the best hit of every group scores the same, however well it matches.

The numbers below are what FalkorDB 6.4.1 and graphiti-core 0.30.2 answered for the query
"orchid pump calibration". Group ``big`` holds 61 facts, one of them with one of the three
words; group ``small`` holds two facts, both with all three. Group ``huge`` holds 150,000
facts with all nine words of ``LONG_QUERY``: reading them all takes longer than the second
FalkorDB gives a query by default. The real graphiti-core decorator runs here; only the
server is replaced by its recorded answers.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from graphiti_core.decorators import handle_multiple_group_ids
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb.fulltext import build_falkor_fulltext_query
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_config import SearchConfig, SearchResults

from kg_mcp import queries
from kg_mcp.config import Settings
from kg_mcp.reranker import PassthroughReranker
from kg_mcp.retrieval import keyword_edge_search_config

NOW = datetime(2026, 1, 1, tzinfo=UTC)
QUERY = "orchid pump calibration"
WEAK = "Orchid delivery arrived on Monday with pots and labels"
STRONG = "Orchid pump calibration passed"
ALSO_STRONG = "Orchid pump calibration was repeated"
HUGE = "Orchid foliage catalogue lists greenhouse plants flowers leaves stems"
LONG_QUERY = "orchid foliage catalogue lists greenhouse plants flowers leaves stems"

# One group's results with the scores graphiti-core returned, best first.
KEYWORD_RESULTS = {
    "big": [(WEAK, 1.0)],
    "small": [(ALSO_STRONG, 1.0), (STRONG, 0.5)],
    "huge": [(HUGE, 1.0)],
}
HYBRID_RESULTS = {
    "big": [(WEAK, 2.0)],
    "small": [(ALSO_STRONG, 1.5), (STRONG, 1.5)],
}
# How many records of a group hold a word, and which of the candidates do.
HOLDERS = {
    "big": {"orchid": (1, [WEAK])},
    "small": {word: (2, [STRONG, ALSO_STRONG]) for word in ("orchid", "pump", "calibration")},
    # The candidate is not among the first records read, so only its text can tell.
    "huge": {word: (150_000, []) for word in [*LONG_QUERY.split(), "orchids", "plant"]},
}
TOTALS = {"big": 61, "small": 2, "huge": 150_000}
SIMILARITY = {
    "big": {WEAK: 0.661248373107314},
    "small": {ALSO_STRONG: 0.980754405261834, STRONG: 0.99009399572486},
}


def _edge(text: str, group: str) -> EntityEdge:
    return EntityEdge(
        uuid=text,
        group_id=group,
        source_node_uuid=f"{text} source",
        target_node_uuid=f"{text} target",
        name="RELATES_TO",
        fact=text,
        created_at=NOW,
    )


def _node(text: str, group: str) -> EntityNode:
    return EntityNode(uuid=text, name=text, group_id=group, created_at=NOW)


class Server:
    """What all drivers of one graph share: the queries running, and what goes wrong."""

    def __init__(self):
        self.running = self.most_running = self.most_read = 0
        self.broken = ""


class RecordedDriver:
    """Answers the ranking's lookups with what the server answered for this group."""

    provider = GraphProvider.FALKORDB

    def __init__(self, database: str = "default_db", server: Server | None = None):
        self._database = database
        self.server = server or Server()

    def clone(self, database: str) -> RecordedDriver:
        return RecordedDriver(database, self.server)

    def build_fulltext_query(self, query, group_ids=None, max_query_length=128):
        return build_falkor_fulltext_query(query, group_ids, max_query_length)

    async def execute_query(self, query, **params):
        self.server.running += 1
        self.server.most_running = max(self.server.most_running, self.server.running)
        try:
            await asyncio.sleep(0)
            if self.server.broken and self.server.broken in query:
                raise RuntimeError("the database refused this")
            if self.server.broken == "hang":
                await asyncio.sleep(60)
            return self._answer(query, params), None, None
        finally:
            self.server.running -= 1

    def _answer(self, query, params):
        group = self._database.split("-")[0]
        if "db.idx.fulltext" in query:
            limit = re.search(r"LIMIT (\d+)", query)
            most = int(limit.group(1)) if limit else 10**9
            rows = [
                {
                    "word": word,
                    "found": min(found, most),
                    "last": min(found, most) - 1,
                    "uuids": [uuid for uuid in uuids if uuid in params["uuids"]],
                }
                for word, (found, uuids) in HOLDERS[group].items()
                if word in params["words"]
            ]
            read = sum(row["found"] for row in rows)
            self.server.most_read = max(self.server.most_read, read)
            if read > 1_000_000:
                raise RuntimeError("Query timed out")
            return rows
        if "vec.cosineDistance" in query:
            return [
                {"uuid": uuid, "score": score}
                for uuid, score in SIMILARITY[group].items()
                if uuid in params["uuids"]
            ]
        name = re.search(r"count\(x\) AS (total|size)", query).group(1)
        return [{name: TOTALS[group]}]


class RecordedGraph:
    def __init__(self):
        self.driver = RecordedDriver()
        self.clients = SimpleNamespace(driver=self.driver)
        self.cross_encoder = PassthroughReranker()
        self.embedder = SimpleNamespace(create=self._embed)

    async def _embed(self, input_data):
        if self.driver.server.broken == "embedding":
            raise RuntimeError("the model did not answer")
        return [0.577, 0.577, 0.577]

    async def close(self):
        pass

    @handle_multiple_group_ids
    async def search_(
        self,
        query,
        config=None,
        group_ids=None,
        center_node_uuid=None,
        bfs_origin_node_uuids=None,
        search_filter=None,
        driver=None,
    ):
        group = driver._database
        part = config.edge_config or config.node_config
        recorded = KEYWORD_RESULTS if len(part.search_methods) == 1 else HYBRID_RESULTS
        hits = recorded[group.split("-")[0]][: config.limit]
        texts, scores = [text for text, _ in hits], [score for _, score in hits]
        if center_node_uuid:  # what graphiti-core's distance ranking gives on FalkorDB
            scores = [10.0 if text == center_node_uuid else 0.0 for text in texts]
        if config.edge_config:
            return SearchResults(
                edges=[_edge(text, group) for text in texts], edge_reranker_scores=scores
            )
        return SearchResults(
            nodes=[_node(text, group) for text in texts], node_reranker_scores=scores
        )


def _facts(groups, limit, graph=None, query=QUERY, **kwargs):
    found, stats = asyncio.run(
        queries.search_facts(graph or RecordedGraph(), Settings(), query, groups, limit, **kwargs)
    )
    return [edge.fact for edge, _ in found], stats


def _entities(groups, limit, graph=None, **kwargs):
    found, stats = asyncio.run(
        queries.search_nodes(graph or RecordedGraph(), Settings(), QUERY, groups, limit, **kwargs)
    )
    return [node.name for node in found], stats


@pytest.mark.parametrize("search", [_facts, _entities])
@pytest.mark.parametrize("keyword", [True, False])
@pytest.mark.parametrize("limit", [1, 2, 3])
def test_the_best_match_comes_first_whatever_order_the_groups_are_named_in(search, keyword, limit):
    answers = []
    for groups in itertools.permutations(["big", "small"]):
        found, stats = search(list(groups), limit, keyword=keyword)
        assert len(found) == limit
        assert stats["candidates_seen"] <= stats["candidate_limit"]
        assert WEAK not in found[:2], groups
        answers.append(found)
    assert answers[0] == answers[1]


@pytest.mark.parametrize("search", [_facts, _entities])
def test_a_search_around_a_node_keeps_that_node_first(search):
    for groups in itertools.permutations(["big", "small"]):
        center = f"{WEAK} source" if search is _facts else WEAK
        found, _ = search(list(groups), 3, center_node_uuid=center)
        assert found[0] == WEAK
        assert set(found[1:]) == {STRONG, ALSO_STRONG}


def test_a_record_found_in_two_groups_is_listed_once():
    found, _ = _facts(["small", "small-copy", "big"], 5, keyword=True)
    assert sorted(found) == sorted([STRONG, ALSO_STRONG, WEAK])
    assert found[-1] == WEAK


def test_many_groups_do_not_flood_the_server():
    """FalkorDB refuses queries beyond a queue of 25, so lookups run a few at a time."""
    graph = RecordedGraph()
    groups = [f"big-{number}" for number in range(40)] + ["small"]
    found, _ = _facts(groups, 2, graph=graph)
    assert WEAK not in found
    assert graph.driver.server.most_running <= 8


@pytest.mark.parametrize("query", [LONG_QUERY, "orchids foliage catalogue plant"])
def test_a_huge_group_is_searched_within_the_servers_time_limit(query, caplog):
    for groups in itertools.permutations(["huge", "small"]):
        graph = RecordedGraph()
        found, _ = _facts(list(groups), 2, graph=graph, query=query, keyword=True)
        assert found[0] == HUGE, "it holds every word of the query"
        assert graph.driver.server.most_read <= 50_000
    assert not caplog.records


# Each lookup the ranking adds to a search, by words only its query has.
ADDED = ["db.idx.fulltext", "AS total", "vec.cosineDistance", "embedding", "hang"]


@pytest.mark.parametrize("broken", ADDED)
@pytest.mark.parametrize("search", [_facts, _entities])
def test_a_search_keeps_its_results_when_an_added_lookup_fails(search, broken, caplog, monkeypatch):
    monkeypatch.setattr("kg_mcp.group_ranking.MAX_SECONDS", 0.05)
    graph = RecordedGraph()
    graph.driver.server.broken = broken
    found, _ = search(["big", "small"], 3, graph=graph)
    assert sorted(found) == sorted([WEAK, STRONG, ALSO_STRONG])
    assert graph.driver.server.running == 0, "nothing goes on after the answer"
    assert {record.levelno for record in caplog.records} == {logging.WARNING}
    assert "ranking across groups goes on without" in caplog.text


def test_a_search_keeps_its_results_when_a_huge_groups_size_is_unknown(caplog):
    graph = RecordedGraph()
    graph.driver.server.broken = "AS size"
    found, _ = _facts(["huge", "small"], 3, graph=graph, query=LONG_QUERY, keyword=True)
    assert sorted(found) == sorted([HUGE, STRONG, ALSO_STRONG])
    assert "ranking across groups goes on without the keyword lookup" in caplog.text


@pytest.mark.parametrize("broken", ADDED[:-1])
def test_a_running_server_answers_before_during_and_after_a_failure(broken, monkeypatch):
    from kg_mcp.server import create_server

    graph = RecordedGraph()
    monkeypatch.setattr("kg_mcp.runtime.build_graphiti", lambda *_args, **_kwargs: graph)
    server = create_server(Settings.model_validate({"graph": {"groups": ["big", "small"]}}))

    async def ask():
        result = await server.call_tool("search_memory_facts", {"query": QUERY})
        payload = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert "error" not in payload, payload
        return [fact["fact"] for fact in payload["facts"]]

    async def scenario():
        async with server._mcp_server.lifespan(server._mcp_server):
            before = await ask()
            graph.driver.server.broken = broken
            during = await ask()
            graph.driver.server.broken = ""
            return before, during, await ask()

    before, during, after = asyncio.run(scenario())
    assert before[-1] == WEAK
    assert sorted(during) == sorted(before)
    assert after == before


def _ranked(result, config):
    graph = RecordedGraph()

    async def search_(*_args, **_kwargs):
        return result

    graph.search_ = search_
    return asyncio.run(
        queries.ranked_search(graph, Settings(), QUERY, config, ["big", "small"])
    )


def test_results_of_a_kind_the_search_did_not_configure_are_kept():
    edges = [_edge(WEAK, "big"), _edge(STRONG, "small")]
    ranked = _ranked(SearchResults(edges=edges, edge_reranker_scores=[0.2, 0.9]), SearchConfig())
    assert [edge.fact for edge in ranked.edges] == [STRONG, WEAK]


def test_a_result_of_a_group_that_was_not_named_is_kept():
    config = keyword_edge_search_config(10)
    alone = SearchResults(edges=[_edge(STRONG, "elsewhere")], edge_reranker_scores=[1.0])
    assert [edge.fact for edge in _ranked(alone, config).edges] == [STRONG]
    both = SearchResults(
        edges=[_edge(STRONG, "elsewhere"), _edge(WEAK, "big")], edge_reranker_scores=[1.0, 1.0]
    )
    assert {edge.fact for edge in _ranked(both, config).edges} == {STRONG, WEAK}
