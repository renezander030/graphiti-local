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
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF

from kg_mcp import queries
from kg_mcp.config import Settings
from kg_mcp.group_ranking import _words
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
}
TOTALS = {"big": 61, "small": 2}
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


# Word forms FalkorDB 6.4.1 joins, as it answered. It does not join leaf and leaves.
FORMS = {"running": "run", "runs": "run", "pumps": "pump", "calibrations": "calibration"}
FORMS |= {"orchids": "orchid", "plants": "plant", "lists": "list", "catalogues": "catalogue"}

# The words FalkorDB 6.4.1 stores for a text, written down from its answers: which query words
# found the text, and which did not. "runn\ing", "house\" and "a\-b" were not asked about one by
# one; they stand for the same three cases as "foo\bar", "end\" and "foo\-bar".
STORED = {
    "foo\tbar": ["foo", "bar"],
    "foo\nbar": ["foobar"],
    "foo\\bar": ["foobar"],
    "runn\\ing": ["running"],
    "end\\": ["end"],
    "house\\": ["house"],
    "foo\\-bar": ["foo\\-bar"],
    "a\\-b": ["a\\-b"],
    "a\\ b": ["a\\ b"],
}


class Index:
    """A group's full-text index: runs of equal facts, in the order they were created."""

    def __init__(self, *facts: tuple[int, str], also: str = "", near: dict | None = None):
        self.facts = facts
        self.near = near or {}
        self.also = also
        self.size = sum(count for count, _ in facts)

    def words(self, fact: str) -> set[str]:
        words = []
        text = f"RELATES_TO {self.also} {fact}".replace("\n", "").lower()
        # A backslash before a space keeps both sides one word.
        for part in re.split(r"(?<!\\) ", text):
            words += STORED.get(part) or re.split(r"[,.-]+", part)
        return {FORMS.get(word, word) for word in words}

    def find(self, query: str, most: int) -> list[tuple[int, int, str]]:
        """The first records found, as (count, last id, fact): ``(a b) -(c)`` or one word."""
        wanted = {True: set(), False: set()}
        for sign, words in re.findall(r"(-?)\(([^)]*)\)", query) or [("", query)]:
            wanted[not sign] |= {FORMS.get(word, word) for word in words.lower().split()}
        found, start = [], 0
        for count, fact in self.facts:
            held = self.words(fact)
            if most and wanted[True] <= held and not wanted[False] & held:
                taken = min(count, most)
                most -= taken
                found.append((taken, start + taken - 1, fact))
            start += count
        return found


HUGE_GROUPS = {"huge": Index((150_000, HUGE))}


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
        if group in HUGE_GROUPS:
            return self._search(HUGE_GROUPS[group], query, params)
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
            return rows
        if "vec.cosineDistance" in query:
            return [
                {"uuid": uuid, "score": score}
                for uuid, score in SIMILARITY[group].items()
                if uuid in params["uuids"]
            ]
        name = re.search(r"count\(x\) AS (total|size)", query).group(1)
        return [{name: TOTALS[group]}]

    def _search(self, index, query, params):
        if "db.indexes" in query:
            types = {name: ["RANGE", "FULLTEXT"] for name in ("name", "fact")}
            types |= {"group_id": ["RANGE", "FULLTEXT"] if index.also else ["RANGE"]}
            return [{"label": "RELATES_TO", "types": types}]
        if "vec.cosineDistance" in query:
            return [
                {"uuid": uuid, "score": index.near[uuid]}
                for uuid in params["uuids"]
                if uuid in index.near
            ]
        if "db.idx.fulltext" not in query:
            return [{re.search(r"count\(x\) AS (total|size)", query).group(1): index.size}]
        if "AS held" in query:
            if self.server.broken == "slow count":
                raise RuntimeError("Query timed out")
            return [{"held": sum(count for count, _, _ in index.find(params["word"], 10**9))}]
        limit = re.search(r"LIMIT (\d+)", query)
        most = int(limit.group(1)) if limit else 10**9
        rows, read = [], 0
        for number, text, fields in params.get("questions", []):
            found = index.find(text, most)
            read += sum(count for count, _, _ in found)
            same = sum(count for count, _, fact in found if fact in fields)
            rows.append({"number": number, "found": sum(f[0] for f in found), "same": same})
        for word in params.get("words", []):
            found = index.find(word, most)
            uuids = [fact for count, last, fact in found if count == 1 and fact in params["uuids"]]
            total = sum(count for count, _, _ in found)
            last = found[-1][1] if found else None
            rows.append({"word": word, "found": total, "last": last, "uuids": uuids})
            read += total
        self.server.most_read = max(self.server.most_read, read)
        if read > 1_000_000:
            raise RuntimeError("Query timed out")
        return rows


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


@pytest.mark.parametrize("broken", ["db.indexes", "AS held", "$questions"])
def test_a_search_keeps_its_results_when_a_huge_group_cannot_be_asked(broken, monkeypatch, caplog):
    monkeypatch.setitem(HUGE_GROUPS, "large", Index((90_000, "Amber"), (9_000, "Running")))
    monkeypatch.setitem(HUGE_GROUPS, "little", Index((1, "Cobalt run")))
    graph = RecordedGraph()
    graph.driver.server.broken = broken
    edges = [_edge("Amber", "large"), _edge("Cobalt run", "little")]
    found = SearchResults(edges=edges, edge_reranker_scores=[1.0, 1.0])
    config = keyword_edge_search_config(9)
    ranked = _ranked(found, config, "amber cobalt runs", ("large", "little"), graph)
    assert {edge.fact for edge in ranked.edges} == {"Amber", "Cobalt run"}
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


def _ranked(result, config, query=QUERY, groups=("big", "small"), graph=None):
    graph = graph or RecordedGraph()

    async def search_(*_args, **_kwargs):
        return result

    graph.search_ = search_
    return asyncio.run(queries.ranked_search(graph, Settings(), query, config, list(groups)))


def _best_first(monkeypatch, query, full, partial, *facts):
    """Whether ``full`` of a group with these facts comes before ``partial`` of a small one."""
    first = []
    # An index may have been built with or without the name of the group.
    for groups, named in itertools.product([("large", "little"), ("little", "large")], [1, 0]):
        monkeypatch.setitem(HUGE_GROUPS, "large", Index(*facts, also="large" * named))
        monkeypatch.setitem(HUGE_GROUPS, "little", Index((1, partial), also="little" * named))
        edges = {"large": _edge(full, "large"), "little": _edge(partial, "little")}
        found = SearchResults(
            edges=[edges[group] for group in groups], edge_reranker_scores=[1.0, 1.0]
        )
        ranked = _ranked(found, keyword_edge_search_config(9), query, groups)
        assert len(ranked.edges) == 2
        first.append(ranked.edges[0].fact)
    assert len(set(first)) == 1, "the order the groups are named in plays no part"
    return first[0] == full


@pytest.mark.parametrize(
    ("query", "full", "partial", "others"),
    [
        ("run pump", "Running pump", "Run", ("Pump", "Running")),
        ("run pump", "Running pump", "Pump", ("Pump", "Running")),
        ("calibration pumps", "Calibrations pump", "Calibration", ("Pump", "Calibrations")),
    ],
)
@pytest.mark.parametrize("created", ["first", "last"])
def test_a_full_match_in_a_huge_group_stays_ahead_of_a_partial_one(
    query, full, partial, others, created, monkeypatch, caplog
):
    rest = [(30_000, fact) for fact in others]
    facts = [(1, full), *rest] if created == "first" else [*rest, (1, full)]
    assert _best_first(monkeypatch, query, full, partial, *facts)
    assert not caplog.records


@pytest.mark.parametrize("counts", [(26_000, 400_000), (400_000, 26_000)])
@pytest.mark.parametrize("facts", [("Pump", "Running"), ("Running", "Pump")])
@pytest.mark.parametrize("partial", ["Run", "Pump"])
def test_word_frequencies_do_not_put_a_partial_match_first(counts, facts, partial, monkeypatch):
    group = [*zip(counts, facts, strict=True), (1, "Running pump")]
    assert _best_first(monkeypatch, "run pump", "Running pump", partial, *group)


CROWD = {"rare": (26_000, "Cobalt"), "none": (4_000, "Quartz"), "common": (70_000, "Amber")}


@pytest.mark.parametrize("order", itertools.permutations(CROWD))
@pytest.mark.parametrize("deleted", [0, 10_000])
def test_the_rarer_word_weighs_more_wherever_its_records_stand(order, deleted, monkeypatch):
    crowd = [CROWD[name] for name in order]
    crowd = [(count - deleted if fact == "Amber" else count, fact) for count, fact in crowd]
    assert _best_first(monkeypatch, "amber cobalt", "Cobalt", "Amber", *crowd, (1, "Cobalt"))


@pytest.mark.parametrize("order", itertools.permutations(CROWD))
def test_a_full_match_stays_ahead_with_vectors_whatever_the_record_order(order, monkeypatch):
    near = {"Amber cobalt": 0.7, "Cobalt": 0.61, "Amber": 0.9}
    crowd = [CROWD[name] for name in order]
    large = Index(*crowd, (1, "Amber cobalt"), (1, "Cobalt"), also="large", near=near)
    monkeypatch.setitem(HUGE_GROUPS, "large", large)
    little = Index((1, "Amber"), also="little", near=near)
    monkeypatch.setitem(HUGE_GROUPS, "little", little)
    for groups in itertools.permutations(["large", "little"]):
        # The common partial match has the smaller uuid, which decides where scores are equal.
        edges = [_edge("Amber cobalt", "large"), _edge("Cobalt", "large"), _edge("Amber", "little")]
        found = SearchResults(edges=edges, edge_reranker_scores=[2.0, 1.0, 2.0])
        config = EDGE_HYBRID_SEARCH_RRF.model_copy(update={"limit": 9})
        assert _ranked(found, config, "amber cobalt", groups).edges[0].fact == "Amber cobalt"


def test_a_word_that_takes_too_long_to_count_is_taken_as_common(monkeypatch, caplog):
    monkeypatch.setitem(HUGE_GROUPS, "large", Index((90_000, "Amber"), also="large"))
    monkeypatch.setitem(HUGE_GROUPS, "little", Index((1, "Cobalt"), also="little"))
    graph = RecordedGraph()
    graph.driver.server.broken = "slow count"
    edges = [_edge("Amber", "large"), _edge("Cobalt", "little")]
    found = SearchResults(edges=edges, edge_reranker_scores=[1.0, 1.0])
    config = keyword_edge_search_config(9)
    ranked = _ranked(found, config, "amber cobalt", ("large", "little"), graph)
    assert [edge.fact for edge in ranked.edges] == ["Cobalt", "Amber"]
    assert "takes a word as common" in caplog.text


def test_a_full_match_among_many_equal_texts_stays_ahead(monkeypatch):
    group = [(30_000, "Pump"), (30_000, "Running"), (60_000, "Running pump")]
    assert _best_first(monkeypatch, "run pump", "Running pump", "Run", *group)


@pytest.mark.parametrize("full", ["Pump", "WORKS_AT Pump", "Pump\nhouse, pump"])
def test_a_word_is_told_apart_where_many_other_texts_share_the_words(full, monkeypatch, caplog):
    """More records than one question reads hold all words of the candidate, with and without."""
    crowd = [(30_000, f"Running {full} yard"), (30_000, f"Broken {full} yard")]
    group = [*crowd, (1, full)]
    # The candidate holds "pump" but not "run"; "Run pump" of the little group holds both.
    assert not _best_first(monkeypatch, "run pump", full, "Run pump", *group)
    assert not caplog.records


OPENING = " ".join(f"descriptor{number:04}" for number in range(16))
LONG = " ".join(f"descriptor{number:04}" for number in range(70))


@pytest.mark.parametrize("ending", ["running pump", "rung rune runt runway running pump"])
def test_a_long_text_holds_a_word_form_that_many_texts_like_it_hold_too(
    ending, monkeypatch, caplog
):
    crowd = [(11_000, f"{OPENING} run other"), (130, f"{OPENING} pebble"), (20_000, "Pump")]
    full = f"{LONG} {ending}"
    assert _best_first(monkeypatch, "run pump", full, "Run", *crowd, (1, full))
    assert not caplog.records


@pytest.mark.parametrize("ending", ["pump", "rung runway pump"])
def test_a_long_text_that_lacks_the_word_stays_behind_a_full_match(ending, monkeypatch, caplog):
    crowd = [(11_000, f"{OPENING} run other"), (130, f"{OPENING} pebble"), (20_000, "Pump")]
    lacking = f"{LONG} {ending}"
    assert not _best_first(monkeypatch, "run pump", lacking, "Run pump", *crowd, (1, lacking))
    assert "could not tell whether results hold 1 words of the query" in caplog.text


def test_a_long_text_asks_about_a_fixed_number_of_words(monkeypatch):
    asked = []
    find = Index.find

    def noting(self, query, most):
        asked.append(query)
        return find(self, query, most)

    monkeypatch.setattr(Index, "find", noting)
    text = " ".join(f"runway{number}" for number in range(300)) + " pump"
    crowd = [(30_000, "Running"), (30_000, "Pump")]
    assert not _best_first(monkeypatch, "run pump", text, "Run pump", *crowd, (1, text))
    single = {query for query in asked if re.fullmatch(r"\(\S+\) -\(run\)", query)}
    assert len(single) == 8


@pytest.mark.parametrize(("text", "words"), STORED.items())
def test_a_text_is_split_into_the_words_the_index_stores(text, words):
    assert _words(text) == words


@pytest.mark.parametrize(("text", "words"), STORED.items())
def test_the_index_of_these_tests_stores_them_too(text, words):
    assert {FORMS.get(word, word) for word in words} <= Index().words(f"yard {text}")


def test_a_word_form_with_a_backslash_in_it_counts_as_held(monkeypatch, caplog):
    """The index drops the backslash and finds this text for "run"."""
    crowd = [(30_000, "Running pump yard"), (30_000, "Broken pump yard")]
    full = "runn\\ing pump"
    assert _best_first(monkeypatch, "run pump", full, "Run", *crowd, (1, full))
    assert not caplog.records


def test_a_backslash_at_the_end_leaves_no_word_open(monkeypatch, caplog):
    crowd = [(30_000, "Running pump house yard"), (30_000, "Broken pump house yard")]
    lacking = "Pump house\\"
    assert not _best_first(monkeypatch, "run pump", lacking, "Run pump", *crowd, (1, lacking))
    assert not caplog.records


@pytest.mark.parametrize("full", ["Pump a\\-b", "Pump a\\ b"])
def test_a_word_that_cannot_be_settled_is_reported(full, monkeypatch, caplog):
    """A backslash before a sign or space stays in the word, which cannot be asked about then."""
    crowd = [(30_000, "Running pump yard"), (30_000, "Broken pump yard"), (1, full)]
    assert not _best_first(monkeypatch, "run pump", full, "Run pump", *crowd)
    assert "could not tell whether results hold 1 words of the query" in caplog.text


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
