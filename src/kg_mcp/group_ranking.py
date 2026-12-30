"""One ranking for a search over several FalkorDB groups.

FalkorDB keeps each group in its own graph, so graphiti-core searches them one by one. The
scores it returns are positions inside one group (1, 1/2, 1/3 ...): the first hit of every
group ties, however well it matches. FalkorDB's own full-text scores do not compare either,
because they depend on how common a word is in that one graph.

Here the candidates of all groups are ranked the way one database would rank them: one
keyword list and one vector list over all groups, joined by the same rank fusion.

The lookups this takes are an addition to a search that already has its results. They read a
limited number of records, and when one fails the results are still returned.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter
from collections.abc import Awaitable
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

# FalkorDB refuses queries beyond a short queue (25 by default), whatever the group count.
MAX_QUERIES = 8
# FalkorDB stops a query after one second by default. Reading every record that holds a query
# word takes longer than that in a large group, so one lookup reads at most this many.
MAX_READ = 50_000
# How long one addition to a search may take before the search goes on without it.
MAX_SECONDS = 5.0


class Kind(NamedTuple):
    """How one kind of search result is stored and searched in FalkorDB."""

    config: str
    scores: str
    pattern: str
    everything: str
    procedure: str
    texts: tuple[str, ...]
    embedding: str | None


KINDS = {
    "edges": Kind(
        "edge_config",
        "edge_reranker_scores",
        "()-[x:RELATES_TO]->()",
        "()-[x]->()",
        "queryRelationships('RELATES_TO', word) YIELD relationship AS x",
        ("name", "fact", "group_id"),
        "fact_embedding",
    ),
    "nodes": Kind(
        "node_config",
        "node_reranker_scores",
        "(x:Entity)",
        "(x)",
        "queryNodes('Entity', word) YIELD node AS x",
        ("name", "summary", "group_id"),
        "name_embedding",
    ),
    "episodes": Kind(
        "episode_config",
        "episode_reranker_scores",
        "(x:Episodic)",
        "(x)",
        "queryNodes('Episodic', word) YIELD node AS x",
        ("content", "source", "source_description", "group_id"),
        None,
    ),
    "communities": Kind(
        "community_config",
        "community_reranker_scores",
        "(x:Community)",
        "(x)",
        "queryNodes('Community', word) YIELD node AS x",
        ("name", "group_id"),
        "name_embedding",
    ),
}


def _methods(settings: Any) -> set[str]:
    return {method.value for method in settings.search_methods}


def uses_vectors(config: Any) -> bool:
    """Whether any part of this search compares embeddings."""
    parts = [getattr(config, kind.config) for kind in KINDS.values() if kind.embedding]
    return any("cosine_similarity" in _methods(part) for part in parts if part)


def query_words(driver: Any, query: str) -> list[str]:
    """The words graphiti-core's full-text query looks for, each once."""
    expression = driver.build_fulltext_query(query).strip()
    return list(dict.fromkeys(expression.strip("()").split(" | "))) if expression else []


async def attempt(what: str, addition: Awaitable[Any], seconds: float) -> Any:
    """The addition's result, or ``None`` with a warning when it fails or takes too long."""
    try:
        async with asyncio.timeout(seconds):
            return await addition
    except Exception as exc:
        logger.warning(
            "ranking across groups goes on without %s: %s: %s", what, type(exc).__name__, exc
        )
        return None


async def _rows(driver: Any, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = await driver.execute_query(query, **params)
    return records


async def _all_rows(queries: list[tuple[Any, str, dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """Each query's rows, a few queries at a time. The first failure stops the others."""
    gate = asyncio.Semaphore(MAX_QUERIES)

    async def rows(driver: Any, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        async with gate:
            return await _rows(driver, query, **params)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(rows(*query)) for query in queries]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    return [task.result() for task in tasks]


def _root(word: str) -> str:
    """A word without its common English endings: pump, pumps, pumping are one word."""
    ending = r"(?:at(?:ions?|e[ds]?|ing|ors?)|ings?|ie[ds]|e[ds]|[esy])"
    return re.sub(rf"^(.{{3,}}?){ending}$", r"\1", word.lower())


def _roots(kind: Kind, item: Any) -> set[str]:
    """The words of an item's searched texts, split the way FalkorDB's index splits them."""
    from graphiti_core.driver.falkordb.fulltext import sanitize_falkor_fulltext_query

    texts = (getattr(item, name, None) for name in kind.texts)
    text = " ".join(str(getattr(value, "value", value)) for value in texts if value)
    return {_root(word) for word in re.split(r"[\s.]+", sanitize_falkor_fulltext_query(text))}


async def _keyword_scores(
    kind: Kind, candidates: list[tuple[Any, list[Any]]], words: list[str]
) -> dict[str, float]:
    """The summed weight of the query words each candidate holds.

    FalkorDB decides what matches, so word forms count as they do in the search itself. A
    word weighs more the rarer it is in all searched groups together (BM25's weight).

    A word held by more records of a group than one lookup may read is common there. How many
    hold it is then estimated from how far the reading got, and whether a candidate holds it
    is read from the candidate's own text.
    """
    most = max(MAX_READ // len(words), 1)
    matching = (
        "UNWIND $words AS word CALL { WITH word "
        f"CALL db.idx.fulltext.{kind.procedure} WITH x LIMIT {most} "
        "RETURN count(x) AS found, max(id(x)) AS last, "
        "collect(CASE WHEN x.uuid IN $uuids THEN x.uuid END) AS uuids } "
        "RETURN word, found, last, uuids"
    )
    counting = f"MATCH {kind.pattern} RETURN count(x) AS total"
    count = len(candidates)
    answers = await _all_rows(
        [
            (driver, matching, {"words": words, "uuids": [item.uuid for item in items]})
            for driver, items in candidates
        ]
        + [(driver, counting, {}) for driver, _ in candidates]
    )
    matches, totals = answers[:count], [rows[0]["total"] for rows in answers[count:]]
    cut = [i for i in range(count) if any(row["found"] >= most for row in matches[i])]
    sizing = f"MATCH {kind.everything} RETURN count(x) AS size"
    sizes = dict(
        zip(cut, await _all_rows([(candidates[i][0], sizing, {}) for i in cut]), strict=True)
    )

    found: Counter[str] = Counter()
    holders: set[tuple[str, str]] = set()
    for i, (_, items) in enumerate(candidates):
        roots = {item.uuid: _roots(kind, item) for item in items} if i in sizes else {}
        for row in matches[i]:
            word, held = row["word"], row["found"]
            holders.update((word, uuid) for uuid in row["uuids"])
            if held >= most:
                estimate = held * sizes[i][0]["size"] // (row["last"] + 1)
                held = min(max(held, estimate), totals[i])
                holders.update((word, uuid) for uuid in roots if _root(word) in roots[uuid])
            found[word] += held
    total = sum(totals)
    scores: Counter[str] = Counter()
    for word, uuid in sorted(holders):
        absent = max(total - found[word], 0)
        scores[uuid] += math.log(1 + (absent + 0.5) / (found[word] + 0.5))
    return dict(scores)


async def _vector_scores(
    kind: Kind, candidates: list[tuple[Any, list[Any]]], vector: list[float], minimum: float
) -> dict[str, float]:
    """The similarity of each candidate to the query, above the search's own minimum."""
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_vector_cosine_func_query

    similarity = get_vector_cosine_func_query(
        f"x.{kind.embedding}", "$vector", GraphProvider.FALKORDB
    )
    query = (
        f"MATCH {kind.pattern} WHERE x.uuid IN $uuids AND x.{kind.embedding} IS NOT NULL "
        f"RETURN x.uuid AS uuid, {similarity} AS score"
    )
    answers = await _all_rows(
        [
            (driver, query, {"uuids": [item.uuid for item in items], "vector": vector})
            for driver, items in candidates
        ]
    )
    return {row["uuid"]: row["score"] for rows in answers for row in rows if row["score"] > minimum}


async def _fused_scores(
    kind: Kind,
    settings: Any,
    candidates: list[tuple[Any, list[Any]]],
    query: str,
    vector: list[float] | None,
    place: dict[str, int],
    seconds: float,
) -> dict[str, float]:
    """Reciprocal rank fusion over one keyword and one vector list of all groups."""
    from graphiti_core.search.search_utils import rrf

    if not candidates:
        return {}
    methods, lists = _methods(settings), []
    if "bm25" in methods and (words := query_words(candidates[0][0], query)):
        lookup = _keyword_scores(kind, candidates, words)
        lists.append(await attempt("the keyword lookup", lookup, seconds))
    if vector is not None and kind.embedding and "cosine_similarity" in methods:
        lookup = _vector_scores(kind, candidates, vector, settings.sim_min_score)
        lists.append(await attempt("the vector lookup", lookup, seconds))
    ordered = [
        sorted(found, key=lambda uuid, found=found: (-found[uuid], place[uuid], uuid))
        for found in lists
        if found
    ]
    return dict(zip(*rrf(ordered), strict=True))


async def _ranked_kind(
    kind: Kind,
    settings: Any,
    items: list[Any],
    upstream: list[float],
    scopes: list[tuple[Any, list[str]]],
    query: str,
    vector: list[float] | None,
    center: str | None,
    seconds: float,
) -> list[tuple[Any, float]]:
    """One copy of each item with its score, best first."""
    if len(upstream) != len(items):
        upstream = [0.0] * len(items)
    unique: dict[str, Any] = {}
    given: dict[str, float] = {}
    place: dict[str, int] = {}
    seen: Counter[str] = Counter()
    for item, score in zip(items, upstream, strict=True):
        unique.setdefault(item.uuid, item)
        given[item.uuid] = max(given.get(item.uuid, score), score)
        place[item.uuid] = min(place.get(item.uuid, len(items)), seen[item.group_id])
        seen[item.group_id] += 1

    fused: dict[str, float] = {}
    if settings is not None:
        candidates = [
            (driver, held)
            for driver, groups in scopes
            if (held := [item for item in items if item.group_id in groups])
        ]
        fused = await _fused_scores(kind, settings, candidates, query, vector, place, seconds)
    # A score from rank fusion is a position inside one group. It says nothing outside it, so
    # it only decides where the ranking over all groups does not.
    positions = settings is not None and settings.reranker.value == "reciprocal_rank_fusion"

    def order(uuid: str) -> tuple[Any, ...]:
        item, joint = unique[uuid], fused.get(uuid, 0.0)
        ends = {uuid, getattr(item, "source_node_uuid", ""), getattr(item, "target_node_uuid", "")}
        away = center is not None and center not in ends
        first, second = (joint, given[uuid]) if positions else (given[uuid], joint)
        return (away, -first, -second, place[uuid], uuid)

    def score(uuid: str) -> float:
        joint = fused.get(uuid, 0.0)
        return (joint or given[uuid]) if positions else (given[uuid] or joint)

    return [(unique[uuid], score(uuid)) for uuid in sorted(unique, key=order)]


async def rank_across_groups(
    results: Any,
    scopes: list[tuple[Any, list[str]]],
    query: str,
    config: Any,
    vector: list[float] | None,
    center: str | None = None,
    seconds: float = MAX_SECONDS,
) -> Any:
    """``results`` of several groups as one list per kind, best first, cut to the limit.

    The order in which the groups were named plays no part. Equal matches keep the order
    they have within their group. With ``center``, records at that node come first. Where a
    lookup fails, what is left decides, in the end the score each result came with.
    """
    from graphiti_core.search.search_config import SearchResults

    ranked: dict[str, Any] = {}
    for name, kind in KINDS.items():
        items = getattr(results, name)
        if not items:
            continue
        settings, upstream = getattr(config, kind.config), getattr(results, kind.scores)
        pairs = await _ranked_kind(
            kind, settings, items, upstream, scopes, query, vector, center, seconds
        )
        ranked[name] = [item for item, _ in pairs[: config.limit]]
        ranked[kind.scores] = [score for _, score in pairs[: config.limit]]
    return SearchResults(**ranked)
