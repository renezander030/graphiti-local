"""One ranking for a search over several FalkorDB groups.

FalkorDB keeps each group in its own graph, so graphiti-core searches them one by one. The
scores it returns are positions inside one group (1, 1/2, 1/3 ...): the first hit of every
group ties, however well it matches. FalkorDB's own full-text scores do not compare either,
because they depend on how common a word is in that one graph.

Here the candidates of all groups are ranked the way one database would rank them: one
keyword list and one vector list over all groups, joined by the same rank fusion.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, NamedTuple


class Kind(NamedTuple):
    """How one kind of search result is stored and searched in FalkorDB."""

    config: str
    scores: str
    pattern: str
    procedure: str
    embedding: str | None


KINDS = {
    "edges": Kind(
        "edge_config",
        "edge_reranker_scores",
        "()-[x:RELATES_TO]->()",
        "queryRelationships('RELATES_TO', word) YIELD relationship AS x",
        "fact_embedding",
    ),
    "nodes": Kind(
        "node_config",
        "node_reranker_scores",
        "(x:Entity)",
        "queryNodes('Entity', word) YIELD node AS x",
        "name_embedding",
    ),
    "episodes": Kind(
        "episode_config",
        "episode_reranker_scores",
        "(x:Episodic)",
        "queryNodes('Episodic', word) YIELD node AS x",
        None,
    ),
    "communities": Kind(
        "community_config",
        "community_reranker_scores",
        "(x:Community)",
        "queryNodes('Community', word) YIELD node AS x",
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


# FalkorDB refuses queries beyond a short queue (25 by default), whatever the group count.
MAX_QUERIES = 8


async def _rows(driver: Any, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = await driver.execute_query(query, **params)
    return records


async def _all_rows(queries: list[Any]) -> list[list[dict[str, Any]]]:
    from graphiti_core.helpers import semaphore_gather

    return await semaphore_gather(*queries, max_coroutines=MAX_QUERIES)


async def _keyword_scores(
    kind: Kind, candidates: list[tuple[Any, list[str]]], words: list[str]
) -> dict[str, float]:
    """The summed weight of the query words each candidate holds.

    FalkorDB decides what matches, so word forms count as they do in the search itself. A
    word weighs more the rarer it is in all searched groups together (BM25's weight).
    """
    matching = (
        f"UNWIND $words AS word CALL db.idx.fulltext.{kind.procedure} "
        "RETURN word, count(x) AS found, "
        "collect(CASE WHEN x.uuid IN $uuids THEN x.uuid END) AS uuids"
    )
    counting = f"MATCH {kind.pattern} RETURN count(x) AS total"
    answers = await _all_rows(
        [_rows(driver, matching, words=words, uuids=uuids) for driver, uuids in candidates]
        + [_rows(driver, counting) for driver, _ in candidates]
    )
    matches = [row for rows in answers[: len(candidates)] for row in rows]
    total = sum(row["total"] for rows in answers[len(candidates) :] for row in rows)
    found: Counter[str] = Counter()
    for row in matches:
        found[row["word"]] += row["found"]
    holders = {(row["word"], uuid) for row in matches for uuid in row["uuids"]}
    scores: Counter[str] = Counter()
    for word, uuid in sorted(holders):
        absent = max(total - found[word], 0)
        scores[uuid] += math.log(1 + (absent + 0.5) / (found[word] + 0.5))
    return dict(scores)


async def _vector_scores(
    kind: Kind, candidates: list[tuple[Any, list[str]]], vector: list[float], minimum: float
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
        [_rows(driver, query, uuids=uuids, vector=vector) for driver, uuids in candidates]
    )
    return {row["uuid"]: row["score"] for rows in answers for row in rows if row["score"] > minimum}


async def _fused_scores(
    kind: Kind,
    settings: Any,
    candidates: list[tuple[Any, list[str]]],
    query: str,
    vector: list[float] | None,
    place: dict[str, int],
) -> dict[str, float]:
    """Reciprocal rank fusion over one keyword and one vector list of all groups."""
    from graphiti_core.search.search_utils import rrf

    lists: list[dict[str, float]] = []
    if "bm25" in _methods(settings) and (words := query_words(candidates[0][0], query)):
        lists.append(await _keyword_scores(kind, candidates, words))
    if vector is not None and kind.embedding and "cosine_similarity" in _methods(settings):
        lists.append(await _vector_scores(kind, candidates, vector, settings.sim_min_score))
    ordered = [
        sorted(found, key=lambda uuid, found=found: (-found[uuid], place[uuid], uuid))
        for found in lists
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
) -> list[tuple[Any, float]]:
    """One copy of each item with its score, best first."""
    # A score from rank fusion is a position inside one group and says nothing outside it.
    if settings.reranker.value == "reciprocal_rank_fusion" or len(upstream) != len(items):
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
    candidates = [
        (driver, uuids)
        for driver, groups in scopes
        if (uuids := [item.uuid for item in items if item.group_id in groups])
    ]
    fused = await _fused_scores(kind, settings, candidates, query, vector, place)

    def order(uuid: str) -> tuple[Any, ...]:
        item = unique[uuid]
        ends = {uuid, getattr(item, "source_node_uuid", ""), getattr(item, "target_node_uuid", "")}
        away = center is not None and center not in ends
        return (away, -given[uuid], -fused.get(uuid, 0.0), place[uuid], uuid)

    return [
        (unique[uuid], given[uuid] or fused.get(uuid, 0.0)) for uuid in sorted(unique, key=order)
    ]


async def rank_across_groups(
    results: Any,
    scopes: list[tuple[Any, list[str]]],
    query: str,
    config: Any,
    vector: list[float] | None,
    center: str | None = None,
) -> Any:
    """``results`` of several groups as one list per kind, best first, cut to the limit.

    The order in which the groups were named plays no part. Equal matches keep the order
    they have within their group. With ``center``, records at that node come first.
    """
    from graphiti_core.search.search_config import SearchResults

    ranked: dict[str, Any] = {}
    for name, kind in KINDS.items():
        items, settings = getattr(results, name), getattr(config, kind.config)
        if not items or settings is None:
            continue
        upstream = getattr(results, kind.scores)
        pairs = await _ranked_kind(
            kind, settings, items, upstream, scopes, query, vector, center
        )
        ranked[name] = [item for item, _ in pairs[: config.limit]]
        ranked[kind.scores] = [score for _, score in pairs[: config.limit]]
    return SearchResults(**ranked)
