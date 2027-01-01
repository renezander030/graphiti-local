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
import itertools
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Awaitable, Coroutine
from os.path import commonprefix
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

# FalkorDB refuses queries beyond a short queue (25 by default), whatever the group count.
MAX_QUERIES = 8
# Counting passes over every holder of a word, so fewer of these compete for the server.
MAX_COUNTS = 3
# FalkorDB stops a query after one second by default. Reading every record that holds a query
# word takes longer than that in a large group, so one lookup reads at most this many.
MAX_READ = 20_000
# Where the reading stops short, FalkorDB is asked about single words of a candidate. Such a
# question ends at its first record, or passes over every holder of one word, so few go into
# one query. A question that names many words reads this many records.
QUESTIONS = 4
ANSWERS = 100
NAMED_WORDS = 16
# A candidate with more words than this is not asked about word by word. Only this many of its
# words are, those that begin most like the query word, and then the candidate as a whole.
MOST_WORDS = 64
ALIKE_WORDS = 8
# How long one addition to a search may take before the search goes on without it.
MAX_SECONDS = 5.0


class Kind(NamedTuple):
    """How one kind of search result is stored and searched in FalkorDB."""

    config: str
    scores: str
    label: str
    pattern: str
    procedure: str
    texts: tuple[str, ...]
    embedding: str | None


KINDS = {
    "edges": Kind(
        "edge_config",
        "edge_reranker_scores",
        "RELATES_TO",
        "()-[x:RELATES_TO]->()",
        "queryRelationships('RELATES_TO', word) YIELD relationship AS x",
        ("name", "fact", "group_id"),
        "fact_embedding",
    ),
    "nodes": Kind(
        "node_config",
        "node_reranker_scores",
        "Entity",
        "(x:Entity)",
        "queryNodes('Entity', word) YIELD node AS x",
        ("name", "summary", "group_id"),
        "name_embedding",
    ),
    "episodes": Kind(
        "episode_config",
        "episode_reranker_scores",
        "Episodic",
        "(x:Episodic)",
        "queryNodes('Episodic', word) YIELD node AS x",
        ("content", "source", "source_description", "group_id"),
        None,
    ),
    "communities": Kind(
        "community_config",
        "community_reranker_scores",
        "Community",
        "(x:Community)",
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


async def _together(
    lookups: list[Coroutine[Any, Any, Any]], most: int = MAX_QUERIES
) -> list[Any]:
    """Each lookup's answer, a few at a time.

    The first failure cancels the others here. A query FalkorDB has already started runs on
    there until it is done or reaches the server's time limit.
    """
    gate = asyncio.Semaphore(most)

    async def run(lookup: Coroutine[Any, Any, Any]) -> Any:
        async with gate:
            return await lookup

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(lookup)) for lookup in lookups]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    finally:
        for lookup in lookups:
            lookup.close()
    return [task.result() for task in tasks]


async def _all_rows(queries: list[tuple[Any, str, dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    return await _together([_rows(driver, query, **params) for driver, query, params in queries])


# How FalkorDB's index splits a text: it drops control characters, so a line break joins what
# stands on its two sides, and ends a word at these signs unless a backslash comes before.
CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
WORD = re.compile(r"""(?:\\.|[^\\ \t,./(){}\[\]:;~!@#$%^&*\-=+|'`"<>?])+|\\""")


# It also drops a backslash before a letter or digit, and one at the very end.
DROPPED = re.compile(r"\\(?=[^\W_]|$)")


def _words(text: str) -> list[str]:
    words = (DROPPED.sub("", word) for word in WORD.findall(CONTROL.sub("", text)))
    return list(dict.fromkeys(word for word in words if word))


def _same(word: str, other: str) -> bool:
    return word == other or (word.isascii() and word.lower() == other.lower())


class Text(NamedTuple):
    """One candidate's searched texts, and the words FalkorDB's index holds for them."""

    fields: tuple[str, ...]
    words: tuple[str, ...]
    complete: bool

    @classmethod
    def of(cls, names: list[str], item: Any, complete: bool = True) -> Text:
        values = (getattr(item, name, None) for name in names)
        fields = tuple(str(getattr(value, "value", value) or "") for value in values)
        found = dict.fromkeys(word for text in fields for word in _words(text))
        # A word that still has a backslash cannot be named safely in a full-text query.
        words = tuple(word for word in found if "\\" not in word)
        return cls(fields, words, complete and len(words) == len(found))


async def _searched_texts(kind: Kind, driver: Any) -> tuple[list[str], bool]:
    """The texts of a record that this group's index covers, and whether we know them all."""
    rows = await _rows(driver, "CALL db.indexes() YIELD label, types RETURN label, types")
    covered = {
        name
        for row in rows
        if row["label"] == kind.label
        for name, types in dict(row["types"]).items()
        if "FULLTEXT" in types
    }
    return [name for name in kind.texts if name in covered], covered <= set(kind.texts)


async def _ask(
    kind: Kind,
    driver: Any,
    names: list[str],
    questions: list[tuple[str, tuple[str, ...]]],
    each: int = 1,
) -> list[tuple[int, int]]:
    """For each full-text query: how many records it found, and how many have these texts."""
    texts = ", ".join(f"coalesce(x.{name}, '')" for name in names)
    query = (
        "UNWIND $questions AS question CALL { WITH question WITH question, question[1] AS word "
        f"CALL db.idx.fulltext.{kind.procedure} WITH question, x LIMIT {each} "
        "RETURN count(x) AS found, "
        f"sum(CASE WHEN [{texts}] = question[2] THEN 1 ELSE 0 END) AS same }} "
        "RETURN question[0] AS number, found, same"
    )
    rows = [[number, text, list(fields)] for number, (text, fields) in enumerate(questions)]
    parts = [rows[start : start + QUESTIONS] for start in range(0, len(rows), QUESTIONS)]
    answers = await _all_rows([(driver, query, {"questions": part}) for part in parts])
    found = {row["number"]: (row["found"], row["same"] or 0) for part in answers for row in part}
    return [found.get(number, (0, 0)) for number in range(len(rows))]


async def _holders(
    kind: Kind, driver: Any, names: list[str], pairs: list[tuple[str, Text]]
) -> dict[tuple[str, Text], bool | None]:
    """Whether each text holds each word, as FalkorDB's own search would answer.

    Used where reading all holders of a word would take too long. A text that has the word
    itself is found by it. Whether another word of the text is a form of it, only FalkorDB
    knows, and it is asked for a record that has the one without the other:

    - There is none: every record with the text's word is found by the query word, and so is
      this one.
    - There is one for each word of the text: none of them is a form of the query word.

    In a long text only a few words are asked about, those that begin most like the query word.
    One of them can show that the text holds it, but not that the text lacks it. What this
    leaves open, there and in a text with a word that cannot be named, is asked about the text
    as a whole: records with its words, with and without the query word. One with the very same
    texts settles it.

    ``None``: not settled. More than ``ANSWERS`` records with other texts share the words of
    such a text, both with and without the query word.
    """
    settled: dict[tuple[str, Text], bool | None] = {
        (word, text): True if any(_same(word, own) for own in text.words) else None
        for word, text in pairs
    }
    apart: dict[tuple[str, str], bool] = {}

    async def separate(asked: list[tuple[str, str]]) -> None:
        asked = [pair for pair in dict.fromkeys(asked) if pair not in apart]
        questions = [(f"({own}) -({word})", ()) for own, word in asked]
        answers = await _ask(kind, driver, names, questions)
        apart.update((pair, found > 0) for pair, (found, _) in zip(asked, answers, strict=True))

    def open_pairs(short: bool) -> list[tuple[str, Text]]:
        return [
            (word, text)
            for word, text in pairs
            if settled[word, text] is None
            and text.words
            and (len(text.words) <= MOST_WORDS or not short)
        ]

    def alike(text: Text, word: str) -> list[str]:
        def order(own: str) -> tuple[int, int]:
            return -len(commonprefix([own.lower(), word.lower()])), abs(len(own) - len(word))

        if len(text.words) <= MOST_WORDS:
            return [min(text.words, key=order)]
        return sorted((own for own in text.words if order(own)[0]), key=order)[:ALIKE_WORDS]

    # The most similar words first: when one is a form of the query word, the rest is not asked.
    await separate(
        [(own, word) for word, text in open_pairs(short=False) for own in alike(text, word)]
    )
    for first in (True, False):
        for word, text in open_pairs(short=False):
            if any(apart.get((own, word)) is False for own in text.words):
                settled[word, text] = True
            elif first or len(text.words) > MOST_WORDS:
                continue
            elif text.complete and _words(word) == [word]:
                settled[word, text] = False
        if first:
            await separate([(own, word) for word, text in open_pairs(True) for own in text.words])

    for sign, holds in (("", True), ("-", False)):
        still = open_pairs(short=False)
        questions = []
        for word, text in still:
            named = " ".join(sorted(text.words, key=len, reverse=True)[:NAMED_WORDS])
            questions.append((f"({named}) {sign}({word})", text.fields))
        answers = await _ask(kind, driver, names, questions, ANSWERS)
        for pair, (_, same) in zip(still, answers, strict=True):
            if same:
                settled[pair] = holds
    return settled


async def _counts(kind: Kind, asked: list[tuple[Any, str]]) -> list[int | None]:
    """How many records of a group hold a word, one query each. ``None``: it took too long."""
    call = kind.procedure.replace("word", "$word", 1)
    query = f"CALL db.idx.fulltext.{call} RETURN count(*) AS held"

    async def count(driver: Any, word: str) -> int | None:
        try:
            return (await _rows(driver, query, word=word))[0]["held"]
        except Exception as exc:
            if "timed out" not in str(exc):
                raise
            logger.warning("ranking across groups takes a word as common: counting it %s", exc)
            return None

    return await _together([count(driver, word) for driver, word in asked], MAX_COUNTS)


def _deciding(held: list[set[str]]) -> set[str]:
    """The words whose weights decide an order.

    Where one candidate holds all words of another, it comes first whatever they weigh.
    """
    distinct = [set(words) for words in {frozenset(words) for words in held}]
    return {
        word
        for one, other in itertools.combinations(distinct, 2)
        if one - other and other - one
        for word in one ^ other
    }


async def _keyword_scores(
    kind: Kind, candidates: list[tuple[Any, list[Any]]], words: list[str]
) -> dict[str, float]:
    """The summed weight of the query words each candidate holds.

    FalkorDB decides what matches, so word forms count as they do in the search itself. A
    word weighs more the rarer it is in all searched groups together (BM25's weight).

    Where more records of a group hold a word than one lookup may read, the candidates the
    reading did not reach are asked about singly, and FalkorDB counts the holders if the order
    depends on their number. A word weighs the same in every group, so a candidate never falls
    behind one that holds only part of its words.
    """
    most = max(MAX_READ // len(words), 1)
    matching = (
        "UNWIND $words AS word CALL { WITH word "
        f"CALL db.idx.fulltext.{kind.procedure} WITH x LIMIT {most} "
        "RETURN count(x) AS found, "
        "collect(CASE WHEN x.uuid IN $uuids THEN x.uuid END) AS uuids } "
        "RETURN word, found, uuids"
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
    cut = [
        (i, row["word"]) for i in range(count) for row in matches[i] if row["found"] >= most
    ]

    holders: set[tuple[str, str]] = set()
    unsettled = 0
    for i, (driver, items) in enumerate(candidates):
        open_words = [word for group, word in cut if group == i]
        for row in matches[i]:
            holders.update((row["word"], uuid) for uuid in row["uuids"])
        names, known = await _searched_texts(kind, driver) if open_words else ([], True)
        texts = {item.uuid: Text.of(names, item, known) for item in items} if open_words else {}
        asked = [
            (word, uuid) for word in open_words for uuid in texts if (word, uuid) not in holders
        ]
        pairs = list(dict.fromkeys((word, texts[uuid]) for word, uuid in asked))
        settled = await _holders(kind, driver, names, pairs) if pairs else {}
        holders.update((word, uuid) for word, uuid in asked if settled[word, texts[uuid]])
        unsettled += sum(answer is None for answer in settled.values())
    if unsettled:
        logger.warning(
            "ranking across groups could not tell whether results hold %d words of the query, "
            "and ranks them as if they did not",
            unsettled,
        )

    held: dict[str, set[str]] = defaultdict(set)
    for word, uuid in holders:
        held[uuid].add(word)
    # A word that does not decide is taken as held by all.
    counted = {(i, word): totals[i] for i, word in cut}
    deciding = _deciding(list(held.values()))
    asked = [(i, word) for i, word in cut if word in deciding]
    numbers = await _counts(kind, [(candidates[i][0], word) for i, word in asked])
    counted.update(
        (at, number) for at, number in zip(asked, numbers, strict=True) if number is not None
    )
    found: Counter[str] = Counter()
    for i in range(count):
        for row in matches[i]:
            found[row["word"]] += counted.get((i, row["word"]), row["found"])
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
        previous = unique.get(item.uuid)
        if previous is None:
            unique[item.uuid] = item
        elif kind == KINDS["edges"]:
            from kg_mcp.retrieval import current_edge

            if not current_edge(previous) and current_edge(item):
                unique[item.uuid] = item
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
