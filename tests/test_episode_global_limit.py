from datetime import UTC, datetime
from types import SimpleNamespace

from kg_mcp import queries


async def test_recent_episodes_applies_limit_across_group_partitions():
    async def fetch(**kwargs):
        return [SimpleNamespace(uuid=f'{group}-{day}', group_id=group,
                                valid_at=datetime(2026, 1, day, tzinfo=UTC))
                for group, days in [('a', [1, 2]), ('b', [5, 6])] for day in days]

    result = await queries.recent_episodes(SimpleNamespace(retrieve_episodes=fetch),
                                          ['a', 'b'], 2)
    assert [e.uuid for e in result] == ['b-5', 'b-6']


async def test_episode_limit_is_independent_of_group_order_and_ties():
    async def fetch(**kwargs):
        return [SimpleNamespace(uuid=group, group_id=group,
                                valid_at=datetime(2026, 1, 1))
                for group in kwargs['group_ids']]

    graph = SimpleNamespace(retrieve_episodes=fetch)
    first = await queries.recent_episodes(graph, ['a', 'b'], 1)
    second = await queries.recent_episodes(graph, ['b', 'a'], 1)
    assert [e.uuid for e in first] == [e.uuid for e in second] == ['b']
