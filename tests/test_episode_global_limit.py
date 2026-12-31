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


async def test_cli_and_mcp_share_global_episode_limit(monkeypatch):
    import json

    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graphiti import Graphiti
    from graphiti_core.nodes import EpisodeType, EpisodicNode

    from kg_mcp.cli import _graph_command_on
    from kg_mcp.config import Settings
    from kg_mcp.server import create_server

    class Driver:
        provider = GraphProvider.FALKORDB
        _database = 'a'

        def clone(self, database):
            other = Driver()
            other._database = database
            return other

        @property
        def graph_operations_interface(self):
            return self

        async def retrieve_episodes(self, driver, time, last_n, groups, source, saga):
            days = [1, 2] if driver._database == 'a' else [5, 6]
            return [EpisodicNode(
                uuid=f'{driver._database}-{day}', name='Aurora setup',
                group_id=driver._database, source=EpisodeType.text,
                content='Aurora Analytics uses DuckDB.', source_description='test fixture',
                valid_at=datetime(2026, 1, day, tzinfo=UTC),
            ) for day in days][-last_n:]

    graph = Graphiti.__new__(Graphiti)
    graph.driver = Driver()
    graph.clients = SimpleNamespace(driver=graph.driver)
    graph.max_coroutines = 4

    async def close():
        pass

    graph.close = close
    raw = await graph.retrieve_episodes(datetime.now(UTC), last_n=2, group_ids=['a', 'b'])
    assert len(raw) == 4
    monkeypatch.setattr('kg_mcp.runtime.build_graphiti', lambda *a, **k: graph)
    settings = Settings.model_validate({'graph': {'groups': ['a', 'b']}})
    args = SimpleNamespace(command='episodes', groups=['a', 'b'], limit=2)
    cli = await _graph_command_on(args, settings)
    assert [row['uuid'] for row in cli['episodes']] == ['b-5', 'b-6']
    server = create_server(settings)
    async with server._mcp_server.lifespan(server._mcp_server):
        result = await server.call_tool(
            'get_episodes', {'group_ids': ['b', 'a'], 'max_episodes': 2}
        )
    payload = result[1] if isinstance(result, tuple) else result
    if not isinstance(payload, dict):
        payload = json.loads(payload[0].text)
    assert [row['uuid'] for row in payload['episodes']] == ['b-5', 'b-6']
