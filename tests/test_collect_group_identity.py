from types import SimpleNamespace

from kg_mcp.config import Settings
from kg_mcp.queries import collect


async def test_collect_retains_model_identities_in_each_group():
    settings = Settings.model_validate({'graph': {'groups': ['first', 'second']}})

    class Driver:
        def clone(self, database):
            return database

    async def fetch(driver, groups):
        return [SimpleNamespace(uuid='shared', group_id=groups[0])]

    found = await collect(SimpleNamespace(driver=Driver()), settings,
                          ['first', 'second'], fetch)
    assert [(n.group_id, n.uuid) for n in found] == [('first', 'shared'), ('second', 'shared')]


async def test_collect_still_deduplicates_an_overlapping_model_scope():
    settings = Settings.model_validate({'database': {'provider': 'ladybug'}})

    async def fetch(driver, groups):
        return [SimpleNamespace(uuid='shared', group_id='')]

    assert len(await collect(SimpleNamespace(driver=object()), settings, ['main'], fetch)) == 1
