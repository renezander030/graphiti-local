from types import SimpleNamespace

from kg_mcp.duplicates import cluster_facts


def edge(uuid, group):
    return SimpleNamespace(uuid=uuid, group_id=group, fact='Aurora uses DuckDB.',
                           source_node_uuid='source', target_node_uuid='target',
                           invalid_at=None, created_at=None)


def test_equal_fact_endpoints_in_separate_groups_are_not_duplicates():
    assert cluster_facts([edge('a', 'first'), edge('b', 'second')]) == []


def test_duplicates_within_each_group_remain_reported():
    result = cluster_facts([edge('a', 'first'), edge('b', 'second'), edge('c', 'first')])
    assert len(result) == 1
    assert [n['uuid'] for n in result[0]['members']] == ['a', 'c']
