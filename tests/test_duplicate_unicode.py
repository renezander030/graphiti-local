from types import SimpleNamespace

import pytest

from kg_mcp.duplicates import cluster, cluster_facts, normalized_name


@pytest.mark.parametrize('first,second', [
    ('北京大学', '北京大学'), ('MÜNCHEN', 'münchen.'), ('café', 'cafe\u0301'),
    ('東京大学', '東京大学'), ('Αθήνα', 'ΑΘΉΝΑ'),
])
def test_duplicate_report_preserves_unicode(first, second):
    nodes = [SimpleNamespace(uuid=str(i), group_id='main', name=name, summary='')
             for i, name in enumerate((first, second))]
    result = cluster(nodes)
    assert len(result) == 1
    assert result[0]['count'] == 2


def test_different_accented_names_stay_distinct():
    assert normalized_name('José') != normalized_name('Jose')
    assert normalized_name('---') == ''
    assert normalized_name('ACME Corp.') == 'acme corp'


def test_duplicate_fact_report_preserves_unicode():
    edges = [SimpleNamespace(uuid=str(i), group_id="main", fact="北京大学位于北京。",
                             source_node_uuid="source", target_node_uuid="target",
                             invalid_at=None, created_at=None) for i in range(2)]
    assert cluster_facts(edges)[0]["count"] == 2


def test_combining_vowel_marks_remain_distinct():
    assert normalized_name("क") != normalized_name("की")
