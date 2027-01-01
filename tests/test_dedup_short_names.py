from graphiti_core.nodes import EntityNode
from graphiti_core.utils.maintenance import dedup_helpers as helpers

from kg_mcp.dedup import install_deterministic_tie_break


def test_two_character_names_have_distinct_nonempty_shingles_and_indexes():
    install_deterministic_tie_break()
    assert helpers._cached_shingles('ai') == {'ai'}
    assert helpers._cached_shingles('a b') == {'ab'}
    assert helpers._jaccard_similarity(helpers._cached_shingles('ai'),
                                       helpers._cached_shingles('go')) == 0
    assert len(helpers._minhash_signature(helpers._cached_shingles('ai'))) == 32
    node = EntityNode(name='AI', group_id='main')
    indexes = helpers._build_candidate_indexes([node])
    assert indexes.shingles_by_candidate[node.uuid] == {'ai'}
    assert indexes.lsh_buckets


def test_long_names_and_empty_names_keep_their_shingles():
    install_deterministic_tie_break()
    assert helpers._cached_shingles('aurora') == {'aur', 'uro', 'ror', 'ora'}
    assert helpers._cached_shingles('') == set()
