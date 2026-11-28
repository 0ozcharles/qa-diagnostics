import math

import pytest

from retrieval_metrics import auroc, percentile, score_ranking


def test_single_group_hit_at_rank_two():
    m = score_ranking(["x", "a", "y"], [["a", "b"]])
    assert m["hit_at_1"] is False
    assert m["first_relevant_rank"] == 2
    assert m["mrr_at_5"] == 0.5
    assert m["recall_at_5"] == m["complete_at_5"] == 1
    assert m["ndcg_at_5"] == pytest.approx(1 / math.log2(3))


def test_multi_group_partial_recall():
    m = score_ranking(["a", "x", "y"], [["a"], ["b"]])
    assert m["recall_at_5"] == 0.5
    assert m["complete_at_5"] is False
    assert m["missing_groups"] == [1]


def test_alternatives_in_same_group_count_once_for_ndcg():
    # a 和 b 属于同一组，第二个命中不应再加分。
    m = score_ranking(["a", "b"], [["a", "b"]])
    assert m["ndcg_at_5"] == pytest.approx(1.0)


def test_only_top_k_counts():
    m = score_ranking(["x1", "x2", "a"], [["a"]], k=2)
    assert m["hit_at_2"] is False


def test_unanswerable_case_rejected():
    with pytest.raises(ValueError):
        score_ranking(["a"], [])


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5


def test_auroc():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1], [1]) == 0.5
    assert auroc([], [1]) is None
