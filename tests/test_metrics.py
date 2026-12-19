from rag.evaluate import to_papers
from rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_metrics_basic():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"c"}, 2) == 0
    assert recall_at_k(ranked, {"c"}, 3) == 1
    assert reciprocal_rank(ranked, {"c"}) == 1 / 3
    assert ndcg_at_k(ranked, {"a"}) == 1
    assert reciprocal_rank(ranked, {"z"}) == 0


def test_chunks_collapse_to_papers_in_order():
    assert to_papers(["p1#3", "p2#0", "p1#7", "p3#1"]) == ["p1", "p2", "p3"]
