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
    assert to_papers(["2612.1v1#3", "2612.2v2#0", "2612.1v1#7"]) == ["2612.1", "2612.2"]


def test_rrf_rewards_agreement():
    from rag.hybrid import rrf
    fused = [d for d, _ in rrf([["a", "b", "c"], ["b", "c", "a"]])]
    assert fused[0] == "b"  # ranked 2nd and 1st beats 1st and 3rd
