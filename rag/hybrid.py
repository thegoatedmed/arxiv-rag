"""Hybrid search: fuse BM25 and dense rankings with reciprocal rank fusion (RRF)."""


def rrf(rankings, k=60):
    """rankings: lists of ids, best first. k=60 is the value from the original RRF paper."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridSearch:
    def __init__(self, bm25, dense, depth=100):
        self.bm25, self.dense, self.depth = bm25, dense, depth

    def search(self, query, k=10):
        lists = [[cid for cid, _ in engine.search(query, k=self.depth)] for engine in (self.bm25, self.dense)]
        return rrf(lists)[:k]
