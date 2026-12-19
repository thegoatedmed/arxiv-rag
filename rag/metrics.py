"""Retrieval metrics. `ranked` is a list of ids, best first; `relevant` is a set of correct ids."""
import math


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked, relevant, k=10):
    for i, doc in enumerate(ranked[:k], 1):
        if doc in relevant:
            return 1 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k=10):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal
