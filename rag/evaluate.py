"""Score every search engine on eval/questions.jsonl: python -m rag.evaluate

Each line of questions.jsonl: {"q": "question text", "relevant": ["2612.01234v1"]}
Relevance is judged per paper: a search result counts if its chunk comes from a correct paper.
"""
import json
import statistics
import time

from rag.bm25 import BM25Search
from rag.data import load_chunks
from rag.dense import DenseSearch
from rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

K_CHUNKS = 50  # fetch plenty of chunks, then collapse them into a ranked list of papers


def to_papers(chunk_ids):
    seen, papers = set(), []
    for cid in chunk_ids:
        pid = cid.split("#")[0]
        if pid not in seen:
            seen.add(pid)
            papers.append(pid)
    return papers


def score(engine, questions):
    rows, times = [], []
    for item in questions:
        start = time.perf_counter()
        hits = engine.search(item["q"], k=K_CHUNKS)
        times.append((time.perf_counter() - start) * 1000)
        ranked, rel = to_papers([cid for cid, _ in hits]), set(item["relevant"])
        rows.append((recall_at_k(ranked, rel, 1), recall_at_k(ranked, rel, 5),
                     recall_at_k(ranked, rel, 10), reciprocal_rank(ranked, rel), ndcg_at_k(ranked, rel)))
    means = [statistics.mean(col) for col in zip(*rows)]
    return means + [statistics.median(times)]


def main():
    questions = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8") if l.strip()]
    chunks = load_chunks()
    engines = {"BM25": BM25Search(chunks), "Dense (bge-small)": DenseSearch()}
    print(f"{len(questions)} questions\n")
    print("| Setup | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |")
    print("|---|---|---|---|---|---|---|")
    for name, engine in engines.items():
        r1, r5, r10, mrr, ndcg, ms = score(engine, questions)
        print(f"| {name} | {r1:.3f} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {ndcg:.3f} | {ms:.0f} ms |")


if __name__ == "__main__":
    main()
