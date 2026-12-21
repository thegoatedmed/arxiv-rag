"""Score every search engine on eval/questions.jsonl: python -m rag.evaluate [--rerank]

Each line of questions.jsonl:
  {"qid": 1, "query": "question text", "relevant_ids": ["2612.01234"], "style": "natural", "hard": false}
Relevance is judged per paper: a search result counts if its chunk comes from a correct paper.
Paper ids are compared without their version suffix (2612.01234v1 == 2612.01234).
"""
import json
import re
import statistics
import sys
import time

from rag.bm25 import BM25Search
from rag.data import load_chunks
from rag.dense import DenseSearch
from rag.hybrid import HybridSearch
from rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

K_CHUNKS = 50  # fetch plenty of chunks, then collapse them into a ranked list of papers


def base_id(pid):
    return re.sub(r"v\d+$", "", pid)


def to_papers(chunk_ids):
    seen, papers = set(), []
    for cid in chunk_ids:
        pid = base_id(cid.split("#")[0])
        if pid not in seen:
            seen.add(pid)
            papers.append(pid)
    return papers


def score(engine, questions):
    rows, times = [], []
    for item in questions:
        start = time.perf_counter()
        hits = engine.search(item["query"], k=K_CHUNKS)
        times.append((time.perf_counter() - start) * 1000)
        ranked = to_papers([cid for cid, _ in hits])
        rel = {base_id(r) for r in item["relevant_ids"]}
        rows.append((recall_at_k(ranked, rel, 1), recall_at_k(ranked, rel, 5),
                     recall_at_k(ranked, rel, 10), reciprocal_rank(ranked, rel), ndcg_at_k(ranked, rel)))
    means = [statistics.mean(col) for col in zip(*rows)]
    return means + [statistics.median(times)]


def main():
    questions = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8") if l.strip()]
    chunks = load_chunks()
    dense = DenseSearch()
    if dense.col.count() != len(chunks):
        raise SystemExit(f"Dense index has {dense.col.count()} chunks but chunks.jsonl has {len(chunks)}. "
                         "Run `python -m rag.dense` to the end first.")
    bm25 = BM25Search(chunks)
    hybrid = HybridSearch(bm25, dense)
    engines = {"BM25": bm25, "Dense (bge-small)": dense, "Hybrid (RRF)": hybrid}
    if "--rerank" in sys.argv:
        from rag.rerank import RerankSearch
        engines["BM25 + rerank"] = RerankSearch(bm25, chunks)
        engines["Hybrid + rerank"] = RerankSearch(hybrid, chunks)
    subsets = {
        "all": questions,
        "natural": [q for q in questions if q.get("style") == "natural"],
        "keyword": [q for q in questions if q.get("style") == "keyword"],
        "hard": [q for q in questions if q.get("hard")],
    }
    lines = [f"Corpus: {len({c['paper_id'] for c in chunks})} papers, {len(chunks)} chunks. "
             f"Test set: {len(questions)} questions.\n",
             "| Setup | Questions | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |",
             "|---|---|---|---|---|---|---|---|"]
    for line in lines:
        print(line)
    for name, engine in engines.items():
        for subset, qs in subsets.items():
            if not qs:
                continue
            r1, r5, r10, mrr, ndcg, ms = score(engine, qs)
            line = f"| {name} | {subset} ({len(qs)}) | {r1:.3f} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {ndcg:.3f} | {ms:.0f} ms |"
            print(line)
            lines.append(line)
    with open("eval/results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nsaved to eval/results.md")


if __name__ == "__main__":
    main()
