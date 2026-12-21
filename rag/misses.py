"""List the questions a setup gets wrong at rank 1, with what it ranked first instead.
Use it to check whether a "miss" is really a different paper that also answers the question.

python -m rag.misses            # dense only (fast)
python -m rag.misses --rerank   # also hybrid + rerank
"""
import json
import sys

from rag.bm25 import BM25Search
from rag.data import load_chunks
from rag.dense import DenseSearch
from rag.evaluate import K_CHUNKS, base_id, to_papers
from rag.hybrid import HybridSearch


def main():
    questions = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8") if l.strip()]
    chunks = load_chunks()
    title = {base_id(c["chunk_id"].split("#")[0]): c["title"] for c in chunks}
    text = {c["chunk_id"]: c["text"] for c in chunks}

    missing = [(q["qid"], r) for q in questions for r in q["relevant_ids"] if base_id(r) not in title]
    if missing:
        print("WARNING: these correct papers are not in the corpus any more:", missing)

    dense = DenseSearch()
    engines = {"Dense (bge-small)": dense}
    if "--rerank" in sys.argv:
        from rag.rerank import RerankSearch
        engines["Hybrid + rerank"] = RerankSearch(HybridSearch(BM25Search(chunks), dense), chunks)

    for name, engine in engines.items():
        print(f"\n## {name}")
        n = 0
        for q in questions:
            hits = engine.search(q["query"], k=K_CHUNKS)
            papers = to_papers([cid for cid, _ in hits])
            rel = {base_id(r) for r in q["relevant_ids"]}
            if papers and papers[0] in rel:
                continue
            n += 1
            gold_rank = next((i for i, p in enumerate(papers, 1) if p in rel), None)
            top_chunk = hits[0][0]
            print(f"\n### Q{q['qid']} ({q['style']}{', hard' if q.get('hard') else ''}): {q['query']}")
            for r in sorted(rel):
                print(f"- correct: {r}  {title.get(r, '?')}")
            print(f"- correct paper's rank: {gold_rank or 'not in top results'}")
            print(f"- ranked 1st instead: {papers[0]}  {title.get(papers[0], '?')}")
            print(f"- its best chunk: {text[top_chunk][:500]}")
        print(f"\n{n} of {len(questions)} questions missed at rank 1.")


if __name__ == "__main__":
    main()
