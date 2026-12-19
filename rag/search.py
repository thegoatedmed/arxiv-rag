"""Compare both engines side by side: python -m rag.search "your question" """
import sys

from rag.bm25 import BM25Search
from rag.data import load_chunks
from rag.dense import DenseSearch


def main():
    query = " ".join(sys.argv[1:]) or "how do you evaluate retrieval in RAG systems"
    chunks = load_chunks()
    titles = {c["chunk_id"]: c["title"] for c in chunks}
    for name, engine in [("BM25 (keywords)", BM25Search(chunks)), ("Dense (meaning)", DenseSearch())]:
        print(f"\n== {name} ==")
        for rank, (cid, score) in enumerate(engine.search(query, k=5), 1):
            print(f"{rank}. {score:6.3f}  {cid:<18} {titles[cid][:70]}")


if __name__ == "__main__":
    main()
