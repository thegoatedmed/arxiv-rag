"""Meaning (embedding) search with ChromaDB. Run once to build the index: python -m rag.dense"""
import chromadb
from sentence_transformers import SentenceTransformer

from rag.data import load_chunks

MODEL = "BAAI/bge-small-en-v1.5"
# bge models work best when queries (not documents) start with this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseSearch:
    def __init__(self, path="index"):
        self.model = SentenceTransformer(MODEL)
        self.col = chromadb.PersistentClient(path=path).get_or_create_collection(
            "chunks", metadata={"hnsw:space": "cosine"})

    def build(self, chunks, batch=256):
        for start in range(0, len(chunks), batch):
            part = chunks[start:start + batch]
            texts = [c["title"] + ". " + c["text"] for c in part]
            self.col.upsert(
                ids=[c["chunk_id"] for c in part],
                documents=texts,
                embeddings=self.model.encode(texts, normalize_embeddings=True).tolist(),
            )
            print(f"indexed {start + len(part)}/{len(chunks)}")

    def search(self, query, k=10):
        vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=vec, n_results=k)
        # Chroma returns cosine distance; 1 - distance = similarity
        return [(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]


if __name__ == "__main__":
    DenseSearch().build(load_chunks())
