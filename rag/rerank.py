"""Second stage: a cross-encoder reads (query, chunk) pairs together and re-sorts the top candidates."""
from sentence_transformers import CrossEncoder

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankSearch:
    def __init__(self, first_stage, chunks, candidates=50):
        self.first_stage, self.candidates = first_stage, candidates
        self.text = {c["chunk_id"]: c["title"] + ". " + c["text"] for c in chunks}
        self.model = CrossEncoder(MODEL)

    def search(self, query, k=10):
        ids = [cid for cid, _ in self.first_stage.search(query, k=self.candidates)]
        scores = self.model.predict([(query, self.text[cid]) for cid in ids])
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:k]]
