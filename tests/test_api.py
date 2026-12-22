from fastapi.testclient import TestClient

import rag.answer
from rag.api import Engines, create_app

CHUNKS = [
    {"chunk_id": "2612.00001v1#0", "title": "Paper A", "text": "dense retrieval with embeddings"},
    {"chunk_id": "2612.00001v1#1", "title": "Paper A", "text": "more about paper A"},
    {"chunk_id": "2612.00002v1#0", "title": "Paper B", "text": "keyword search with BM25"},
]


class FakeDense:
    def search(self, q, k=10):
        return [("2612.00001v1#0", 0.9), ("2612.00001v1#1", 0.8), ("2612.00002v1#0", 0.7)][:k]


def client():
    return TestClient(create_app(Engines(CHUNKS, FakeDense())))


def test_health_reports_corpus_size():
    with client() as c:
        body = c.get("/health").json()
    assert body["chunks"] == 3 and body["modes_loaded"] == ["dense"]


def test_search_returns_one_result_per_paper():
    with client() as c:
        body = c.get("/search", params={"q": "retrieval", "k": 5}).json()
    assert [r["paper_id"] for r in body["results"]] == ["2612.00001v1", "2612.00002v1"]
    assert body["results"][0]["url"] == "https://arxiv.org/abs/2612.00001v1"


def test_search_rejects_bad_mode_and_short_query():
    with client() as c:
        assert c.get("/search", params={"q": "retrieval", "mode": "magic"}).status_code == 422
        assert c.get("/search", params={"q": "a"}).status_code == 422


def test_answer_returns_citations(monkeypatch):
    class Resp:
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": "Dense retrieval uses embeddings [1]."},
                                 "finish_reason": "stop"}]}

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(rag.answer.requests, "post", lambda *a, **k: Resp())
    with client() as c:
        body = c.post("/answer", json={"question": "what is dense retrieval"}).json()
    assert body["citations"][0]["title"] == "Paper A" and body["uncited_sentences"] == []


def test_answer_without_key_is_503(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with client() as c:
        assert c.post("/answer", json={"question": "what is dense retrieval"}).status_code == 503


def test_home_serves_the_web_page():
    with client() as c:
        r = c.get("/")
    assert r.status_code == 200 and "Ask 1,000 recent AI papers" in r.text
