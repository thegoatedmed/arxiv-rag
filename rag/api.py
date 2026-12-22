"""HTTP API: uvicorn rag.api:app --port 7860

GET  /                             -> demo web page
GET  /health                       -> corpus size and which modes are ready
GET  /search?q=...&mode=dense&k=5  -> ranked papers with their best chunk
POST /answer {"question": "...", "mode": "dense"} -> cited answer

mode is "dense" (fast, default) or "rerank" (hybrid + cross-encoder, slower, best on keyword queries).
The rerank engine is built on first use, because BM25 over every chunk takes a while to load.
"""
import pathlib
import re
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag.answer import Answerer

Mode = Literal["dense", "rerank"]
WEB_PAGE = pathlib.Path(__file__).with_name("web.html")


def base_id(pid):
    return re.sub(r"v\d+$", "", pid)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Mode = "dense"


class Engines:
    """Loads the search engines once and shares them between requests."""

    def __init__(self, chunks, dense):
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self._engines = {"dense": dense}

    def get(self, mode):
        if mode not in self._engines:
            from rag.bm25 import BM25Search
            from rag.hybrid import HybridSearch
            from rag.rerank import RerankSearch
            hybrid = HybridSearch(BM25Search(self.chunks), self._engines["dense"])
            self._engines[mode] = RerankSearch(hybrid, self.chunks)
        return self._engines[mode]

    def ready(self):
        return sorted(self._engines)


def create_app(engines=None):
    """engines=None loads the real indexes at startup; tests pass in their own."""

    @asynccontextmanager
    async def lifespan(app):
        if engines is None:
            from rag.data import load_chunks
            from rag.dense import DenseSearch
            app.state.engines = Engines(load_chunks(), DenseSearch())
        else:
            app.state.engines = engines
        yield

    app = FastAPI(title="arXiv RAG", lifespan=lifespan,
                  description="Search and cited answers over recent arXiv AI papers.")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        return WEB_PAGE.read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        e = app.state.engines
        return {"status": "ok", "chunks": len(e.chunks), "modes_loaded": e.ready()}

    @app.get("/search")
    def search(q: str = Query(min_length=3, max_length=500), mode: Mode = "dense",
               k: int = Query(5, ge=1, le=20)):
        e = app.state.engines
        start = time.perf_counter()
        hits = e.get(mode).search(q, k=50)
        results, seen = [], set()
        for cid, score in hits:  # best chunk per paper, papers in rank order
            pid = cid.split("#")[0]
            if base_id(pid) in seen:
                continue
            seen.add(base_id(pid))
            c = e.by_id[cid]
            results.append({"rank": len(results) + 1, "paper_id": pid, "title": c["title"],
                            "url": f"https://arxiv.org/abs/{pid}", "score": round(float(score), 4),
                            "chunk": c["text"][:600]})
            if len(results) == k:
                break
        return {"query": q, "mode": mode, "latency_ms": round((time.perf_counter() - start) * 1000),
                "results": results}

    @app.post("/answer")
    def answer(req: AnswerRequest):
        e = app.state.engines
        start = time.perf_counter()
        try:
            result = Answerer(e.get(req.mode), e.chunks).answer(req.question)
        except SystemExit as err:  # missing key or LLM API error
            raise HTTPException(status_code=503, detail=str(err))
        result["mode"] = req.mode
        result["latency_ms"] = round((time.perf_counter() - start) * 1000)
        return result

    return app


app = create_app()
