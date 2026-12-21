"""Answer a question from the papers, with numbered citations: python -m rag.answer "your question" [--rerank]

Retrieves the best chunks, asks an open model (gpt-oss-20b on Groq's free tier) to answer
only from them, and lists the papers it cited. Needs a free key in GROQ_API_KEY
(https://console.groq.com/keys). Any OpenAI-compatible API works: set LLM_BASE_URL and RAG_MODEL.
"""
import os
import re
import sys

import requests

MODEL = os.environ.get("RAG_MODEL", "openai/gpt-oss-20b")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
N_SOURCES = 6        # chunks shown to the model
MAX_PER_PAPER = 2    # so one long paper can't fill every slot

NO_ANSWER = "The papers in this collection do not answer this question."

SYSTEM = (
    "You answer questions about recent AI research papers using ONLY the numbered sources given. "
    "Do not add facts from your own knowledge. "
    "End every sentence with the source number(s) it relies on, like [2] or [1][3]. "
    f"If the sources do not answer the question, reply with exactly this sentence and nothing else: {NO_ANSWER} "
    "Keep the answer under 150 words."
)


def pick_sources(hits, chunks_by_id, n=N_SOURCES, max_per_paper=MAX_PER_PAPER):
    """Take the top chunks in order, at most max_per_paper from any one paper."""
    picked, per_paper = [], {}
    for cid, _ in hits:
        pid = cid.split("#")[0]
        if per_paper.get(pid, 0) >= max_per_paper:
            continue
        per_paper[pid] = per_paper.get(pid, 0) + 1
        picked.append(chunks_by_id[cid])
        if len(picked) == n:
            break
    return picked


def build_prompt(question, sources):
    blocks = [f"[{i}] {s['title']}\n{s['text']}" for i, s in enumerate(sources, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(answer, n_sources):
    """Source numbers the answer cites, in order of first use, ignoring numbers that don't exist."""
    seen = []
    for m in re.findall(r"\[(\d+)\]", answer):
        i = int(m)
        if 1 <= i <= n_sources and i not in seen:
            seen.append(i)
    return seen


def uncited_sentences(answer):
    """Sentences with no [n] citation: claims the model may have taken from its own knowledge."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])", answer.strip())
    return [s for s in sentences if s and not re.search(r"\[\d+\]", s)]


def group_by_paper(numbers, sources):
    """One entry per cited paper, listing every source number that came from it."""
    papers = {}
    for i in numbers:
        pid = sources[i - 1]["chunk_id"].split("#")[0]
        entry = papers.setdefault(pid, {"numbers": [], "paper_id": pid, "title": sources[i - 1]["title"],
                                        "url": "https://arxiv.org/abs/" + pid})
        entry["numbers"].append(i)
    return list(papers.values())


class Answerer:
    def __init__(self, engine, chunks, model=MODEL, token=None):
        self.engine = engine
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self.model = model
        self.token = token or os.environ.get("GROQ_API_KEY")
        if not self.token:
            raise SystemExit("Set GROQ_API_KEY first (free key from https://console.groq.com/keys).")

    def answer(self, question):
        hits = self.engine.search(question, k=30)
        sources = pick_sources(hits, self.chunks_by_id)
        resp = requests.post(
            f"{BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {self.token}"},
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": build_prompt(question, sources)}],
                "max_tokens": 2048,  # gpt-oss thinks before answering, and thinking uses these tokens too
                "reasoning_effort": "low",  # enough for "answer from these sources"; keeps room for the answer
                "temperature": 0.2,
            },
            timeout=60,
        )
        if not resp.ok:
            raise SystemExit(f"LLM API error {resp.status_code}: {resp.text[:300]}")
        choice = resp.json()["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if not text:
            raise SystemExit(f"The model returned no answer (finish_reason={choice.get('finish_reason')}). "
                             "If it is 'length', raise max_tokens.")
        if NO_ANSWER.rstrip(".") in text:
            return {"question": question, "answer": NO_ANSWER, "citations": [], "uncited_sentences": []}
        cited = group_by_paper(cited_numbers(text, len(sources)), sources)
        return {"question": question, "answer": text, "citations": cited,
                "uncited_sentences": uncited_sentences(text)}


def main():
    from rag.data import load_chunks
    from rag.dense import DenseSearch

    args = [a for a in sys.argv[1:] if a != "--rerank"]
    question = " ".join(args) or "how do you evaluate retrieval in RAG systems"
    chunks = load_chunks()
    engine = DenseSearch()
    if "--rerank" in sys.argv:
        from rag.bm25 import BM25Search
        from rag.hybrid import HybridSearch
        from rag.rerank import RerankSearch
        engine = RerankSearch(HybridSearch(BM25Search(chunks), engine), chunks)

    result = Answerer(engine, chunks).answer(question)
    print(f"\n{result['answer']}\n")
    if result["citations"]:
        print("Sources:")
        for c in result["citations"]:
            nums = "".join(f"[{n}]" for n in c["numbers"])
            print(f"{nums} {c['title']}  {c['url']}")
    else:
        print("(no sources cited)")
    if result["uncited_sentences"]:
        print(f"\nWarning: {len(result['uncited_sentences'])} sentence(s) have no citation and may not come from the papers.")


if __name__ == "__main__":
    main()
