from rag.answer import build_prompt, cited_numbers, pick_sources


def test_cited_numbers_keeps_order_and_drops_unknown():
    assert cited_numbers("A [2]. B [1][2]. C [9].", n_sources=3) == [2, 1]


def test_pick_sources_caps_chunks_per_paper():
    chunks = {cid: {"chunk_id": cid, "title": "t", "text": "x"} for cid in ["a#0", "a#1", "a#2", "b#0"]}
    hits = [("a#0", 0.9), ("a#1", 0.8), ("a#2", 0.7), ("b#0", 0.6)]
    picked = [c["chunk_id"] for c in pick_sources(hits, chunks, n=3, max_per_paper=2)]
    assert picked == ["a#0", "a#1", "b#0"]


def test_build_prompt_numbers_sources_from_one():
    prompt = build_prompt("q?", [{"title": "T1", "text": "x"}, {"title": "T2", "text": "y"}])
    assert "[1] T1" in prompt and "[2] T2" in prompt and prompt.endswith("Question: q?")


def test_no_answer_drops_citations():
    import rag.answer as a

    class Engine:
        def search(self, q, k=30):
            return [("p1v1#0", 1.0)]

    class Resp:
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": a.NO_ANSWER + " [1]"}, "finish_reason": "stop"}]}

    original = a.requests.post
    a.requests.post = lambda *args, **kwargs: Resp()
    try:
        result = a.Answerer(Engine(), [{"chunk_id": "p1v1#0", "title": "T", "text": "x"}], token="t").answer("pizza?")
    finally:
        a.requests.post = original
    assert result["citations"] == [] and result["answer"] == a.NO_ANSWER


def test_uncited_sentences_flags_only_sentences_without_a_citation():
    from rag.answer import uncited_sentences
    text = "General claim here. Specific finding [1]. Another one [2][3]. Unsupported ending."
    assert uncited_sentences(text) == ["General claim here.", "Unsupported ending."]


def test_group_by_paper_merges_chunks_of_one_paper():
    from rag.answer import group_by_paper
    sources = [{"chunk_id": "a#0", "title": "A"}, {"chunk_id": "b#0", "title": "B"}, {"chunk_id": "b#3", "title": "B"}]
    grouped = group_by_paper([2, 3, 1], sources)
    assert [(g["paper_id"], g["numbers"]) for g in grouped] == [("b", [2, 3]), ("a", [1])]
