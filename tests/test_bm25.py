from rag.bm25 import BM25Search, tokenize


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The Retrieval of LoRA adapters") == ["retrieval", "lora", "adapters"]


def test_bm25_finds_keyword_match():
    chunks = [
        {"chunk_id": "a#0", "title": "Paper A", "text": "low-rank adapters for fine-tuning language models"},
        {"chunk_id": "b#0", "title": "Paper B", "text": "tumour segmentation in MRI scans"},
        {"chunk_id": "c#0", "title": "Paper C", "text": "reinforcement learning for robot control"},
    ]
    assert BM25Search(chunks).search("MRI tumour", k=1)[0][0] == "b#0"
