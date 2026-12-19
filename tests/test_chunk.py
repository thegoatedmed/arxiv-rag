from rag.chunk import chunk_words


def test_overlap_and_coverage():
    words = [f"w{i}" for i in range(650)]
    chunks = chunk_words(" ".join(words), size=300, overlap=50)
    assert [len(c.split()) for c in chunks] == [300, 300, 150]
    assert chunks[1].split()[0] == "w250"      # 50-word overlap with chunk 0
    assert chunks[-1].split()[-1] == "w649"    # nothing lost at the end


def test_short_and_empty_text():
    assert chunk_words("only five words right here") == ["only five words right here"]
    assert chunk_words("") == []


def test_broken_unicode_is_removed(tmp_path, monkeypatch):
    import rag.chunk as chunk

    class FakePage:
        def extract_text(self):
            return "graph neural \udc80networks"

    monkeypatch.setattr(chunk, "PdfReader", lambda path: type("R", (), {"pages": [FakePage()]})())
    assert chunk.pdf_text("x.pdf") == "graph neural networks"
