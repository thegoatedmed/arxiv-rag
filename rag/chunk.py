"""Extract text from each PDF and split it into overlapping chunks -> data/chunks.jsonl."""
import json
import pathlib
import re

from pypdf import PdfReader

CHUNK_WORDS = 300  # about one or two paragraphs
OVERLAP = 50       # so a sentence cut at a boundary still appears whole in one chunk


def pdf_text(path):
    text = "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    # drop the reference list: it matches lots of queries but answers none
    refs = list(re.finditer(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text))
    if refs:
        text = text[:refs[-1].start()]
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join words hyphenated across lines
    # some PDFs (maths symbols, odd fonts) give broken unicode "surrogate" characters
    # that crash the tokenizer later, so drop them here
    text = text.encode("utf-8", "ignore").decode("utf-8")
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    chunks = [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]
    return [c for c in chunks if c]


def main():
    papers = [json.loads(line) for line in open("data/papers.jsonl", encoding="utf-8")]
    total = skipped = 0
    with open("data/chunks.jsonl", "w", encoding="utf-8") as out:
        for p in papers:
            pdf = pathlib.Path("data/pdfs") / f"{p['id']}.pdf"
            try:
                text = pdf_text(pdf)
            except Exception as e:  # a few PDFs are broken or scanned images
                print("skip", p["id"], e)
                skipped += 1
                continue
            if len(text.split()) < 200:
                skipped += 1
                continue
            for i, chunk in enumerate(chunk_words(text)):
                out.write(json.dumps({
                    "chunk_id": f"{p['id']}#{i}",
                    "paper_id": p["id"],
                    "title": p["title"],
                    "url": p["url"],
                    "text": chunk,
                }) + "\n")
                total += 1
    print(f"{total} chunks from {len(papers) - skipped} papers ({skipped} skipped)")


if __name__ == "__main__":
    main()
