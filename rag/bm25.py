"""Keyword search with BM25 over the chunks."""
import re

from rank_bm25 import BM25Okapi

from rag.data import load_chunks

STOPWORDS = set("a an and are as at be by for from has in is it its of on or that the this to was were with we our".split())


def tokenize(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25Search:
    def __init__(self, chunks=None):
        self.chunks = chunks or load_chunks()
        # the title is added to every chunk so a chunk "knows" which paper it is from
        self.index = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in self.chunks])

    def search(self, query, k=10):
        scores = self.index.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i]["chunk_id"], float(scores[i])) for i in top]
