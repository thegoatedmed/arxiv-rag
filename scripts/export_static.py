"""Export the index for the free static demo: python scripts/export_static.py

Writes static/data/ with
  embeddings.bin  every chunk's bge-small vector as int8 (vector * 127), row i = chunk i
  meta.json       per chunk: paper id and a title index, plus the list of titles
  text/NNN.json   chunk texts in shards of SHARD chunks, fetched only when a chunk is needed
so the browser can search all 32k chunks without a server.
"""
import json
import pathlib

import chromadb
import numpy as np

from rag.data import load_chunks

OUT = pathlib.Path("static/data")
SHARD = 500


def main():
    chunks = load_chunks()
    col = chromadb.PersistentClient(path="index").get_collection("chunks")
    vecs = np.zeros((len(chunks), 384), dtype=np.float32)
    for start in range(0, len(chunks), 1000):
        ids = [c["chunk_id"] for c in chunks[start:start + 1000]]
        got = col.get(ids=ids, include=["embeddings"])
        pos = {cid: i for i, cid in enumerate(got["ids"])}
        for j, cid in enumerate(ids):
            vecs[start + j] = got["embeddings"][pos[cid]]
        print(f"read {start + len(ids)}/{len(chunks)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "text").mkdir(exist_ok=True)
    np.clip(np.round(vecs * 127), -127, 127).astype(np.int8).tofile(OUT / "embeddings.bin")

    titles, title_idx = [], {}
    rows = []
    for c in chunks:
        t = c["title"]
        if t not in title_idx:
            title_idx[t] = len(titles)
            titles.append(t)
        rows.append([c["chunk_id"], title_idx[t]])
    (OUT / "meta.json").write_text(json.dumps({"dim": 384, "shard": SHARD, "titles": titles, "chunks": rows}))

    for s in range(0, len(chunks), SHARD):
        part = [c["text"] for c in chunks[s:s + SHARD]]
        (OUT / "text" / f"{s // SHARD:03d}.json").write_text(json.dumps(part))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {len(chunks)} chunks, {len(titles)} papers, {size:.0f} MB to {OUT}")


if __name__ == "__main__":
    main()
