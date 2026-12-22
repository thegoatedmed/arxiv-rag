# arXiv RAG: search 1,000 recent AI papers, measured honestly

**At 3.5x the corpus, dense retrieval held up best, and reranking only paid off for keyword queries.**

**[Live demo](https://moh15574x-arxiv-rag.static.hf.space)**: ask a question and get an answer that cites its papers. Search runs entirely in your browser.

This project searches recent arXiv papers in NLP, information retrieval and machine learning ([cs.CL](https://arxiv.org/list/cs.CL/recent), [cs.IR](https://arxiv.org/list/cs.IR/recent), [cs.LG](https://arxiv.org/list/cs.LG/recent)). It compares keyword search (BM25), embedding search (dense), a mix of the two (hybrid) and a cross-encoder reranker on a hand-written test set of 40 questions, and it measures both quality and speed. Then it grows the corpus from 300 to 1,000 papers to see what breaks.

## How it works

```mermaid
flowchart LR
    A[arXiv API] -->|fetch.py| B[PDFs + metadata]
    B -->|chunk.py: 300 words, 50 overlap,<br/>references removed| C[32,372 chunks]
    C --> D[BM25 index<br/>rank_bm25]
    C -->|bge-small-en-v1.5| E[Dense index<br/>ChromaDB]
    Q[Question] --> D & E
    D & E -->|reciprocal rank fusion| F[Hybrid top 50]
    F -->|ms-marco-MiniLM-L6-v2<br/>cross-encoder| G[Reranked results]
```

- **Chunking:** text is pulled from each PDF, the reference list is dropped (it matches many queries but answers none), and the rest is split into 300-word chunks with a 50-word overlap. Each chunk keeps its paper's title.
- **BM25:** classic keyword scoring over every chunk.
- **Dense:** `BAAI/bge-small-en-v1.5` embeddings stored in ChromaDB, cosine similarity.
- **Hybrid:** BM25 and dense top-100 lists merged with reciprocal rank fusion (k = 60).
- **Rerank:** a cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`) reads the question and each of the top 50 chunks together and re-sorts them.
- **Scoring:** results are collapsed from chunks to papers, and a hit counts if it comes from a correct paper.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag.fetch 1000            # download papers (about 50 minutes, arXiv asks for slow downloads)
python -m rag.chunk                 # PDFs -> data/chunks.jsonl
python -m rag.dense                 # build the embedding index
python -m rag.search "how do you evaluate retrieval in RAG systems"
python -m rag.evaluate --rerank     # score every setup on eval/questions.jsonl
python -m pytest
```

Cited answers need a free [Groq](https://console.groq.com/keys) key:

```bash
export GROQ_API_KEY=gsk_...
python -m rag.answer "can few-shot prompting recover accuracy after removing transformer layers"
uvicorn rag.api:app --port 7860     # web page at localhost:7860, API docs at /docs
docker build -t arxiv-rag . && docker run -p 7860:7860 -e GROQ_API_KEY arxiv-rag
```

### Example

```text
$ python -m rag.search "how do you evaluate retrieval in RAG systems"

== BM25 (keywords) ==
1. 23.335  2612.26285v1#6     Optimizing RAG Performance through Regime-Dependent Causal Modeling
2. 22.115  2612.26285v1#0     Optimizing RAG Performance through Regime-Dependent Causal Modeling
3. 21.633  2612.26285v1#1     Optimizing RAG Performance through Regime-Dependent Causal Modeling

== Dense (meaning) ==
1.  0.832  2612.24877v1#0     Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, M
2.  0.832  2612.26285v1#7     Optimizing RAG Performance through Regime-Dependent Causal Modeling
3.  0.829  2612.26285v1#0     Optimizing RAG Performance through Regime-Dependent Causal Modeling
```

Each line is a chunk: its score, its id (`paper id#chunk number`) and its paper's title. BM25 fills its top 3 with one paper that repeats the query's words, while dense search also brings up a second relevant paper.

## Results

Test set: 40 questions in [`eval/questions.jsonl`](eval/questions.jsonl), 30 written in natural language and 10 in keyword style, with 11 of them marked hard. Latency is the median per query on a MacBook Pro (Apple silicon, CPU).

### 1,000 papers (32,372 chunks)

| Setup | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|
| BM25 | 0.650 | 0.812 | 0.900 | 0.757 | 0.777 | 145 ms |
| Dense (bge-small) | **0.812** | **0.950** | 0.963 | 0.896 | 0.899 | **13 ms** |
| Hybrid (RRF) | 0.787 | 0.912 | 0.963 | 0.884 | 0.889 | 158 ms |
| BM25 + rerank | 0.787 | 0.900 | 0.912 | 0.871 | 0.869 | 396 ms |
| Hybrid + rerank | **0.812** | **0.950** | **0.988** | **0.912** | **0.922** | 407 ms |

Breakdown by question type: [`eval/results.md`](eval/results.md).

### What changed from 300 to 1,000 papers

The corpus grew from 9,350 to 32,372 chunks, so each question has about 3.5 times as many wrong chunks competing with the right one.

| Setup | Recall@1 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.750 → 0.650 | 0.938 → 0.900 | 0.853 → 0.757 | 0.859 → 0.777 | 27 → 145 ms |
| Dense (bge-small) | 0.875 → 0.812 | 0.988 → 0.963 | 0.953 → 0.896 | 0.949 → 0.899 | 13 → 13 ms |
| Hybrid (RRF) | 0.863 → 0.787 | 1.000 → 0.963 | 0.944 → 0.884 | 0.950 → 0.889 | 49 → 158 ms |
| BM25 + rerank | 0.863 → 0.787 | 0.988 → 0.912 | 0.934 → 0.871 | 0.943 → 0.869 | 273 → 396 ms |
| Hybrid + rerank | 0.875 → 0.812 | 1.000 → 0.988 | 0.956 → 0.912 | 0.958 → 0.922 | 287 → 407 ms |

Full 300-paper results: [`eval/results_300.md`](eval/results_300.md).

1. **Every setup got worse, and BM25 got worst.** BM25 lost 0.10 on Recall@1 and MRR. More papers means more chunks that share the question's words without answering it. Dense lost less, because it matches meaning rather than exact terms.
2. **Hybrid stopped helping.** At 300 papers, hybrid roughly matched dense (higher Recall@5, slightly lower Recall@1 and MRR). At 1,000 it is below dense on Recall@1, Recall@5, MRR and nDCG, and level on Recall@10. The weaker BM25 list now pulls wrong chunks into the merged ranking.
3. **Reranking still ranks best overall, but only just.** Hybrid + rerank has the best MRR (0.912), nDCG (0.922) and Recall@10 (0.988). Against dense alone, that is +0.016 MRR for about 30 times the latency.
4. **Reranking mostly helps keyword questions.** On the 10 keyword questions it lifts Recall@1 from 0.700 (dense) to 0.900. On the 30 natural-language questions, dense alone has the higher Recall@1 (0.850 against 0.783).
5. **BM25 got slower faster than the corpus grew.** 3.5 times the chunks made it about 5 times slower, because `rank_bm25` scores every chunk for every query. Dense search stayed at 13 ms. BM25, not the embedding model, is now the slow part of hybrid search.

### Caveats

- **40 questions is a small test set.** One question is worth 0.025 on the full set and 0.091 on the 11 hard ones, so differences under about 0.03 are noise.
- **The questions were written against the first 300 papers.** The extra 700 papers act as distractors, so this tests whether the right paper can still be found in a bigger pile, not new topics.
- **Most misses are near misses, and one is not a miss at all.** All 12 rank-1 misses (6 for dense, 6 for hybrid + rerank) were checked by hand in [`eval/misses.md`](eval/misses.md). One question (Q23, missed by both) was answered by a different paper that really does study the same loops-versus-parameters trade-off, so it is a labelling gap, not a retrieval error. Two more (Q21, Q27) went to closely related papers that only partly answer the question. In 11 of the 12 misses the correct paper was still in the top 6. Re-run the check with `python -m rag.misses --rerank`.
- **Latency comes from one run on one laptop**, on CPU.

### Trade-offs and decisions

- **Default to dense.** It is within 0.025 of the best setup on every metric, at 13 ms per query.
- **Offer hybrid + rerank as a "best quality" mode** for keyword-style and exact-term searches, where it clearly helps, at about 400 ms.
- **Not done yet:** a faster BM25 (a sparse-matrix implementation such as `bm25s`) should bring hybrid latency back down, and a larger test set would make the smaller differences meaningful.

## Cited answers

`rag/answer.py` takes the top 6 chunks (at most 2 from any one paper), numbers them, and asks `openai/gpt-oss-20b` (on Groq's free tier) to answer only from them, ending every sentence with its source numbers. If the sources don't cover the question, it must reply with one fixed sentence, and the code then drops all citations.

The model doesn't always follow the citation rule, so the code checks: any sentence without a `[n]` is returned as `uncited_sentences` and shown as a warning. The check is strict on purpose. It also flags sentences that are supported but cited only at the end of the paragraph, so it signals "look closer" rather than proving a hallucination.

## Serving and demo

- **API** (`rag/api.py`, FastAPI): `GET /search`, `POST /answer` and `GET /health`, in two modes: `dense` (default) and `rerank` (hybrid + cross-encoder, loaded on first use). The Dockerfile uses CPU-only PyTorch, bakes in both models and the index, and runs as a non-root user.
- **Live demo** (`static/`, free): Hugging Face now charges for Docker Spaces, so the public demo is a static page instead. `scripts/export_static.py` exports every chunk vector as int8 (12 MB), and the browser embeds the question with the same bge-small model ([transformers.js](https://huggingface.co/docs/transformers.js), quantized ONNX) and scores all 32,372 chunks itself, in under 100 ms on a laptop. Chunk text is fetched in shards only for the results shown.
- **Answers in the demo** go through a small [Cloudflare Worker](worker/worker.js) that holds the Groq key as a secret, fixes the instructions server-side, and only accepts requests from the demo page, so visitors need no key and the key never reaches the browser.
- **Trade-off:** the demo has dense search only. The reranker and BM25 need the full server, which the Docker image provides.

## Roadmap

- [x] Fetch, chunk, BM25, dense, hybrid, rerank, evaluation
- [x] Scale from 300 to 1,000 papers and compare
- [x] Answer generation with citations and an uncited-sentence check
- [x] FastAPI service and Docker image
- [x] Free live demo (static Space + Cloudflare Worker)
- [ ] Measure answer quality (citation precision, faithfulness) on the test set
- [ ] Faster BM25 (sparse matrix) to bring hybrid latency back down

## License

The code is under the [MIT License](LICENSE). The papers belong to their authors and are downloaded from arXiv under each paper's own license, so they are not included in this repository.
