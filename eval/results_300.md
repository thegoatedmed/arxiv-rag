Corpus: 300 papers, 9,350 chunks. Test set: 40 questions (30 natural, 10 keyword, 11 marked hard).
Rerank = cross-encoder/ms-marco-MiniLM-L6-v2 over the top 50 chunks. Latency is the median per query on a MacBook Pro (Apple silicon, CPU).

| Setup | Questions | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 | all (40) | 0.750 | 0.900 | 0.938 | 0.853 | 0.859 | 27 ms |
| BM25 | natural (30) | 0.733 | 0.883 | 0.917 | 0.821 | 0.835 | 32 ms |
| BM25 | keyword (10) | 0.800 | 0.950 | 1.000 | 0.950 | 0.931 | 22 ms |
| BM25 | hard (11) | 0.636 | 0.818 | 0.909 | 0.715 | 0.761 | 34 ms |
| Dense (bge-small) | all (40) | 0.875 | 0.950 | 0.988 | 0.953 | 0.949 | 13 ms |
| Dense (bge-small) | natural (30) | 0.900 | 0.967 | 1.000 | 0.954 | 0.962 | 13 ms |
| Dense (bge-small) | keyword (10) | 0.800 | 0.900 | 0.950 | 0.950 | 0.908 | 14 ms |
| Dense (bge-small) | hard (11) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12 ms |
| Hybrid (RRF) | all (40) | 0.863 | 0.988 | 1.000 | 0.944 | 0.950 | 49 ms |
| Hybrid (RRF) | natural (30) | 0.850 | 1.000 | 1.000 | 0.925 | 0.945 | 47 ms |
| Hybrid (RRF) | keyword (10) | 0.900 | 0.950 | 1.000 | 1.000 | 0.967 | 33 ms |
| Hybrid (RRF) | hard (11) | 0.909 | 1.000 | 1.000 | 0.955 | 0.966 | 44 ms |
| BM25 + rerank | all (40) | 0.863 | 0.963 | 0.988 | 0.934 | 0.943 | 273 ms |
| BM25 + rerank | natural (30) | 0.883 | 0.967 | 0.983 | 0.929 | 0.942 | 276 ms |
| BM25 + rerank | keyword (10) | 0.800 | 0.950 | 1.000 | 0.950 | 0.946 | 268 ms |
| BM25 + rerank | hard (11) | 0.909 | 1.000 | 1.000 | 0.932 | 0.948 | 283 ms |
| Hybrid + rerank | all (40) | 0.875 | 0.975 | 1.000 | 0.956 | 0.958 | 287 ms |
| Hybrid + rerank | natural (30) | 0.900 | 0.983 | 1.000 | 0.958 | 0.962 | 310 ms |
| Hybrid + rerank | keyword (10) | 0.800 | 0.950 | 1.000 | 0.950 | 0.946 | 303 ms |
| Hybrid + rerank | hard (11) | 0.909 | 1.000 | 1.000 | 0.932 | 0.948 | 319 ms |
