Corpus: 1000 papers, 32372 chunks. Test set: 40 questions.

| Setup | Questions | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 | all (40) | 0.650 | 0.812 | 0.900 | 0.757 | 0.777 | 145 ms |
| BM25 | natural (30) | 0.633 | 0.783 | 0.883 | 0.715 | 0.751 | 151 ms |
| BM25 | keyword (10) | 0.700 | 0.900 | 0.950 | 0.883 | 0.856 | 88 ms |
| BM25 | hard (11) | 0.636 | 0.727 | 0.818 | 0.678 | 0.710 | 145 ms |
| Dense (bge-small) | all (40) | 0.812 | 0.950 | 0.963 | 0.896 | 0.899 | 13 ms |
| Dense (bge-small) | natural (30) | 0.850 | 0.967 | 0.967 | 0.900 | 0.914 | 10 ms |
| Dense (bge-small) | keyword (10) | 0.700 | 0.900 | 0.950 | 0.883 | 0.854 | 10 ms |
| Dense (bge-small) | hard (11) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 10 ms |
| Hybrid (RRF) | all (40) | 0.787 | 0.912 | 0.963 | 0.884 | 0.889 | 158 ms |
| Hybrid (RRF) | natural (30) | 0.800 | 0.917 | 0.967 | 0.879 | 0.891 | 172 ms |
| Hybrid (RRF) | keyword (10) | 0.750 | 0.900 | 0.950 | 0.900 | 0.884 | 119 ms |
| Hybrid (RRF) | hard (11) | 0.909 | 1.000 | 1.000 | 0.955 | 0.966 | 170 ms |
| BM25 + rerank | all (40) | 0.787 | 0.900 | 0.912 | 0.871 | 0.869 | 396 ms |
| BM25 + rerank | natural (30) | 0.750 | 0.900 | 0.900 | 0.828 | 0.844 | 403 ms |
| BM25 + rerank | keyword (10) | 0.900 | 0.900 | 0.950 | 1.000 | 0.944 | 357 ms |
| BM25 + rerank | hard (11) | 0.909 | 0.909 | 0.909 | 0.909 | 0.909 | 403 ms |
| Hybrid + rerank | all (40) | 0.812 | 0.950 | 0.988 | 0.912 | 0.922 | 407 ms |
| Hybrid + rerank | natural (30) | 0.783 | 0.950 | 0.983 | 0.883 | 0.902 | 404 ms |
| Hybrid + rerank | keyword (10) | 0.900 | 0.950 | 1.000 | 1.000 | 0.981 | 360 ms |
| Hybrid + rerank | hard (11) | 0.909 | 0.909 | 1.000 | 0.924 | 0.941 | 407 ms |
