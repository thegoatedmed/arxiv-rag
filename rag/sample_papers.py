"""Print random papers to write test questions about: python -m rag.sample_papers 10"""
import json
import random
import sys
import textwrap

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
papers = [json.loads(l) for l in open("data/papers.jsonl", encoding="utf-8")]
for p in random.sample(papers, n):
    print(f"\n### {p['id']}  {p['title']}")
    print(textwrap.fill(p["abstract"], 100))
