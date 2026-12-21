"""Download recent arXiv AI papers: metadata to data/papers.jsonl, PDFs to data/pdfs/.

python -m rag.fetch          -> 300 papers
python -m rag.fetch 1000     -> grow the corpus to 1,000 papers (papers you already have are kept)
"""
import json
import pathlib
import sys
import time

import arxiv
import requests  # uses certifi's certificates, so it works on python.org installs on macOS

QUERY = "cat:cs.CL OR cat:cs.IR OR cat:cs.LG"  # NLP, information retrieval, machine learning
DEFAULT_N = 300
PDF_DIR = pathlib.Path("data/pdfs")


def main():
    n_target = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = pathlib.Path("data/papers.jsonl")
    papers = {}
    if meta_path.exists():  # keep every paper we already have, so test questions stay valid
        for line in meta_path.open(encoding="utf-8"):
            p = json.loads(line)
            papers[p["id"]] = p
    print(f"already have {len(papers)} papers, growing to {n_target}")

    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)
    search = arxiv.Search(query=QUERY, max_results=n_target * 2,
                          sort_by=arxiv.SortCriterion.SubmittedDate)
    for r in client.results(search):
        if len(papers) >= n_target:
            break
        pid = r.get_short_id()
        if pid in papers:
            continue
        pdf = PDF_DIR / f"{pid}.pdf"
        if not pdf.exists():
            resp = requests.get(r.pdf_url, timeout=60,
                                headers={"User-Agent": "arxiv-rag research project"})
            resp.raise_for_status()
            pdf.write_bytes(resp.content)
            time.sleep(3)  # arXiv asks for polite, slow downloads
        papers[pid] = {
            "id": pid,
            "title": r.title,
            "abstract": r.summary,
            "authors": [a.name for a in r.authors],
            "published": r.published.date().isoformat(),
            "categories": r.categories,
            "url": r.entry_id,
        }
        print(f"{len(papers)}/{n_target}  {pid}  {r.title[:70]}")
        if len(papers) % 50 == 0:  # save progress so a crash loses little
            write(meta_path, papers)
    write(meta_path, papers)


def write(path, papers):
    with path.open("w", encoding="utf-8") as f:
        for p in papers.values():
            f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
