"""Download recent arXiv AI papers: metadata to data/papers.jsonl, PDFs to data/pdfs/."""
import json
import pathlib
import time

import arxiv
import requests  # uses certifi's certificates, so it works on python.org installs on macOS

QUERY = "cat:cs.CL OR cat:cs.IR OR cat:cs.LG"  # NLP, information retrieval, machine learning
N_PAPERS = 300                                  # start small; raise later
PDF_DIR = pathlib.Path("data/pdfs")


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)
    search = arxiv.Search(query=QUERY, max_results=N_PAPERS,
                          sort_by=arxiv.SortCriterion.SubmittedDate)

    with open("data/papers.jsonl", "w", encoding="utf-8") as meta:
        for n, r in enumerate(client.results(search), 1):
            pid = r.get_short_id()
            pdf = PDF_DIR / f"{pid}.pdf"
            if not pdf.exists():
                resp = requests.get(r.pdf_url, timeout=60,
                                    headers={"User-Agent": "arxiv-rag research project"})
                resp.raise_for_status()
                pdf.write_bytes(resp.content)
                time.sleep(3)  # arXiv asks for polite, slow downloads
            meta.write(json.dumps({
                "id": pid,
                "title": r.title,
                "abstract": r.summary,
                "authors": [a.name for a in r.authors],
                "published": r.published.date().isoformat(),
                "categories": r.categories,
                "url": r.entry_id,
            }) + "\n")
            print(f"{n}/{N_PAPERS}  {pid}  {r.title[:70]}")


if __name__ == "__main__":
    main()
