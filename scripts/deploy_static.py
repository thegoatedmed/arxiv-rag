"""Deploy the free browser-only demo to a static Hugging Face Space:
python scripts/deploy_static.py <hf-username>/arxiv-rag

Run scripts/export_static.py first, and set ANSWER_URL in static/app.js to your Worker URL.
Needs HF_TOKEN with write access. Static Spaces are free and never sleep.
"""
import os
import pathlib
import sys

from huggingface_hub import HfApi

SPACE_CARD = """---
title: arXiv RAG
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: static
short_description: Ask 1,000 recent AI papers, with cited answers
---

Semantic search over 1,000 recent arXiv AI papers, running in the browser, with cited answers.
Code, evaluation and results: https://github.com/thegoatedmed/arxiv-rag
"""


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        raise SystemExit("usage: python scripts/deploy_static.py <hf-username>/arxiv-rag")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN (a Write token) first.")
    if not pathlib.Path("static/data/embeddings.bin").exists():
        raise SystemExit("Run python scripts/export_static.py first.")
    if "YOUR-SUBDOMAIN" in pathlib.Path("static/app.js").read_text():
        raise SystemExit("Set ANSWER_URL in static/app.js to your Worker URL first.")

    repo_id = sys.argv[1]
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_file(path_or_fileobj=SPACE_CARD.encode(), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space")
    api.upload_folder(folder_path="static", repo_id=repo_id, repo_type="space",
                      commit_message="Deploy static arXiv RAG demo")
    user, name = repo_id.split("/")
    print(f"Done. Space: https://huggingface.co/spaces/{repo_id}")
    print(f"Direct page: https://{user.lower()}-{name.lower()}.static.hf.space")


if __name__ == "__main__":
    main()
