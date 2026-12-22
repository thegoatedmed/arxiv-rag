"""Deploy the app to a Hugging Face Docker Space: python scripts/deploy_space.py <hf-username>/arxiv-rag

Needs HF_TOKEN with write access and GROQ_API_KEY in the environment. Uploads the code, the
Dockerfile, data/chunks.jsonl and index/, and stores GROQ_API_KEY as a Space secret (never in the files).
Hugging Face then builds the Dockerfile; watch the build on the Space's page.
"""
import os
import sys

from huggingface_hub import HfApi

SPACE_CARD = """---
title: arXiv RAG
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
short_description: Ask 1,000 recent AI papers, with cited answers
---

Search and cited answers over 1,000 recent arXiv AI papers.
Code, evaluation and results: https://github.com/thegoatedmed/arxiv-rag
"""


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        raise SystemExit("usage: python scripts/deploy_space.py <hf-username>/arxiv-rag")
    repo_id = sys.argv[1]
    for var in ("HF_TOKEN", "GROQ_API_KEY"):
        if not os.environ.get(var):
            raise SystemExit(f"Set {var} first.")

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(repo_id, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])
    api.upload_file(path_or_fileobj=SPACE_CARD.encode(), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space")
    api.upload_folder(
        folder_path=".", repo_id=repo_id, repo_type="space",
        allow_patterns=["Dockerfile", ".dockerignore", "requirements.txt", "rag/*",
                        "data/chunks.jsonl", "index/**"],
        ignore_patterns=["**/__pycache__/**"],
        commit_message="Deploy arXiv RAG",
    )
    print(f"Uploaded. Build progress: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
