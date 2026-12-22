# arXiv RAG API. Build after running fetch, chunk and dense locally, because the image
# bakes in data/chunks.jsonl and the index/ folder (the PDFs are left out).
#   docker build -t arxiv-rag .
#   docker run -p 7860:7860 -e GROQ_API_KEY=$GROQ_API_KEY arxiv-rag
FROM python:3.12-slim

# Hugging Face Spaces runs containers as user 1000, so build everything as that user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/app/.cache \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch first: the default wheel bundles CUDA and is several GB bigger
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# download both models at build time so the first request isn't slow
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"
# the models are now in the image, so never call the Hub at runtime (faster start, no rate limits)
ENV HF_HUB_OFFLINE=1

COPY --chown=user rag/ rag/
COPY --chown=user data/chunks.jsonl data/chunks.jsonl
COPY --chown=user index/ index/

EXPOSE 7860
CMD ["sh", "-c", "uvicorn rag.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
