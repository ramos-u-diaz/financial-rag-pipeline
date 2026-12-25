# API container: FastAPI + LangGraph agent
FROM python:3.12-slim

WORKDIR /app

# Packages are installed before the code is copied, so code changes don't reinstall them
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Bake the models into the image so the container starts without downloading them
ENV HF_HOME=/app/models
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

# Keyword search (BM25) builds its index from this file; embeddings live in Pinecone
COPY data/processed/all_10K_chunks.json ./data/processed/
COPY src/ ./src/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
