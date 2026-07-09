FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK sentence tokenizer so it doesn't try to download at runtime
RUN python -c "import nltk; nltk.download('punkt_tab')"

# Only copy source code — no local data needed since:
# - documents live in S3 (ingest.py only runs manually, not in the API container)
# - embeddings live in Pinecone
COPY src/ ./src/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]