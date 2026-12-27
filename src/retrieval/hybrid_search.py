import json
import os
import re
from rank_bm25 import BM25Okapi

CHUNKS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "all_10K_chunks.json"
)

_chunks = None
_bm25 = None


def _tokenize(text):
    """
    Lowercase + strip commas inside numbers so '$34,550' and '34550' tokenize
    the same way. Keeps $ and % attached since they carry meaning in financial text,
    and keeps 'R&D' or 'S&P' as one word.
    """
    text = text.lower()
    text = re.sub(r'(?<=\d),(?=\d)', '', text)  # 34,550 -> 34550
    return re.findall(r'[a-z0-9$%.]+(?:&[a-z0-9$%.]+)*', text)


def _load_corpus():
    global _chunks, _bm25
    if _bm25 is not None:
        return
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        _chunks = json.load(f)
    tokenized = [_tokenize(c["text"]) for c in _chunks]
    _bm25 = BM25Okapi(tokenized)
    print(f"[hybrid_search] BM25 index built over {len(_chunks)} chunks")


def add_table_context(chunks):
    """Attaches the notes written by label_tables.py. Chunk IDs are positions in the chunk file."""
    _load_corpus()
    for chunk in chunks:
        chunk["context"] = _chunks[int(chunk["id"].split("_")[1])].get("context")
    return chunks


def bm25_search(query, top_k=15, company=None):
    _load_corpus()
    scores = _bm25.get_scores(_tokenize(query))

    results = []
    for i, chunk in enumerate(_chunks):
        if company and chunk["company"] != company:
            continue
        results.append({
            "id": f"chunk_{i}",
            "text": chunk["text"],
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "company": chunk["company"],
            "chunk_type": chunk.get("chunk_type", "prose"),
            "bm25_score": float(scores[i])
        })

    results.sort(key=lambda x: x["bm25_score"], reverse=True)
    return results[:top_k]


def reciprocal_rank_fusion(vector_results, bm25_results, k=60, top_k=15):
    """
    Standard RRF: score(doc) = sum over lists of 1 / (k + rank_in_list).
    k=60 is the commonly used default (dampens the impact of rank 1 vs rank 2
    without needing to normalize wildly different score scales between
    cosine similarity and BM25 — that's the whole point of RRF over
    weighted-average fusion).
    """
    scores = {}
    lookup = {}

    for rank, item in enumerate(vector_results):
        scores[item["id"]] = scores.get(item["id"], 0) + 1.0 / (k + rank)
        lookup[item["id"]] = item

    for rank, item in enumerate(bm25_results):
        scores[item["id"]] = scores.get(item["id"], 0) + 1.0 / (k + rank)
        lookup.setdefault(item["id"], item)

    fused = [dict(lookup[cid], rrf_score=score) for cid, score in scores.items()]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]