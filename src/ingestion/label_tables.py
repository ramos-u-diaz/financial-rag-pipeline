"""
Adds a short AI-written "context" note to every table chunk, saying which part
of the business the table covers. Without it, two tables with the same row names
(e.g. one segment vs the whole company) look identical to the model answering.

Run from the project root, after ingest.py:
    python -m src.ingestion.label_tables

Tables that already have a note are skipped, so it is safe to stop and re-run.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CHUNKS_PATH = "data/processed/all_10K_chunks.json"
PDF_DIR = "data/raw"
PAGES_BEFORE = 2         # section titles often appear a page or two before the table
MAX_CHARS_PER_PAGE = 6000
MAX_TABLE_CHARS = 4000
SAVE_EVERY = 50

LABEL_SYSTEM_PROMPT = """You label tables from a 10-K filing so a reader who sees only the table knows exactly what it covers.
Using the surrounding pages, write 1-2 sentences saying: what the table shows, which part of the business it covers (whole company, a group of segments, one segment, or one product line, using the filing's own names), and what is included or excluded if stated.
Do not repeat numbers. Do not guess: if the scope is not clear from the pages, say what the table shows and stop."""


def label_table(client, chunk, pdf_pages):
    page = int(chunk["page_number"])
    first = max(1, page - PAGES_BEFORE)
    surrounding = "\n\n".join(
        f"[Page {n}]\n{pdf_pages[n - 1][:MAX_CHARS_PER_PAGE]}" for n in range(first, page + 1)
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": LABEL_SYSTEM_PROMPT},
            {"role": "user", "content": f"{surrounding}\n\nTable from page {page}:\n{chunk['text'][:MAX_TABLE_CHARS]}"},
        ],
    )
    return response.choices[0].message.content.strip(), response.usage


def save(chunks):
    temp_path = CHUNKS_PATH + ".tmp"  # write fully first, so a crash can't leave half a file
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    os.replace(temp_path, CHUNKS_PATH)


def main():
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    todo = [c for c in chunks if c["chunk_type"] == "table" and not c.get("context")]
    print(f"{len(todo)} tables to label")

    pdfs = {
        source: [page.get_text() for page in fitz.open(os.path.join(PDF_DIR, source))]
        for source in {c["source"] for c in todo}
    }
    client = OpenAI(max_retries=8)  # waits and retries if OpenAI's rate limit is hit
    tokens_in = tokens_out = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(label_table, client, c, pdfs[c["source"]]): c for c in todo}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                futures[future]["context"], usage = future.result()
                tokens_in += usage.prompt_tokens
                tokens_out += usage.completion_tokens
                if done % SAVE_EVERY == 0:
                    save(chunks)
                    print(f"Labeled {done}/{len(todo)}")
        finally:
            pool.shutdown(cancel_futures=True)
            save(chunks)

    print(f"Done. Tokens used: {tokens_in:,} in, {tokens_out:,} out")


if __name__ == "__main__":
    main()
