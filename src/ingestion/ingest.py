#import fitz  # PyMuPDF
import os
import json
import boto3
import re
import html
from collections import Counter
#import tempfile
import nltk
nltk.download('punkt_tab', quiet=True)
from llama_parse import LlamaParse
from nltk.tokenize import sent_tokenize
from dotenv import load_dotenv

load_dotenv()

# S3 configuration
S3_BUCKET = "financial-rag-documents-rd"
S3_PREFIX = "10k/"

import os
import re
from llama_parse import LlamaParse

llama_parser = LlamaParse(
    api_key=os.getenv("LLAMA_CLOUD_API_KEY"),
    result_type="markdown",
    user_prompt=(
        "This is a financial SEC 10-K filing. "
        "1. Extract all tables as clean, valid Markdown tables. "
        "2. Do NOT escape pipe characters with backslashes (never use '\\|'). "
        "3. Merge isolated dollar signs and numbers into a single column cell (e.g., '$10,266' instead of '$' and '10,266' in separate columns). "
        "4. Eliminate empty spacer columns and align headers directly over their numeric data."
    )
)


def download_pdfs_from_s3(local_dir="data/raw"):
    """
    Downloads all PDFs from S3 bucket to local directory.
    This replaces manually placing PDFs in data/raw/.
    In production, S3 is the source of truth for documents.
    """
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )

    os.makedirs(local_dir, exist_ok=True)

    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)

    if "Contents" not in response:
        print(f"No files found in s3://{S3_BUCKET}/{S3_PREFIX}")
        return []

    downloaded = []
    for obj in response["Contents"]:
        key = obj["Key"]
        if not key.endswith(".pdf"):
            continue

        filename = os.path.basename(key)
        local_path = os.path.join(local_dir, filename)

        print(f"Downloading s3://{S3_BUCKET}/{key} → {local_path}")
        s3.download_file(S3_BUCKET, key, local_path)
        downloaded.append(local_path)

    print(f"Downloaded {len(downloaded)} PDFs from S3")
    return downloaded


def parse_metadata_from_filename(filename):
    """
    Extracts company, doc_type, and year from filename like 'Allstate_10K_2025.pdf'
    """
    name = os.path.splitext(filename)[0]
    parts = name.split("_")

    return {
        "company": parts[0],
        "doc_type": parts[1],
        "year": int(parts[2])
    }

def clean_markdown_artifacts(text):
    if not text:
        return ""
    
    # 0. Decode HTML codes LlamaParse leaves behind (e.g., 'R&#x26;D' -> 'R&D')
    text = html.unescape(text)

    # 1. FIX THE ESCAPED PIPES (Crucial for Markdown tables!)
    # Handles both escaped pipes '\|' and literal '\\|' strings
    text = text.replace(r'\|', '|').replace(r'\\|', '|')
    
    # 2. Fix split percentage symbols (e.g., '10 $ %' -> '10%')
    text = re.sub(r'(\d+)\s*\$\s*%', r'\1%', text)
    
    # 3. Fix split currency symbols (e.g., '$ 34,550' -> '$34,550')
    text = re.sub(r'\$\s+(\d+)', r'$\1', text)
    
    # 4. Clean up excessive whitespace inside table cells
    text = re.sub(r' +\|', ' |', text)
    
    return text

def is_page_header_footer(text):
    """
    Detects running headers/footers like 'Apple Inc. | 2025 Form 10-K | 25' —
    short lines matching a company/filing/page-number pattern that repeat
    structurally across pages, even though the page number makes each one
    technically a unique string.
    """
    text = text.strip()
    # Matches things like "Apple Inc. | 2025 Form 10-K | 25"
    if re.fullmatch(r'.{1,40}\|\s*\d{4}\s*Form\s*10-K(\s*\|\s*\d+)?', text):
        return True
    return False

def should_keep_block(text, heading):
    text = text.strip()
    header = (heading or "").strip()

    if text in ["NO_CONTENT_HERE", "```markdown", "```", ""]:
        return False

    if is_page_header_footer(text):
        return False

    clean_text_alpha = "".join(ch for ch in text if ch.isalnum()).lower()
    clean_header_alpha = "".join(ch for ch in header if ch.isalnum()).lower()

    if clean_text_alpha == clean_header_alpha and clean_text_alpha != "":
        return False

    return True

def remove_repeated_boilerplate(chunks, max_repeats=3):
    """
    Removes chunks whose exact text repeats more than max_repeats times
    across the whole dataset — a strong signal of running page headers/
    footers (which repeat identically on nearly every page) rather than
    real, unique financial content.
    """
    text_counts = Counter(c["text"].strip() for c in chunks)
    return [c for c in chunks if text_counts[c["text"].strip()] <= max_repeats]

def extract_text_from_pdf(pdf_path):
    """
    Uses LlamaParse to extract structured blocks per page.
    Tables are kept intact (never sentence-split later).
    Each block carries the most recent heading as context.
    Only the last 1-2 sentences of prose immediately before a table
    get merged into that table's chunk — the rest of the prose still
    gets flushed as its own separate chunk, but the lead-in itself is
    NOT duplicated as a standalone chunk.
    """
    filename = os.path.basename(pdf_path)
    metadata = parse_metadata_from_filename(filename)

    result = llama_parser.get_json_result(pdf_path)
    parsed_pages = result[0]["pages"]

    pages = []

    for page_data in parsed_pages:
        blocks = []
        current_heading = None
        prose_buffer = []

        for item in page_data["items"]:
            cleaned_markdown = clean_markdown_artifacts(item["md"])

            if item["type"] == "heading":
                if prose_buffer:
                    prose_text = "\n".join(prose_buffer).strip()
                    if should_keep_block(prose_text, current_heading):
                        blocks.append({
                            "type": "prose",
                            "heading": current_heading,
                            "text": prose_text
                        })
                    prose_buffer = []

                current_heading = cleaned_markdown.lstrip("#").strip()
                prose_buffer.append(cleaned_markdown)

            elif item["type"] == "table":
                lead_in_context = ""

                if prose_buffer:
                    full_prose = "\n".join(prose_buffer).strip()
                    sentences = sent_tokenize(full_prose)

                    if sentences:
                        # Only the last 1-2 sentences become the table's lead-in
                        lead_in_context = " ".join(sentences[-2:]) + "\n\n"

                        # If there's MORE than just that lead-in, flush the
                        # remainder as its own prose chunk (avoids losing content
                        # from earlier in the buffer, without duplicating the
                        # lead-in itself)
                        remainder_sentences = sentences[:-2]
                        if remainder_sentences:
                            remainder_text = " ".join(remainder_sentences).strip()
                            if should_keep_block(remainder_text, current_heading):
                                blocks.append({
                                    "type": "prose",
                                    "heading": current_heading,
                                    "text": remainder_text
                                })

                    prose_buffer = []

                table_text_with_context = f"{lead_in_context}{cleaned_markdown}"

                if should_keep_block(table_text_with_context, current_heading):
                    blocks.append({
                        "type": "table",
                        "heading": current_heading,
                        "text": table_text_with_context
                    })

            else:  # "text"
                prose_buffer.append(cleaned_markdown)

        # Catch remaining trailing prose at the end of the page
        if prose_buffer:
            prose_text = "\n".join(prose_buffer).strip()
            if should_keep_block(prose_text, current_heading):
                blocks.append({
                    "type": "prose",
                    "heading": current_heading,
                    "text": prose_text
                })

        pages.append({
            "blocks": blocks,
            "page_number": page_data["page"],
            "source": filename,
            "company": metadata["company"],
            "doc_type": metadata["doc_type"],
            "year": metadata["year"]
        })

    print(f"Extracted {len(pages)} pages from {filename}")
    return pages


def chunk_text(pages, max_words=800, overlap_sentences=3):
    """
    Table blocks are kept whole (never sentence-split).
    Prose blocks are sentence-tokenized and chunked by word count, as before.
    Every chunk carries the heading it fell under, when available.
    """
    chunks = []

    for page in pages:
        for block in page["blocks"]:

            # Tables: always their own chunk, untouched
            if block["type"] == "table":
                chunks.append({
                    "text": block["text"],
                    "heading": block["heading"],
                    "page_number": page["page_number"],
                    "source": page["source"],
                    "company": page["company"],
                    "doc_type": page["doc_type"],
                    "year": page["year"],
                    "chunk_type": "table"
                })
                continue

            # Prose: sentence-tokenize and chunk by word count
            sentences = sent_tokenize(block["text"])
            current_sentences = []
            current_word_count = 0

            for sentence in sentences:
                sentence_words = len(sentence.split())
                
                if current_word_count + sentence_words > max_words and current_sentences:
                    chunks.append({
                        "text": " ".join(current_sentences),
                        "heading": block["heading"],
                        "page_number": page["page_number"],
                        "source": page["source"],
                        "company": page["company"],
                        "doc_type": page["doc_type"],
                        "year": page["year"],
                        "chunk_type": "prose"
                    })
                    
                    current_sentences = current_sentences[-overlap_sentences:]
                    current_word_count = sum(len(s.split()) for s in current_sentences)

                current_sentences.append(sentence)
                current_word_count += sentence_words

            if current_sentences:
                chunks.append({
                    "text": " ".join(current_sentences),
                    "heading": block["heading"],
                    "page_number": page["page_number"],
                    "source": page["source"],
                    "company": page["company"],
                    "doc_type": page["doc_type"],
                    "year": page["year"],
                    "chunk_type": "prose"
                })

    print(f"Created {len(chunks)} chunks")
    return chunks


def save_chunks(chunks, output_path):
    """
    Saves pre-cleaned chunks to a JSON file.
    Assumes filtering was already handled during extraction.
    """

    # Save the cleaned chunks
    with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(chunks)} chunks to {output_path}.")

    # Print the preview 
    if chunks:
        first = chunks[0]
        print("\n--- Preview of first chunk ---")
        print(f"Company: {first.get('company', 'N/A')}")
        print(f"Source: {first.get('source', 'N/A')}")
        print(f"Page: {first.get('page_number', 'N/A')}")
        print(f"Text preview: {first.get('text', '')[:100]}...")


if __name__ == "__main__":
    print("Step 0: Downloading PDFs from S3...")
    pdf_files = download_pdfs_from_s3("data/raw")

    if not pdf_files:
        print("No PDFs downloaded, exiting.")
        exit(1)

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"\nProcessing {os.path.basename(pdf_path)}...")
        pages = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(pages)
        all_chunks.extend(chunks)

    print(f"\nTotal chunks across all documents: {len(all_chunks)}")

    all_chunks = remove_repeated_boilerplate(all_chunks)
    print(f"After removing repeated boilerplate: {len(all_chunks)} chunks remain")

    save_chunks(all_chunks, "data/processed/all_10K_chunks.json")


