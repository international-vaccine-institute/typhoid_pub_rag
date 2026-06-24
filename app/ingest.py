import os
import re
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import chromadb
import pdfplumber
from google import genai
from google.genai import types
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/vectordb")
PDF_DIR = os.getenv("PDF_DIR", "./data/pdfs")
METADATA_CSV = os.getenv("METADATA_CSV", "./data/publications_metadata.csv")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

_genai_client = genai.Client(api_key=GOOGLE_API_KEY)
EMBED_MODEL = "gemini-embedding-2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
COLLECTION_NAME = "typhoid_docs"


def load_metadata(csv_path: str) -> dict:
    df = pd.read_csv(csv_path, encoding="utf-8")
    metadata_map = {}
    for _, row in df.iterrows():
        for col in ("filename_original", "filename_recommended", "extracted_file"):
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                metadata_map[str(val).strip()] = row.to_dict()
    return metadata_map


def _extract_pypdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(parts)


def _extract_pdfplumber(pdf_path: str) -> str:
    parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
    return "\n".join(parts)


def extract_text(pdf_path: str) -> str:
    """Extract text using both pypdf and pdfplumber, return the longer result."""
    try:
        text_pypdf = _extract_pypdf(pdf_path)
    except Exception:
        text_pypdf = ""

    try:
        text_plumber = _extract_pdfplumber(pdf_path)
    except Exception:
        text_plumber = ""

    if len(text_plumber) >= len(text_pypdf):
        return text_plumber
    return text_pypdf


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    # Split on whitespace boundaries
    words = re.split(r"(\s+)", text)
    tokens = []
    for w in words:
        if w.strip():
            tokens.append(w)

    chunks = []
    start = 0
    while start < len(tokens):
        end = start
        length = 0
        while end < len(tokens) and length + len(tokens[end]) + 1 <= size:
            length += len(tokens[end]) + 1
            end += 1
        if end == start:
            end = start + 1
        chunks.append(" ".join(tokens[start:end]))
        # advance by (end - start) minus overlap words
        step = max(1, end - start - overlap)
        start += step
    return chunks


def _embed_one(indexed_text: tuple[int, str]) -> tuple[int, list[float]]:
    idx, text = indexed_text
    result = _genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return idx, result.embeddings[0].values


def get_embeddings(texts: list[str], max_workers: int = 10) -> list[list[float]]:
    embeddings = [None] * len(texts)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_embed_one, (i, t)): i for i, t in enumerate(texts)}
        for future in as_completed(futures):
            idx, vector = future.result()
            embeddings[idx] = vector
    return embeddings


def chunk_list(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]


def clean_metadata(d: dict) -> dict:
    """ChromaDB requires string/int/float/bool values in metadata."""
    cleaned = {}
    for k, v in d.items():
        if pd.isna(v) if isinstance(v, float) else False:
            cleaned[k] = ""
        elif v is None or (isinstance(v, float) and pd.isna(v)):
            cleaned[k] = ""
        else:
            cleaned[k] = str(v)
    return cleaned


def main():
    print(f"Loading metadata from: {METADATA_CSV}")
    metadata_map = load_metadata(METADATA_CSV)
    print(f"  Loaded metadata for {len(metadata_map)} filenames")

    print(f"Connecting to ChromaDB at: {CHROMA_DB_PATH}")
    client_chroma = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client_chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDF files in {PDF_DIR}")

    for pdf_file in pdf_files:
        pdf_path = os.path.join(PDF_DIR, pdf_file)
        print(f"\nProcessing: {pdf_file}")

        # Match filename against metadata
        row_meta = metadata_map.get(pdf_file, {})
        if not row_meta:
            print(f"  No metadata match for {pdf_file}")

        # Extract text
        try:
            text = extract_text(pdf_path)
        except Exception as e:
            print(f"  Error reading PDF: {e}")
            continue

        if not text.strip():
            print(f"  No text extracted, skipping")
            continue

        # Chunk text
        chunks = chunk_text(text)
        print(f"  Extracted {len(chunks)} chunks")

        # Build chunk metadata
        base_meta = clean_metadata(row_meta) if row_meta else {}
        base_meta["source_file"] = pdf_file
        base_meta["source_path"] = pdf_path

        # Generate stable IDs based on file + chunk index
        file_hash = hashlib.md5(pdf_file.encode()).hexdigest()[:8]
        ids = [f"{file_hash}_chunk{i}" for i in range(len(chunks))]
        metadatas = [{**base_meta, "chunk_index": str(i)} for i in range(len(chunks))]

        # Check which chunks already exist
        existing = collection.get(ids=ids, include=[])
        existing_ids = set(existing["ids"])
        new_indices = [i for i, id_ in enumerate(ids) if id_ not in existing_ids]

        if not new_indices:
            print(f"  All chunks already indexed, skipping")
            continue

        new_chunks = [chunks[i] for i in new_indices]
        new_ids = [ids[i] for i in new_indices]
        new_metas = [metadatas[i] for i in new_indices]

        print(f"  Embedding {len(new_chunks)} new chunks ...")

        # Embed in batches of 100 (Gemini API limit)
        all_embeddings = []
        for batch in chunk_list(new_chunks, 100):
            embeddings = get_embeddings(batch)
            all_embeddings.extend(embeddings)

        # Upsert into ChromaDB
        collection.upsert(
            ids=new_ids,
            embeddings=all_embeddings,
            documents=new_chunks,
            metadatas=new_metas,
        )
        print(f"  Stored {len(new_ids)} chunks in ChromaDB")

    total = collection.count()
    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {total} chunks.")


if __name__ == "__main__":
    main()
