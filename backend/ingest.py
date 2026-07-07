"""Load PDF / Word files from data/, chunk them, embed them, and store them in
the local vector database.

Run this once (and again whenever your documents change):
    python ingest.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from pypdf import PdfReader
from docx import Document as DocxDocument

import config
from rag import embed_texts, get_collection


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


READERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt, ".md": read_txt}


def chunk_text(text: str) -> List[str]:
    """Simple character-based chunking with overlap."""
    text = " ".join(text.split())  # collapse whitespace
    if not text:
        return []
    size, overlap = config.CHUNK_SIZE, config.CHUNK_OVERLAP
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def main() -> None:
    config.require_api_key()
    data_dir = config.DATA_DIR
    data_dir.mkdir(exist_ok=True)

    files = [p for p in data_dir.rglob("*") if p.suffix.lower() in READERS]
    if not files:
        print(f"No documents found in {data_dir}.")
        print("Drop your PDF / Word / txt files there, then run this again.")
        sys.exit(0)

    # Fresh start so re-running always reflects the current files.
    collection = get_collection()
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    total_chunks = 0
    for path in files:
        print(f"Reading {path.name} ...", end=" ")
        try:
            raw = READERS[path.suffix.lower()](path)
        except Exception as e:  # noqa: BLE001
            print(f"SKIPPED ({e})")
            continue
        chunks = chunk_text(raw)
        if not chunks:
            print("no text extracted, skipped")
            continue

        # Embed in batches to stay within request limits.
        BATCH = 50
        for b in range(0, len(chunks), BATCH):
            batch = chunks[b : b + BATCH]
            vectors = embed_texts(batch, is_query=False)
            ids = [f"{path.name}-{b + i}" for i in range(len(batch))]
            metas = [{"source": path.name} for _ in batch]
            collection.add(ids=ids, embeddings=vectors, documents=batch, metadatas=metas)
        total_chunks += len(chunks)
        print(f"{len(chunks)} chunks")

    print(f"\nDone. {total_chunks} chunks from {len(files)} file(s) are now searchable.")


if __name__ == "__main__":
    main()
