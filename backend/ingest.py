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
from rag import embed_texts, save_store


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

    # Collect every chunk across all files, then embed and save once.
    all_chunks: List[str] = []
    all_sources: List[str] = []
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
        all_chunks.extend(chunks)
        all_sources.extend([path.name] * len(chunks))
        print(f"{len(chunks)} chunks")

    if not all_chunks:
        print("\nNo readable text found. Nothing was indexed.")
        sys.exit(0)

    # Embed in batches to stay within request limits.
    print(f"\nEmbedding {len(all_chunks)} chunks ...")
    vectors: List[List[float]] = []
    BATCH = 50
    for b in range(0, len(all_chunks), BATCH):
        vectors.extend(embed_texts(all_chunks[b : b + BATCH], is_query=False))

    save_store(vectors, all_chunks, all_sources)
    print(f"Done. {len(all_chunks)} chunks from {len(files)} file(s) are now searchable.")


if __name__ == "__main__":
    main()
