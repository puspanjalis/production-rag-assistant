"""
Ingestion pipeline: scan a directory, load every supported document,
chunk it, and return a flat list of DocumentChunks ready for indexing.
"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from ingestion.chunker import chunk_text
from ingestion.loaders import load_document
from ingestion.types import DocumentChunk

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst"}


def ingest_directory(path: Path) -> list[DocumentChunk]:
    """
    Recursively ingest all supported documents under `path`.

    Failures per file are logged and skipped — a single corrupt file
    does not abort the whole pipeline.
    """
    chunks: list[DocumentChunk] = []
    files = [f for f in sorted(path.rglob("*")) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not files:
        logger.warning(f"No supported documents found in {path}")
        return chunks

    logger.info(f"Ingesting {len(files)} file(s) from {path}")

    for file in files:
        try:
            for text, page in load_document(file):
                new_chunks = chunk_text(text=text, source=file.name, page=page)
                chunks.extend(new_chunks)
            logger.info(f"  {file.name}: {sum(1 for _ in load_document(file))} page(s) -> {len(chunks)} chunks total")
        except Exception as exc:
            logger.error(f"  Skipping {file.name}: {exc}")

    logger.info(f"Ingestion complete: {len(chunks)} total chunks from {len(files)} file(s)")
    return chunks
