"""
ProductionRAGAssistant — the main orchestration class.

Pipeline: ingest_directory -> HybridRetriever.search -> CrossEncoderReranker.rerank
          -> grounded answer with source citations
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from ingestion.pipeline import ingest_directory
from retrieval.index import HybridRetriever
from retrieval.reranker import CrossEncoderReranker


@dataclass(slots=True)
class Citation:
    id: str
    source: str
    page: int | None
    snippet: str


@dataclass(slots=True)
class RAGAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)


class ProductionRAGAssistant:
    def __init__(self, docs_dir: Path):
        self.docs_dir = docs_dir
        logger.info(f"Ingesting documents from {docs_dir} ...")
        self.chunks = ingest_directory(docs_dir)
        logger.info(f"Ingested {len(self.chunks)} chunks")

        if not self.chunks:
            raise ValueError(f"No supported documents found in {docs_dir}")

        self.retriever = HybridRetriever(self.chunks)
        self.reranker = CrossEncoderReranker()

    def ask(self, question: str, top_k: int = 5) -> RAGAnswer:
        alpha = float(os.getenv("HYBRID_ALPHA", "0.55"))
        top_k_retrieve = int(os.getenv("TOP_K_RETRIEVE", "10"))

        retrieved = self.retriever.search(question, top_k=top_k_retrieve, alpha=alpha)
        reranked = self.reranker.rerank(question, retrieved, top_k=top_k)

        if not reranked:
            return RAGAnswer(
                answer="No grounded evidence found in the indexed documents for this question.",
                citations=[],
            )

        context_lines = [
            f"[{i+1}] ({item.chunk.source}, page {item.chunk.page or 'N/A'})\n{item.chunk.text[:400]}"
            for i, item in enumerate(reranked)
        ]
        answer = (
            f"Based on the indexed documents:\n\n"
            + "\n\n".join(context_lines)
            + "\n\n[Answer is extractive and grounded in the cited passages above.]"
        )

        citations = [
            Citation(
                id=item.chunk.chunk_id,
                source=item.chunk.source,
                page=item.chunk.page,
                snippet=item.chunk.text[:280],
            )
            for item in reranked
        ]
        return RAGAnswer(answer=answer, citations=citations)
