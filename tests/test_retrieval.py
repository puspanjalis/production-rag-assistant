"""
Unit tests for the hybrid retrieval pipeline.
"""
from pathlib import Path

from app.rag_service import ProductionRAGAssistant

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_grounded_answer_includes_citations() -> None:
    rag = ProductionRAGAssistant(DATA_DIR)
    response = rag.ask("What is the incident response SLA?")
    assert response.citations, "Expected at least one citation"
    assert any(c.source == "operations_handbook.md" for c in response.citations)
    assert "grounded" in response.answer.lower()


def test_retrieval_returns_correct_source_for_security_query() -> None:
    rag = ProductionRAGAssistant(DATA_DIR)
    response = rag.ask("What is recommended for sensitive workloads?")
    sources = {c.source for c in response.citations}
    assert "security_guidelines.md" in sources


def test_bm25_and_vector_scores_are_present() -> None:
    from ingestion.pipeline import ingest_directory
    from retrieval.index import HybridRetriever

    chunks = ingest_directory(DATA_DIR)
    retriever = HybridRetriever(chunks)
    results = retriever.search("incident response", top_k=3)
    assert results, "Expected search results"
    for r in results:
        assert r.bm25_score >= 0
        assert r.vector_score >= 0
        assert 0.0 <= r.hybrid_score <= 1.0
