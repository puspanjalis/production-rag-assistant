"""
Integration tests for the RAG answer pipeline.
Tests ProductionRAGAssistant directly (not the deprecated core/rag_engine.py).
"""
from pathlib import Path

from app.rag_service import ProductionRAGAssistant


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _build_assistant() -> ProductionRAGAssistant:
    return ProductionRAGAssistant(DATA_DIR)


def test_answer_returns_citations() -> None:
    rag = _build_assistant()
    result = rag.ask("What is the mitigation timeline for P1 incidents?")
    assert result.citations, "Expected at least one citation"
    assert any("4 hours" in c.snippet or "4 hours" in result.answer for c in result.citations)


def test_answer_is_grounded() -> None:
    rag = _build_assistant()
    result = rag.ask("What encryption is used for data at rest?")
    assert result.citations, "Expected citations for encryption question"
    assert any(c.source == "security_guidelines.md" for c in result.citations)


def test_unknown_question_returns_gracefully() -> None:
    rag = _build_assistant()
    result = rag.ask("What is the capital of Neptune?")
    # Should not raise — should return an answer (possibly no citations)
    assert isinstance(result.answer, str)
    assert len(result.answer) > 0
