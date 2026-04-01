"""
FastAPI application.

Endpoints
---------
POST /upload   — save an uploaded document to data/
POST /reindex  — rebuild hybrid index from all files in data/
POST /ask      — answer a question with citations
GET  /health   — liveness probe
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.models import AskRequest, AskResponse, CitationSchema, ReindexResponse, UploadResponse
from app.rag_service import ProductionRAGAssistant

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
DATA.mkdir(parents=True, exist_ok=True)

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst"}

app = FastAPI(
    title="Production RAG Assistant",
    description=(
        "Domain-specific Ask-My-Docs system with hybrid retrieval "
        "(BM25 + TF-IDF cosine), cross-encoder reranking, and grounded citations."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_assistant: ProductionRAGAssistant | None = None


def _get_assistant() -> ProductionRAGAssistant:
    global _assistant
    if _assistant is None:
        raise HTTPException(
            status_code=503,
            detail="Index is empty. Upload documents and call POST /reindex first.",
        )
    return _assistant


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(SUPPORTED)}",
        )
    target = DATA / file.filename
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    logger.info(f"Uploaded: {file.filename}")
    return UploadResponse(status="uploaded", file=file.filename)


@app.post("/reindex", response_model=ReindexResponse)
def reindex() -> ReindexResponse:
    global _assistant
    try:
        _assistant = ProductionRAGAssistant(DATA)
        logger.info(f"Reindexed: {len(_assistant.chunks)} chunks")
        return ReindexResponse(status="indexed", chunks=len(_assistant.chunks))
    except Exception as exc:
        logger.error(f"Reindex failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    assistant = _get_assistant()
    result = assistant.ask(request.question, top_k=request.top_k)
    return AskResponse(
        answer=result.answer,
        citations=[
            CitationSchema(
                id=c.id, source=c.source, page=c.page, snippet=c.snippet
            )
            for c in result.citations
        ],
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "index_ready": _assistant is not None,
        "chunks": len(_assistant.chunks) if _assistant else 0,
    }
