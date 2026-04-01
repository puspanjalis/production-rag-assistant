"""
Typed request / response schemas for the RAG API.
Replaces raw Form() inputs with validated Pydantic models.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------- Ingest ----------

class ReindexResponse(BaseModel):
    status: str
    chunks: int


class UploadResponse(BaseModel):
    status: str
    file: str


# ---------- Query ----------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          description="Natural language question about indexed documents")
    top_k: int = Field(5, ge=1, le=20, description="Number of passages to return after reranking")


class CitationSchema(BaseModel):
    id: str
    source: str
    page: Optional[int] = None
    snippet: str = Field(..., description="First 280 characters of the matched chunk")


class AskResponse(BaseModel):
    answer: str
    citations: List[CitationSchema]
