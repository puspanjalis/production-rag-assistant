# production-rag-assistant

A production-grade, domain-specific **Ask My Docs** system that answers questions from uploaded documents with grounded, cited responses.

Built to demonstrate the gap between a RAG demo and a production system — with hybrid retrieval, cross-encoder reranking, citation tracing, and CI-based quality gates.

---

## Architecture

```
Documents (PDF, DOCX, MD, TXT)
           │
           ▼
  ┌─────────────────┐
  │    Ingestion    │
  │  load → chunk  │  700 chars, 120 overlap, per-file error handling
  └────────┬────────┘
           │
     ┌─────┴──────┐
     │            │
     ▼            ▼
  BM25Okapi    TF-IDF Cosine
  (sparse)     (dense proxy)
     │            │
     └─────┬──────┘
           │  Linear fusion (alpha=0.55)
           │  min-max normalised scores
           ▼
  Cross-Encoder Reranker
  ms-marco-MiniLM-L-6-v2
  (or token-overlap fallback)
           │
           ▼
  Grounded answer with [N] citations
  (extractive, source-traced)
           │
           ▼
  FastAPI backend ──► Streamlit UI
```

---

## Retrieval Flow

| Stage | Method | Output |
|---|---|---|
| Sparse retrieval | BM25Okapi (rank-bm25) | top-10 candidates |
| Dense retrieval | TF-IDF cosine (pure Python) | top-10 candidates |
| Fusion | Linear interpolation, min-max norm | merged ranked list |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 | top-5 passages |
| Answer | Extractive, citation-grounded | answer + citations |

> **Note on dense retrieval:** The current vector scorer uses TF-IDF cosine — a zero-dependency approximation that runs without GPU or API keys. To upgrade to real dense embeddings, swap `_tfidf_cosine` in `retrieval/index.py` with sentence-transformers or OpenAI embeddings. The rest of the pipeline is embedding-model agnostic.

---

## Evaluation Metrics

Evaluated on a held-out QA dataset in `eval/eval_dataset.json`.

| Metric | Threshold | Method |
|---|---|---|
| Retrieval Recall | ≥ 0.80 | Correct source appears in top-k citations |
| Grounded Answer Score | ≥ 0.70 | All must-contain tokens appear in the answer |

The CI pipeline (`eval.yml`) **fails** the merge if either metric drops below threshold.

---

## Sample Grounded Answers

**Q: What is the incident response SLA for P1 incidents?**

> Based on the indexed documents:
>
> [1] (operations_handbook.md, page N/A)
> Incident response SLA requires triage within 15 minutes and mitigation started within 4 hours for P1 incidents. Postmortems should be completed within 5 business days.
>
> [Answer is extractive and grounded in the cited passages above.]

**Citations:** `operations_handbook.md` — chunk `operations_handbook.md:0:0`

---

## Failure Cases and Mitigations

| Failure | Root cause | Mitigation |
|---|---|---|
| No citations returned | Query terms absent from all chunks | Lower `TOP_K_RETRIEVE`, tune `HYBRID_ALPHA` toward BM25 |
| Wrong source cited | Lexical overlap without semantic match | Upgrade `_tfidf_cosine` to real dense embeddings |
| Eval gate flaps | Eval dataset too small | Expand `eval_dataset.json` to 20+ samples |
| Reranker not loading | `sentence-transformers` not installed | Falls back to token-overlap reranking automatically |
| Index empty on startup | `/reindex` not called after upload | Call `POST /reindex` or add startup auto-index |
| Chunking splits mid-sentence | Character-boundary chunking | Switch to spaCy sentence splitter in `chunker.py` |

---

## Quick Start

```bash
git clone https://github.com/puspanjalis/production-rag-assistant
cd production-rag-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Start API
uvicorn api.main:app --reload

# Start UI (separate terminal)
streamlit run app/streamlit_app.py
```

Then open `http://localhost:8501`, upload your documents, click **Upload & Index**, and start asking questions.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/upload` | POST | Upload a document (PDF, DOCX, MD, TXT) |
| `/reindex` | POST | Rebuild hybrid index from all files in `data/` |
| `/ask` | POST | Ask a question; returns answer + citations |
| `/health` | GET | Liveness probe; reports index readiness |

**POST /ask — request body:**
```json
{
  "question": "What is the incident response SLA?",
  "top_k": 5
}
```

**POST /ask — response:**
```json
{
  "answer": "Based on the indexed documents: ...",
  "citations": [
    {
      "id": "operations_handbook.md:0:0",
      "source": "operations_handbook.md",
      "page": null,
      "snippet": "Incident response SLA requires triage within 15 minutes..."
    }
  ]
}
```

---

## Repo Structure

```
production-rag-assistant/
├── api/
│   ├── main.py              # FastAPI app (upload, reindex, ask, health)
│   └── models.py            # Pydantic request/response schemas
├── app/
│   ├── rag_service.py       # ProductionRAGAssistant orchestrator
│   └── streamlit_app.py     # Streamlit UI (multi-file, PDF/DOCX support)
├── core/
│   └── rag_engine.py        # Legacy engine (kept for reference)
├── data/                    # Documents for indexing (gitignored at runtime)
│   ├── sample_policy.md
│   ├── operations_handbook.md
│   └── security_guidelines.md
├── eval/
│   ├── eval_dataset.json    # Held-out QA pairs with must-contain tokens
│   └── run_eval.py          # Eval runner with CI exit codes
├── ingestion/
│   ├── chunker.py           # Sliding window chunker (700 chars, 120 overlap)
│   ├── loaders.py           # PDF, DOCX, MD, TXT loaders
│   ├── pipeline.py          # ingest_directory with per-file error handling
│   └── types.py             # DocumentChunk dataclass
├── retrieval/
│   ├── index.py             # HybridRetriever (BM25 + TF-IDF cosine, fusion)
│   └── reranker.py          # CrossEncoderReranker (with fallback)
├── tests/
│   ├── test_app.py          # ProductionRAGAssistant integration tests
│   ├── test_retrieval.py    # Retrieval unit tests
│   └── test_eval_gate.py    # CI gate test (full eval pipeline)
├── .github/
│   └── workflows/
│       └── eval.yml         # CI: unit tests + quality gate on every push
├── .env.example
├── .gitignore
└── requirements.txt         # Fully pinned dependencies
```

---

## Configuration

All thresholds and tuning knobs live in `.env`:

| Variable | Default | Description |
|---|---|---|
| `HYBRID_ALPHA` | 0.55 | BM25 weight in fusion (0=vector only, 1=BM25 only) |
| `TOP_K_RETRIEVE` | 10 | Candidates per retriever before reranking |
| `TOP_K_RERANK` | 5 | Final passages returned after reranking |
| `CROSS_ENCODER_MODEL` | ms-marco-MiniLM-L-6-v2 | HuggingFace cross-encoder model |
| `MIN_RETRIEVAL_RECALL` | 0.80 | CI gate: minimum retrieval recall |
| `MIN_GROUNDED_SCORE` | 0.70 | CI gate: minimum grounded answer score |

---

## Author

**Puspanjali Sarma** — Senior Manager AI Engineering, ServiceNow
[LinkedIn](https://linkedin.com/in/puspanjali-sarma) · [GitHub](https://github.com/puspanjalis)

---
![RAG Quality Gate](https://github.com/puspanjalis/production-rag-assistant/actions/workflows/eval.yml/badge.svg)
