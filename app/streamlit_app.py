"""
Streamlit frontend for Production RAG Assistant.
Supports PDF, DOCX, MD, TXT upload and grounded Q&A with citations.
"""
from __future__ import annotations

import requests
import streamlit as st

st.set_page_config(page_title="Production RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Production RAG Assistant")
st.caption("Hybrid retrieval · Cross-encoder reranking · Grounded citations")

with st.sidebar:
    api = st.text_input("API URL", "http://localhost:8000")

    st.header("Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "md", "txt", "rst"],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, Markdown, and plain text.",
    )

    if st.button("Upload & Index", type="primary") and uploaded_files:
        # 1. Upload each file
        for f in uploaded_files:
            files = {"file": (f.name, f.read(), f.type or "application/octet-stream")}
            res = requests.post(f"{api}/upload", files=files, timeout=30)
            if res.status_code == 200:
                st.success(f"Uploaded: {f.name}")
            else:
                st.error(f"Upload failed for {f.name}: {res.text}")

        # 2. Rebuild index
        with st.spinner("Building hybrid index..."):
            res = requests.post(f"{api}/reindex", timeout=120)
        if res.status_code == 200:
            data = res.json()
            st.info(f"Index ready: {data['chunks']} chunks from {len(uploaded_files)} file(s)")
        else:
            st.error(f"Reindex failed: {res.text}")

    st.divider()
    if st.button("Re-index existing documents"):
        with st.spinner("Rebuilding index..."):
            res = requests.post(f"{api}/reindex", timeout=120)
        if res.status_code == 200:
            st.info(res.json())
        else:
            st.error(res.text)

# ── Main query area ──────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    question = st.text_input(
        "Ask a question",
        placeholder="What is the incident response SLA for P1 incidents?",
    )
with col2:
    top_k = st.slider("Passages", min_value=1, max_value=10, value=5)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving and generating answer..."):
        res = requests.post(
            f"{api}/ask",
            json={"question": question, "top_k": top_k},
            timeout=60,
        )
    if res.status_code >= 400:
        st.error(res.text)
    else:
        body = res.json()
        st.markdown("### Answer")
        st.write(body["answer"])

        st.markdown("### Citations")
        for i, c in enumerate(body["citations"], 1):
            with st.expander(f"[{i}] {c['source']}  —  page {c.get('page') or 'N/A'}  |  chunk `{c['id']}`"):
                st.write(c["snippet"])
