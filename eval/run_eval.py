"""
Evaluation runner — runs the full RAG pipeline on a held-out QA dataset
and enforces quality gates for CI.

Gate criteria (configurable via .env):
  MIN_RETRIEVAL_RECALL  — fraction of questions where the correct source
                          appears in the top-k citations
  MIN_GROUNDED_SCORE    — fraction of questions where all must_contain
                          tokens appear in the answer

Exit codes:
  0  — all gates passed
  1  — one or more gates failed (blocks CI merge)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag_service import ProductionRAGAssistant


def run_eval() -> tuple[float, float]:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    dataset_path = root / "eval" / "eval_dataset.json"

    print(f"Loading eval dataset: {dataset_path}")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(dataset)} samples\n")

    print("Building RAG index...")
    t0 = time.perf_counter()
    assistant = ProductionRAGAssistant(data_dir)
    print(f"Index ready in {time.perf_counter() - t0:.1f}s ({len(assistant.chunks)} chunks)\n")

    retrieval_hits = 0
    answer_hits = 0

    for i, item in enumerate(dataset, 1):
        t_q = time.perf_counter()
        response = assistant.ask(item["question"])
        elapsed = (time.perf_counter() - t_q) * 1000

        sources = {c.source for c in response.citations}
        retrieval_ok = item["source"] in sources

        answer_lower = response.answer.lower()
        grounded_ok = all(tok.lower() in answer_lower for tok in item["must_contain"])

        retrieval_hits += retrieval_ok
        answer_hits += grounded_ok

        r_tag = "PASS" if retrieval_ok else "FAIL"
        g_tag = "PASS" if grounded_ok else "FAIL"
        print(
            f"[{i}/{len(dataset)}] Q: {item['question'][:60]}\n"
            f"         retrieval={r_tag}  grounded={g_tag}  ({elapsed:.0f}ms)\n"
            f"         sources={sources}\n"
        )

    retrieval_recall = retrieval_hits / len(dataset)
    grounded_score = answer_hits / len(dataset)
    return retrieval_recall, grounded_score


def main() -> None:
    retrieval_recall, grounded_score = run_eval()

    min_recall = float(os.getenv("MIN_RETRIEVAL_RECALL", "0.80"))
    min_grounded = float(os.getenv("MIN_GROUNDED_SCORE", "0.70"))

    print("=" * 50)
    print(f"retrieval_recall : {retrieval_recall:.2f}  (threshold >= {min_recall})")
    print(f"grounded_score   : {grounded_score:.2f}  (threshold >= {min_grounded})")
    print("=" * 50)

    passed = retrieval_recall >= min_recall and grounded_score >= min_grounded

    if not passed:
        print("\nCI FAILED: One or more quality gates did not pass.")
        sys.exit(1)

    print("\nCI PASSED: All quality gates met.")
    sys.exit(0)


if __name__ == "__main__":
    main()
