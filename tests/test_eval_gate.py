"""
CI gate test: runs the full eval and asserts quality thresholds are met.
This test is intentionally slow (full pipeline) — it is the gate test.
"""
from eval.run_eval import run_eval


def test_eval_metrics_above_threshold() -> None:
    retrieval_recall, grounded_answer_score = run_eval()

    assert retrieval_recall >= 0.80, (
        f"Retrieval recall {retrieval_recall:.2f} is below threshold 0.80"
    )
    assert grounded_answer_score >= 0.70, (
        f"Grounded answer score {grounded_answer_score:.2f} is below threshold 0.70"
    )
