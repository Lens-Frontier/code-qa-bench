"""Tests for the LLM judge logic.

The factual judge has been removed — all questions are now scored by the LLM
judge.  These tests verify the JudgeResult.score property for LLM-based results.
"""

from code_qa_bench.models import (
    JudgeResult,
    LLMJudgeScores,
)


class TestJudgeResultScore:
    def test_perfect_score(self):
        r = JudgeResult(
            task_id="t1",
            scores=LLMJudgeScores(accuracy=5.0, completeness=5.0, specificity=5.0),
        )
        assert abs(r.score - 1.0) < 0.001

    def test_zero_score(self):
        r = JudgeResult(
            task_id="t1",
            scores=LLMJudgeScores(accuracy=0.0, completeness=0.0, specificity=0.0),
        )
        assert r.score == 0.0

    def test_partial_score(self):
        r = JudgeResult(
            task_id="t1",
            scores=LLMJudgeScores(accuracy=3.0, completeness=4.0, specificity=2.0),
        )
        # (3+4+2)/15 = 0.6
        assert abs(r.score - 0.6) < 0.001
