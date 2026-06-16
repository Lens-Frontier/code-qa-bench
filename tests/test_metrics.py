"""Tests for metrics aggregation."""

from code_qa_bench.metrics import (
    build_report,
    compute_category_scores,
    compute_overall_score,
    compute_repo_scores,
    identify_weaknesses,
)
from code_qa_bench.models import (
    Category,
    CategoryScore,
    JudgeResult,
    LLMJudgeScores,
    RepoScore,
    Task,
)


def _task(id: str, repo: str, cat: Category) -> Task:
    return Task(
        id=id,
        repo=repo,
        question="q",
        category=cat,
        gold_answer="a",
    )


def _result(task_id: str, acc: float, comp: float, spec: float) -> JudgeResult:
    return JudgeResult(
        task_id=task_id,
        scores=LLMJudgeScores(accuracy=acc, completeness=comp, specificity=spec),
    )


class TestCategoryScores:
    def test_single_category(self):
        tasks = [
            _task("t1", "r", Category.HOW),
            _task("t2", "r", Category.HOW),
        ]
        results = [
            _result("t1", 5.0, 5.0, 5.0),  # 1.0
            _result("t2", 0.0, 0.0, 0.0),  # 0.0
        ]
        scores = compute_category_scores(tasks, results)
        assert len(scores) == 1
        assert scores[0].category == Category.HOW
        assert scores[0].avg_score == 0.5
        assert scores[0].count == 2

    def test_multiple_categories(self):
        tasks = [
            _task("t1", "r", Category.WHAT),
            _task("t2", "r", Category.WHERE),
            _task("t3", "r", Category.HOW),
        ]
        results = [
            _result("t1", 5.0, 5.0, 5.0),  # 1.0
            _result("t2", 5.0, 5.0, 5.0),  # 1.0
            _result("t3", 5.0, 5.0, 5.0),  # 1.0
        ]
        scores = compute_category_scores(tasks, results)
        assert len(scores) == 3
        cat_map = {s.category: s for s in scores}
        assert cat_map[Category.WHAT].avg_score == 1.0
        assert cat_map[Category.WHERE].avg_score == 1.0
        assert abs(cat_map[Category.HOW].avg_score - 1.0) < 0.01


class TestRepoScores:
    def test_two_repos(self):
        tasks = [
            _task("t1", "repo_a", Category.HOW),
            _task("t2", "repo_a", Category.HOW),
            _task("t3", "repo_b", Category.HOW),
        ]
        results = [
            _result("t1", 5.0, 5.0, 5.0),  # 1.0
            _result("t2", 5.0, 5.0, 5.0),  # 1.0
            _result("t3", 0.0, 0.0, 0.0),  # 0.0
        ]
        scores = compute_repo_scores(tasks, results)
        repo_map = {s.repo: s for s in scores}
        assert repo_map["repo_a"].avg_score == 1.0
        assert repo_map["repo_b"].avg_score == 0.0


class TestOverallScore:
    def test_simple_mean(self):
        results = [
            _result("t1", 5.0, 5.0, 5.0),  # 1.0
            _result("t2", 0.0, 0.0, 0.0),  # 0.0
            _result("t3", 3.0, 4.0, 2.0),  # 0.6
        ]
        # mean = (1.0 + 0.0 + 0.6) / 3 ≈ 0.5333
        score = compute_overall_score(results)
        assert abs(score - (1.0 + 0.0 + 0.6) / 3) < 0.001

    def test_empty(self):
        assert compute_overall_score([]) == 0.0


class TestWeaknesses:
    def test_identifies_weak_category(self):
        cat_scores = [
            CategoryScore(category=Category.HOW, avg_score=0.8, count=5),
            CategoryScore(category=Category.WHERE, avg_score=0.3, count=3),
        ]
        repo_scores = [
            RepoScore(repo="r1", avg_score=0.9, count=3),
        ]
        weaknesses = identify_weaknesses(cat_scores, repo_scores, threshold=0.5)
        assert len(weaknesses) == 1
        assert "where" in weaknesses[0].lower()

    def test_identifies_weak_repo(self):
        cat_scores = [
            CategoryScore(category=Category.HOW, avg_score=0.8, count=5),
        ]
        repo_scores = [
            RepoScore(repo="hard_repo", avg_score=0.2, count=5),
        ]
        weaknesses = identify_weaknesses(cat_scores, repo_scores, threshold=0.5)
        assert any("hard_repo" in w for w in weaknesses)

    def test_no_weaknesses(self):
        cat_scores = [
            CategoryScore(category=Category.HOW, avg_score=0.8, count=5),
        ]
        repo_scores = [
            RepoScore(repo="r1", avg_score=0.9, count=3),
        ]
        weaknesses = identify_weaknesses(cat_scores, repo_scores, threshold=0.5)
        assert len(weaknesses) == 0


class TestBuildReport:
    def test_full_report(self):
        tasks = [
            _task("t1", "repo_a", Category.WHAT),
            _task("t2", "repo_a", Category.WHERE),
            _task("t3", "repo_b", Category.HOW),
        ]
        results = [
            _result("t1", 5.0, 5.0, 5.0),
            _result("t2", 0.0, 0.0, 0.0),
            _result("t3", 3.0, 4.0, 2.0),
        ]
        report = build_report("test-model", tasks, results)
        assert report.model == "test-model"
        assert 0 <= report.overall_score <= 1.0
        assert len(report.category_scores) == 3
        assert len(report.repo_scores) == 2
        assert len(report.results) == 3


class TestJudgeResultScore:
    def test_perfect(self):
        r = _result("t1", 5.0, 5.0, 5.0)
        assert abs(r.score - 1.0) < 0.001

    def test_zero(self):
        r = _result("t1", 0.0, 0.0, 0.0)
        assert r.score == 0.0

    def test_partial(self):
        r = _result("t1", 3.0, 4.0, 2.0)
        # (3+4+2)/15 = 0.6
        assert abs(r.score - 0.6) < 0.001
