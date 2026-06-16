"""Metrics — aggregate judge results into a benchmark report."""

from __future__ import annotations

from collections import defaultdict

from .models import (
    BenchmarkReport,
    Category,
    CategoryScore,
    JudgeResult,
    RepoScore,
    Task,
)


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_category_scores(tasks: list[Task], results: list[JudgeResult]) -> list[CategoryScore]:
    """Compute average score per question category."""
    result_map = {r.task_id: r for r in results}
    by_cat: dict[Category, list[float]] = defaultdict(list)

    for task in tasks:
        r = result_map.get(task.id)
        if r:
            by_cat[task.category].append(r.score)

    return [
        CategoryScore(category=cat, avg_score=_avg(scores), count=len(scores))
        for cat, scores in sorted(by_cat.items(), key=lambda x: x[0].value)
    ]


def compute_repo_scores(tasks: list[Task], results: list[JudgeResult]) -> list[RepoScore]:
    """Compute average score per repo."""
    result_map = {r.task_id: r for r in results}
    by_repo: dict[str, list[float]] = defaultdict(list)

    for task in tasks:
        r = result_map.get(task.id)
        if r:
            by_repo[task.repo].append(r.score)

    return [RepoScore(repo=repo, avg_score=_avg(scores), count=len(scores)) for repo, scores in sorted(by_repo.items())]


def compute_overall_score(results: list[JudgeResult]) -> float:
    """Simple mean of all per-question scores."""
    if not results:
        return 0.0
    return sum(r.score for r in results) / len(results)


def identify_weaknesses(
    category_scores: list[CategoryScore],
    repo_scores: list[RepoScore],
    threshold: float = 0.5,
) -> list[str]:
    """Identify areas where the model scores below threshold."""
    weaknesses: list[str] = []
    for cs in category_scores:
        if cs.avg_score < threshold:
            weaknesses.append(f"Weak on {cs.category.value} questions (avg={cs.avg_score:.2f}, n={cs.count})")
    for rs in repo_scores:
        if rs.avg_score < threshold:
            weaknesses.append(f"Weak on repo '{rs.repo}' (avg={rs.avg_score:.2f}, n={rs.count})")
    return weaknesses


def build_report(
    model: str,
    tasks: list[Task],
    results: list[JudgeResult],
) -> BenchmarkReport:
    """Build the full benchmark report from tasks and judge results.

    Failed judge results (``status="failed"``) are excluded from score
    computation but kept in the report for visibility.
    """
    scored = [r for r in results if r.status != "failed"]
    cat_scores = compute_category_scores(tasks, scored)
    repo_scores = compute_repo_scores(tasks, scored)
    overall = compute_overall_score(scored)
    weaknesses = identify_weaknesses(cat_scores, repo_scores)

    return BenchmarkReport(
        model=model,
        overall_score=overall,
        category_scores=cat_scores,
        repo_scores=repo_scores,
        results=results,
        weaknesses=weaknesses,
    )


def format_report(report: BenchmarkReport) -> str:
    """Format a benchmark report as a human-readable string."""
    lines: list[str] = []
    lines.append(f"{'=' * 60}")
    lines.append(f"  Code QA Benchmark Report — {report.model}")
    lines.append(f"{'=' * 60}")

    scored = [r for r in report.results if r.status != "failed"]
    failed = [r for r in report.results if r.status == "failed"]
    lines.append(f"  Overall Score: {report.overall_score:.3f}")
    if failed:
        lines.append(f"  Coverage: {len(scored)} judged, {len(failed)} failed")
    lines.append("")

    lines.append("  Category Scores:")
    for cs in report.category_scores:
        bar = "#" * int(cs.avg_score * 20)
        lines.append(f"    {cs.category.value:<16} {cs.avg_score:.3f}  [{bar:<20}]  (n={cs.count})")
    lines.append("")

    lines.append("  Repo Scores:")
    for rs in report.repo_scores:
        bar = "#" * int(rs.avg_score * 20)
        lines.append(f"    {rs.repo:<20} {rs.avg_score:.3f}  [{bar:<20}]  (n={rs.count})")
    lines.append("")

    if report.weaknesses:
        lines.append("  Weaknesses:")
        for w in report.weaknesses:
            lines.append(f"    - {w}")
    else:
        lines.append("  No significant weaknesses identified.")
    lines.append(f"{'=' * 60}")
    return "\n".join(lines)
