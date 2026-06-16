"""CLI entry point for code-qa-bench."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import click

from .judge import judge_answer
from .metrics import build_report, format_report
from .models import AgentAnswer, JudgeResult, LLMJudgeScores, Task
from .runner import load_tasks, run_all

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOS_DIR = PROJECT_ROOT / "repos"
STRIPPED_REPOS_DIR = PROJECT_ROOT / "repos_stripped"
RESULTS_DIR = PROJECT_ROOT / "results"
REPOS_JSON = PROJECT_ROOT / "repos.json"
TASKS_FILE = PROJECT_ROOT / "tasks" / "tasks.json"
CHUNKS_FILE = PROJECT_ROOT / "tasks" / "chunks.json"
SELECTED_FILE = PROJECT_ROOT / "tasks" / "selected.json"


@click.group()
def cli() -> None:
    """code-qa-bench — Repo-level code understanding benchmark."""
    from .client import load_config

    load_config()


@cli.command("setup-repos")
def setup_repos() -> None:
    """Clone benchmark repos into repos/."""
    # Import here to avoid circular deps with setup_repos.py
    sys.path.insert(0, str(PROJECT_ROOT))
    from setup_repos import setup_repos as _setup

    _setup()


@cli.command("strip-repos")
def strip_repos() -> None:
    """Strip docstrings, comments, and docs from all repos into repos_stripped/."""
    from .strip import strip_all_repos

    strip_all_repos(REPOS_DIR, STRIPPED_REPOS_DIR, repos_json=REPOS_JSON)


@cli.command("extract-chunks")
@click.option("--repo", default=None, help="Only extract for this repo key")
@click.option("--output", default=None, type=click.Path(), help="Output file (default: tasks/chunks.json)")
def extract_chunks(repo: str | None, output: str | None) -> None:
    """Extract and score documentation chunks from repos. Writes tasks/chunks.json.

    Pipeline: extract-chunks → show-chunks → show-selected → generate-tasks
    """
    from .generate import extract_all_chunks, save_chunks, score_chunk

    out_path = Path(output) if output else CHUNKS_FILE
    repos = json.loads(REPOS_JSON.read_text())

    chunks_by_repo: dict[str, list] = {}

    for repo_key, info in repos.items():
        if repo and repo_key != repo:
            continue
        if not info.get("enabled", True):
            click.echo(f"Skipping {repo_key} (disabled)")
            continue
        repo_path = REPOS_DIR / repo_key
        if not repo_path.exists():
            click.echo(f"Skipping {repo_key} — not cloned")
            continue

        click.echo(f"Extracting chunks from {repo_key} ...")
        chunks = extract_all_chunks(repo_path)
        for c in chunks:
            c.score = score_chunk(c)
        chunks_by_repo[repo_key] = chunks

        # Summary
        sources: dict[str, int] = {}
        for c in chunks:
            sources[c.source] = sources.get(c.source, 0) + 1
        click.echo(f"  {len(chunks)} chunks  {sources}")

    save_chunks(chunks_by_repo, out_path)
    total = sum(len(v) for v in chunks_by_repo.values())
    click.echo(f"\nWrote {total} chunks ({len(chunks_by_repo)} repos) to {out_path}")


def _load_chunks_or_fail() -> dict:
    """Load chunks file, or tell the user to run extract-chunks first."""
    from .generate import load_chunks

    if not CHUNKS_FILE.exists():
        raise click.ClickException(f"Chunks file not found: {CHUNKS_FILE}\nRun 'code-qa-bench extract-chunks' first.")
    return load_chunks(CHUNKS_FILE)


@cli.command("show-chunks")
@click.option("--repo", default=None, help="Filter by repo key")
@click.option(
    "--source", default=None, type=click.Choice(["readme", "doc_file", "docstring"]), help="Filter by chunk source type"
)
@click.option("--limit", default=0, type=int, help="Max chunks to show (0 = all)")
def show_chunks(repo: str | None, source: str | None, limit: int) -> None:
    """Show extracted chunks from tasks/chunks.json (run extract-chunks first)."""
    chunks_by_repo = _load_chunks_or_fail()

    for repo_key, chunks in chunks_by_repo.items():
        if repo and repo_key != repo:
            continue

        if source:
            chunks = [c for c in chunks if c.source == source]

        chunks.sort(key=lambda c: c.score, reverse=True)

        if limit > 0:
            chunks = chunks[:limit]

        click.echo(f"\n{'=' * 60}")
        click.echo(f"Repo: {repo_key}  ({len(chunks)} chunks)")
        click.echo(f"{'=' * 60}")

        for i, c in enumerate(chunks, 1):
            preview = c.content[:120].replace("\n", " ")
            click.echo(f"\n  [{i}] score={c.score:+.1f}  source={c.source}  file={c.file_path}")
            click.echo(f"      heading: {c.heading}")
            click.echo(f"      content: {preview}{'...' if len(c.content) > 120 else ''}")
            click.echo(f"      length:  {len(c.content)} chars")


@cli.command("select-chunks")
@click.option("--repo", default=None, help="Only select for this repo key")
@click.option("--num-tasks", default=5, type=int, help="Number of chunks to select per repo")
@click.option("--min-score", default=None, type=float, help="Drop chunks below this score")
@click.option(
    "--select-all-above", default=None, type=float, help="Select ALL chunks scoring >= this value (ignores --num-tasks)"
)
@click.option(
    "--max-per-file", default=None, type=int, help="Max chunks from the same file (default: from config.json)"
)
@click.option(
    "--source",
    "sources",
    multiple=True,
    type=click.Choice(["readme", "doc_file", "docstring"]),
    help="Only consider these source types (repeatable)",
)
@click.option("--output", default=None, type=click.Path(), help="Output file (default: tasks/selected.json)")
def select_chunks_cmd(
    repo: str | None,
    num_tasks: int,
    min_score: float | None,
    select_all_above: float | None,
    max_per_file: int | None,
    sources: tuple[str, ...],
    output: str | None,
) -> None:
    """Select chunks for task generation. Writes tasks/selected.json.

    Pipeline: extract-chunks → show-chunks → select-chunks → show-selected → generate-tasks
    """
    from .generate import save_chunks, select_chunks

    chunks_by_repo = _load_chunks_or_fail()
    out_path = Path(output) if output else SELECTED_FILE

    # --select-all-above: no cap on count, use threshold as min_score
    if select_all_above is not None:
        effective_num = None
        effective_min_score = select_all_above
    else:
        effective_num = num_tasks
        effective_min_score = min_score

    selected_by_repo: dict[str, list] = {}

    for repo_key, chunks in chunks_by_repo.items():
        if repo and repo_key != repo:
            continue

        selected = select_chunks(
            chunks,
            num=effective_num,
            min_score=effective_min_score,
            max_per_file=max_per_file,
            sources=list(sources) if sources else None,
        )
        selected_by_repo[repo_key] = selected

        click.echo(f"{repo_key}: selected {len(selected)}/{len(chunks)} chunks")
        for i, c in enumerate(selected, 1):
            click.echo(f"  [{i}] score={c.score:+.1f}  {c.source}  {c.file_path}  «{c.heading}»")

    save_chunks(selected_by_repo, out_path)
    total = sum(len(v) for v in selected_by_repo.values())
    click.echo(f"\nWrote {total} selected chunks to {out_path}")


def _load_selected_or_fail() -> dict:
    """Load selected chunks file, or tell the user to run select-chunks first."""
    from .generate import load_chunks

    if not SELECTED_FILE.exists():
        raise click.ClickException(
            f"Selected chunks file not found: {SELECTED_FILE}\nRun 'code-qa-bench select-chunks' first."
        )
    return load_chunks(SELECTED_FILE)


@cli.command("show-selected")
@click.option("--repo", default=None, help="Filter by repo key")
@click.option("--verbose", "-v", is_flag=True, help="Show full chunk content")
def show_selected(repo: str | None, verbose: bool) -> None:
    """Show selected chunks from tasks/selected.json (run select-chunks first)."""
    selected_by_repo = _load_selected_or_fail()

    for repo_key, selected in selected_by_repo.items():
        if repo and repo_key != repo:
            continue

        click.echo(f"\n{'=' * 60}")
        click.echo(f"Repo: {repo_key}  ({len(selected)} selected chunks)")
        click.echo(f"{'=' * 60}")

        for i, c in enumerate(selected, 1):
            click.echo(f"\n  [{i}] score={c.score:+.1f}  source={c.source}  file={c.file_path}")
            click.echo(f"      heading: {c.heading}")
            if verbose:
                for line in c.content.splitlines():
                    click.echo(f"      | {line}")
            else:
                preview = c.content[:200].replace("\n", " ")
                click.echo(f"      content: {preview}{'...' if len(c.content) > 200 else ''}")
            click.echo(f"      length:  {len(c.content)} chars")

        # Distribution summaries
        source_counts: dict[str, int] = {}
        for c in selected:
            source_counts[c.source] = source_counts.get(c.source, 0) + 1
        click.echo(f"\n  Source distribution: {source_counts}")

        file_counts: dict[str, int] = {}
        for c in selected:
            file_counts[c.file_path] = file_counts.get(c.file_path, 0) + 1
        click.echo(f"  File distribution:   {file_counts}")


@cli.command("generate-tasks")
@click.option("--model", default=None, help="Model for task generation (default: from config.json)")
@click.option("--num-tasks", default=None, type=int, help="Tasks per repo (default: use all selected chunks)")
@click.option(
    "--skip-verification", is_flag=True, default=False, help="Skip doc-verification gate (for ablation study)"
)
@click.option("--output", default=None, type=click.Path(), help="Output file (default: tasks/tasks.json)")
@click.option("--concurrency", default=1, type=int, help="Number of chunks to process in parallel (default: 1)")
@click.option("--chunk-buffer", default=5, type=int, help="Extra backup chunks per repo for retrying failures (default: 5)")
@click.option("--doc-dependent", is_flag=True, default=False, help="Generate doc-dependent Q&A (answers from docs only, no code exploration)")
@click.option("--exclude-chunks-from", default=None, type=click.Path(), help="Exclude chunks already used in this tasks.json file")
def generate_tasks(model: str | None, num_tasks: int | None, skip_verification: bool, output: str | None, concurrency: int, chunk_buffer: int, doc_dependent: bool, exclude_chunks_from: str | None) -> None:
    """Generate benchmark tasks using LLM. Reads from tasks/selected.json if available."""
    from .client import resolve_model
    from .generate import generate_all_tasks

    model = model or "claude-opus"
    model_cfg = resolve_model(model)
    out_path = Path(output) if output else TASKS_FILE

    click.echo(f"Using model: {model_cfg.name} ({model_cfg.model})")
    click.echo(f"Provider: {model_cfg.provider}, base_url: {model_cfg.base_url}")

    # Prefer selected.json > chunks.json > on-the-fly extraction
    if SELECTED_FILE.exists():
        chunks_path = SELECTED_FILE
        click.echo(f"Using selected chunks from {chunks_path}")
    elif CHUNKS_FILE.exists():
        chunks_path = CHUNKS_FILE
        click.echo(f"Using extracted chunks from {chunks_path} (no selection applied)")
    else:
        chunks_path = None
        click.echo(
            "No chunks file found — will extract on the fly. Consider running 'extract-chunks' + 'select-chunks' first."
        )

    if skip_verification:
        click.echo("Doc-verification gate DISABLED (--skip-verification)")
    if concurrency > 1:
        click.echo(f"Concurrency: {concurrency} chunks in parallel")
    if doc_dependent:
        click.echo("Doc-dependent mode: answers generated from documentation only (no code exploration)")

    async def _run() -> None:
        await generate_all_tasks(
            repos_dir=REPOS_DIR,
            repos_json=REPOS_JSON,
            output_path=out_path,
            model=model_cfg.model,
            num_tasks=num_tasks,
            chunks_path=chunks_path,
            skip_verification=skip_verification,
            model_cfg=model_cfg,
            concurrency=concurrency,
            chunk_buffer=chunk_buffer,
            doc_dependent=doc_dependent,
            exclude_chunks_from=Path(exclude_chunks_from) if exclude_chunks_from else None,
        )

    asyncio.run(_run())


@cli.command("verify-tasks")
@click.option("--model", default=None, help="Model for verification (default: same as task generation model)")
@click.option(
    "--input",
    "input_file",
    default=None,
    type=click.Path(exists=True),
    help="Tasks file to verify (default: tasks/tasks.json)",
)
@click.option("--output", default=None, type=click.Path(), help="Output file (default: overwrite input file)")
@click.option("--only-unverified", is_flag=True, default=False, help="Only verify tasks that have no verdict yet")
@click.option("--concurrency", default=1, type=int, help="Max concurrent verification calls")
def verify_tasks_cmd(
    model: str | None,
    input_file: str | None,
    output: str | None,
    only_unverified: bool,
    concurrency: int,
) -> None:
    """Verify existing tasks against documentation chunks.

    Runs doc-verification on each task's gold answer, updating
    verification_verdict and verification_issues fields in-place.
    Requires tasks/selected.json (or tasks/chunks.json) for the original doc chunks.

    Pipeline: generate-tasks --skip-verification → verify-tasks → (review results)
    """
    from .client import resolve_model
    from .generate import load_chunks, verify_answer_against_docs, _call_with_progress
    from .client import get_client

    # Resolve model
    model_name = model or "claude-opus"
    model_cfg = resolve_model(model_name)
    click.echo(f"Verification model: {model_cfg.name} ({model_cfg.model})")

    # Load tasks
    tasks_path = Path(input_file) if input_file else TASKS_FILE
    if not tasks_path.exists():
        raise click.ClickException(f"Tasks file not found: {tasks_path}")
    tasks_data = json.loads(tasks_path.read_text())
    click.echo(f"Loaded {len(tasks_data)} tasks from {tasks_path}")

    # Load chunks for matching
    chunks_by_repo: dict[str, list] = {}
    if SELECTED_FILE.exists():
        chunks_by_repo = load_chunks(SELECTED_FILE)
        click.echo(f"Loaded chunks from {SELECTED_FILE}")
    elif CHUNKS_FILE.exists():
        chunks_by_repo = load_chunks(CHUNKS_FILE)
        click.echo(f"Loaded chunks from {CHUNKS_FILE}")
    else:
        raise click.ClickException(
            "No chunks file found. Need tasks/selected.json or tasks/chunks.json "
            "to match tasks to their source documentation."
        )

    # Build chunk lookup: task_id -> chunk (by repo + index)
    chunk_lookup: dict[str, object] = {}
    for repo_key, chunks in chunks_by_repo.items():
        for idx, chunk in enumerate(chunks, 1):
            task_id = f"{repo_key}_gen_{idx:02d}"
            chunk_lookup[task_id] = chunk

    # Filter tasks
    to_verify = []
    for i, task in enumerate(tasks_data):
        tid = task.get("id", "")
        if only_unverified and task.get("verification_verdict") is not None:
            continue
        if tid not in chunk_lookup:
            click.echo(f"  Warning: no chunk found for task {tid} — skipping")
            continue
        to_verify.append((i, task, chunk_lookup[tid]))

    click.echo(f"Tasks to verify: {len(to_verify)}/{len(tasks_data)}")
    if not to_verify:
        click.echo("Nothing to verify.")
        return

    async def _run() -> None:
        sem = asyncio.Semaphore(concurrency)
        results: list[tuple[int, dict]] = []

        async def _verify_one(idx: int, task: dict, chunk) -> None:
            async with sem:
                tid = task["id"]
                answer_data = {"answer": task.get("gold_answer", "")}
                click.echo(f"  [{len(results) + 1}/{len(to_verify)}] Verifying {tid} ...", nl=False)
                try:
                    verification = await _call_with_progress(
                        verify_answer_against_docs(
                            answer_data,
                            chunk,
                            model_cfg.model,
                            model_cfg=model_cfg,
                        ),
                        tick_interval=5,
                    )
                    verdict = verification.get("verdict", "pass")
                    issues = verification.get("issues", [])
                    summary = verification.get("summary", "")
                    task["verification_verdict"] = verdict
                    task["verification_issues"] = issues
                    if verdict == "fail":
                        click.echo(f" FAIL: {summary}")
                    elif verdict == "warn":
                        click.echo(f" WARN: {summary}")
                    else:
                        click.echo(f" {verdict}")
                except Exception as e:
                    click.echo(f" error [{type(e).__name__}]: {e!r}")
                    task["verification_verdict"] = "error"
                    task["verification_issues"] = [str(e)]
                results.append((idx, task))

        tasks_coros = [_verify_one(i, t, c) for i, t, c in to_verify]
        await asyncio.gather(*tasks_coros)

    asyncio.run(_run())

    # Save results
    out_path = Path(output) if output else tasks_path
    out_path.write_text(json.dumps(tasks_data, indent=2))

    # Summary
    verdicts = [t.get("verification_verdict") for t in tasks_data if t.get("verification_verdict")]
    pass_count = sum(1 for v in verdicts if v == "pass")
    warn_count = sum(1 for v in verdicts if v == "warn")
    fail_count = sum(1 for v in verdicts if v == "fail")
    error_count = sum(1 for v in verdicts if v == "error")
    click.echo(f"\nResults: {pass_count} pass, {warn_count} warn, {fail_count} fail, {error_count} error")
    click.echo(f"Wrote {len(tasks_data)} tasks to {out_path}")


@cli.command("run")
@click.option("--model", required=True, help="Model name (key from config.json models section, or raw model ID)")
@click.option("--repo", default=None, help="Only run tasks for this repo (e.g. 'django', 'pylint')")
@click.option("--concurrency", default=1, type=int, help="Max concurrent agent calls")
@click.option("--output", default=None, type=click.Path(), help="Output JSON file for results")
@click.option("--tasks", "tasks_file", default=None, type=click.Path(exists=True), help="Tasks file to run (default: tasks/tasks.json)")
@click.option(
    "--condition",
    type=click.Choice(["stripped", "original", "closed-book"]),
    default="stripped",
    help="Evaluation condition: stripped (no docs, default), original (with docs), closed-book (no repo access)",
)
@click.option("--max-retries", default=3, type=int, help="Max retries for transient failures")
@click.option(
    "--retry-failed/--no-retry-failed",
    default=True,
    help="Retry previously failed tasks on rerun (default: True)",
)
def run_bench(
    model: str,
    repo: str | None,
    concurrency: int,
    output: str | None,
    tasks_file: str | None,
    condition: str,
    max_retries: int,
    retry_failed: bool,
) -> None:
    """Run the agent on all tasks and save answers.

    Results are saved incrementally after each task completes.
    If a run is interrupted, rerunning the same command will resume
    from where it left off, skipping already-completed tasks.

    Conditions:
      stripped    — agent reads code with docs/comments removed (primary benchmark)
      original    — agent reads code with full docs/comments
      closed-book — agent answers from memory only, no repo access
    """
    from .client import resolve_model, get_max_tokens, get_max_turns

    model_cfg = resolve_model(model)
    max_tokens = get_max_tokens()
    max_turns = get_max_turns()
    if condition == "original":
        repos_dir = REPOS_DIR
    elif condition == "closed-book":
        repos_dir = None  # type: ignore[assignment]
    else:
        repos_dir = STRIPPED_REPOS_DIR
    if output:
        out_path = Path(output)
    else:
        stem = model
        if repo:
            stem += f"_{repo}"
        if condition != "stripped":
            stem += f"_{condition}"
        out_path = RESULTS_DIR / f"{stem}.json"
    _tasks_path = Path(tasks_file) if tasks_file else None
    tasks = load_tasks(_tasks_path)
    if repo:
        tasks = [t for t in tasks if t.repo == repo]
        if not tasks:
            available = sorted({t.repo for t in load_tasks(_tasks_path)})
            click.echo(f"No tasks found for repo '{repo}'. Available repos: {', '.join(available)}")
            return
        click.echo(f"Filtered to {len(tasks)} tasks for repo '{repo}'")
    click.echo(f"Loaded {len(tasks)} tasks across {len({t.repo for t in tasks})} repos")
    click.echo(f"Model: {model_cfg.name}  max_tokens: {max_tokens}  max_turns: {max_turns}")
    click.echo(f"Condition: {condition}")
    click.echo(f"Output: {out_path}")
    if model_cfg.base_url:
        click.echo(f"Provider: {model_cfg.base_url}")

    async def _run() -> None:
        from .agent import AgentResult, agentic_agent, closed_book_agent
        from .client import get_client

        client = get_client(model_cfg)

        if condition == "closed-book":
            async def agent(repo_path: str, question: str):
                return await closed_book_agent(
                    question,
                    model=model_cfg.model,
                    client=client,
                    max_tokens=max_tokens,
                )
        else:
            async def agent(repo_path: str, question: str):
                return await agentic_agent(
                    repo_path,
                    question,
                    model=model_cfg.model,
                    client=client,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    condition=condition,
                )

        click.echo(f"Running {len(tasks)} tasks ({condition}) ...")
        answers = await run_all(
            tasks,
            agent,
            model_name=model_cfg.name,
            repos_dir=repos_dir,
            concurrency=concurrency,
            max_retries=max_retries,
            on_progress=click.echo,
            output_path=out_path,
            retry_failed=retry_failed,
            condition=condition,
        )

        completed = sum(1 for a in answers if a.status == "completed")
        failed = sum(1 for a in answers if a.status == "failed")
        click.echo(f"\n{len(answers)} answers saved to {out_path} ({completed} completed, {failed} failed)")

    asyncio.run(_run())


@cli.command("judge")
@click.argument("answers_file", type=click.Path(exists=True))
@click.option("--judge-model", required=True, help="Model to use for judging")
@click.option(
    "--output", default=None, type=click.Path(), help="Output file (default: results/{model}_judged_by_{judge}.json)"
)
@click.option("--max-retries", default=3, type=int, help="Max retries for transient judge failures")
@click.option("--judge-samples", default=None, type=int, help="Judge samples per answer (default: from config.json)")
@click.option(
    "--retry-failed/--no-retry-failed",
    default=True,
    help="Retry previously failed judge results on rerun (default: True)",
)
@click.option("--limit", default=0, type=int, help="Only judge the first N answers (0 = all)")
@click.option("--tasks", "tasks_file", default=None, type=click.Path(exists=True),
              help="Tasks file for gold answers (default: tasks/tasks.json)")
def judge_cmd(
    answers_file: str,
    judge_model: str,
    output: str | None,
    max_retries: int,
    judge_samples: int | None,
    retry_failed: bool,
    limit: int,
    tasks_file: str | None,
) -> None:
    """Judge answers from a previously saved results file.

    Results are saved incrementally after each answer is judged.
    If a run is interrupted, rerunning the same command will resume
    from where it left off, skipping already-judged answers.
    """
    from .client import resolve_model, get_client

    # Load answers
    data = json.loads(Path(answers_file).read_text())
    if "answers" not in data:
        raise click.ClickException(f"No 'answers' key found in {answers_file}")
    agent_model = data["model"]
    all_answers = [AgentAnswer(**a) for a in data["answers"]]

    # Filter out failed answers — they have no meaningful content to judge
    answers = [a for a in all_answers if a.status != "failed"]
    failed_answer_count = len(all_answers) - len(answers)
    click.echo(f"Loaded {len(all_answers)} answers for model '{agent_model}' from {answers_file}")
    if failed_answer_count:
        click.echo(f"Skipping {failed_answer_count} failed answers (no content to judge)")
    if not answers:
        raise click.ClickException("No completed answers to judge.")

    # Apply --limit
    if limit > 0:
        answers = answers[:limit]
        click.echo(f"Limiting to first {limit} answers")

    # Resolve judge
    judge_cfg = resolve_model(judge_model)
    click.echo(f"Judge model: {judge_cfg.name}")

    # Load tasks
    _tasks_path = Path(tasks_file) if tasks_file else None
    tasks = load_tasks(_tasks_path)
    task_map = {t.id: t for t in tasks}

    # Output path — derive from input filename to avoid overwriting other judged files
    if output:
        out_path = Path(output)
    else:
        input_stem = Path(answers_file).stem  # e.g. "glm_merged_postopd_v1_django_original"
        out_path = RESULTS_DIR / f"{input_stem}_judged_by_{judge_model}.json"
    click.echo(f"Output: {out_path}")

    # --- Resume support: load existing judge results ---
    all_results: list[JudgeResult] = []
    if out_path.exists():
        try:
            existing_data = json.loads(out_path.read_text())
            for r in existing_data.get("results", []):
                all_results.append(
                    JudgeResult(
                        task_id=r["task_id"],
                        scores=LLMJudgeScores(
                            accuracy=r.get("accuracy", 0),
                            completeness=r.get("completeness", 0),
                            specificity=r.get("specificity", 0),
                            explanation=r.get("explanation", ""),
                        ),
                        status=r.get("status", "completed"),
                        error=r.get("error"),
                    )
                )
        except Exception:
            all_results = []

    completed_ids = {r.task_id for r in all_results if r.status == "completed"}
    failed_ids = {r.task_id for r in all_results if r.status == "failed"}
    if all_results:
        click.echo(
            f"Resuming: {len(completed_ids)} judged, {len(failed_ids)} failed, {len(all_results)} total existing"
        )

    # Filter answers to those needing work
    skip_ids = set(completed_ids)
    if not retry_failed:
        skip_ids |= failed_ids
    answers_to_judge = [a for a in answers if a.task_id not in skip_ids]
    skipped = len(answers) - len(answers_to_judge)
    if skipped:
        click.echo(f"Skipping {skipped} already-judged answers")

    def _upsert_result(result: JudgeResult) -> None:
        for i, r in enumerate(all_results):
            if r.task_id == result.task_id:
                all_results[i] = result
                return
        all_results.append(result)

    def _save_results() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scored = [r for r in all_results if r.status != "failed"]
        report = build_report(agent_model, tasks, scored)
        out_data = {
            "model": agent_model,
            "judge_model": judge_model,
            "answers_file": str(Path(answers_file).resolve()),
            "results": [
                {
                    "task_id": r.task_id,
                    "score": r.score,
                    "accuracy": r.scores.accuracy,
                    "completeness": r.scores.completeness,
                    "specificity": r.scores.specificity,
                    "explanation": r.scores.explanation,
                    "status": r.status,
                    "error": r.error,
                }
                for r in all_results
            ],
            "report": report.model_dump(),
        }
        out_path.write_text(json.dumps(out_data, indent=2))

    async def _run() -> None:
        judge_client = get_client(judge_cfg)
        total = len(answers_to_judge)

        for idx, ans in enumerate(answers_to_judge, 1):
            task = task_map.get(ans.task_id)
            if task is None:
                click.echo(f"  [{idx}/{total}] {ans.task_id}: SKIPPED (task not found)")
                continue

            last_exc: Exception | None = None
            judged = False
            for attempt in range(1, max_retries + 1):
                try:
                    result = await judge_answer(
                        task,
                        ans,
                        judge_model=judge_cfg.model,
                        client=judge_client,
                        num_samples=judge_samples,
                    )
                    result.status = "completed"
                    _upsert_result(result)
                    _save_results()
                    click.echo(f"  [{idx}/{total}] {ans.task_id}: score={result.score:.2f}")
                    judged = True
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        delay = 2.0 * (2 ** (attempt - 1))
                        click.echo(
                            f"  [{idx}/{total}] {ans.task_id}: attempt {attempt}/{max_retries} "
                            f"failed ({exc}), retrying in {delay:.0f}s ..."
                        )
                        await asyncio.sleep(delay)

            if not judged:
                click.echo(f"  [{idx}/{total}] {ans.task_id}: FAILED after {max_retries} attempts: {last_exc}")
                failed_result = JudgeResult(
                    task_id=ans.task_id,
                    scores=LLMJudgeScores(accuracy=0, completeness=0, specificity=0),
                    status="failed",
                    error=str(last_exc),
                )
                _upsert_result(failed_result)
                _save_results()

        # Final save + report
        _save_results()
        completed = [r for r in all_results if r.status == "completed"]
        failed = [r for r in all_results if r.status == "failed"]
        report = build_report(agent_model, tasks, all_results)
        click.echo("\n" + format_report(report))
        click.echo(f"\n{len(all_results)} results saved to {out_path} ({len(completed)} judged, {len(failed)} failed)")

    asyncio.run(_run())


@cli.command("report")
@click.argument("results_file", type=click.Path(exists=True))
@click.option("--limit", default=0, type=int, help="Only include the first N results in the report (0 = all)")
@click.option("--repo", default=None, help="Only report results for this repo (e.g. 'django', 'pylint')")
def report(results_file: str, limit: int, repo: str | None) -> None:
    """Display a report from a previously saved results file."""
    data = json.loads(Path(results_file).read_text())
    tasks = load_tasks()
    model = data["model"]
    condition = data.get("condition", "stripped")
    click.echo(f"Model: {model}  Condition: {condition}")

    if "results" not in data:
        raise click.ClickException(f"No judge results in {results_file}. Run 'code-qa-bench judge' first.")

    results = [
        JudgeResult(
            task_id=r["task_id"],
            scores=LLMJudgeScores(
                accuracy=r["accuracy"],
                completeness=r["completeness"],
                specificity=r["specificity"],
                explanation=r.get("explanation", ""),
            ),
            status=r.get("status", "completed"),
            error=r.get("error"),
        )
        for r in data["results"]
    ]

    if repo:
        task_ids_for_repo = {t.id for t in tasks if t.repo == repo}
        before = len(results)
        results = [r for r in results if r.task_id in task_ids_for_repo]
        if not results:
            available = sorted({t.repo for t in tasks})
            click.echo(f"No results found for repo '{repo}'. Available repos: {', '.join(available)}")
            return
        click.echo(f"Filtered to {len(results)} results for repo '{repo}' (out of {before})")

    if limit > 0:
        results = results[:limit]
        click.echo(f"Limiting report to first {limit} results")

    bench_report = build_report(model, tasks, results)
    click.echo(format_report(bench_report))


@cli.command("list-models")
def list_models() -> None:
    """List model configurations from config.json."""
    from .client import _config, get_default_model, list_configured_models, resolve_model

    configured = list_configured_models()
    if not configured:
        click.echo("No models configured in config.json. Using --model as raw model ID.")
        click.echo(f"Default model: {get_default_model()}")
        return

    click.echo(f"Configured models ({len(configured)}):\n")
    models_raw = _config.get("models", {})
    for name in configured:
        cfg = resolve_model(name)
        raw = models_raw.get(name, {})
        click.echo(f"  {name}")
        click.echo(f"    model:   {cfg.model}")
        if cfg.base_url:
            click.echo(f"    base_url: {cfg.base_url}")
        if "api_key_env" in raw:
            env_name = raw["api_key_env"]
            has_val = "set" if os.environ.get(env_name) else "NOT SET"
            click.echo(f"    api_key:  ${env_name} ({has_val})")
        elif cfg.api_key:
            click.echo(f"    api_key:  (inline)")
        if cfg.judge_model:
            click.echo(f"    judge:   {cfg.judge_model}")
        click.echo()

    click.echo(f"Default model (from env): {get_default_model()}")


@cli.command("stats")
@click.option("--recount-loc", is_flag=True, default=False, help="Recount lines of code (ignore cached results)")
def stats_cmd(recount_loc: bool) -> None:
    """Show pipeline artifact statistics: repos, chunks, selected chunks, tasks, and LOC."""
    from .loc import count_repo, load_loc_cache, save_loc_cache

    repos_data = json.loads(REPOS_JSON.read_text()) if REPOS_JSON.exists() else {}

    # -- Repos --
    enabled = {k: v for k, v in repos_data.items() if v.get("enabled", True)}
    disabled = {k: v for k, v in repos_data.items() if not v.get("enabled", True)}
    cloned = [k for k in enabled if (REPOS_DIR / k).exists()]
    stripped = [k for k in enabled if (STRIPPED_REPOS_DIR / k).exists()]

    click.echo("=" * 70)
    click.echo("  Code-QA-Bench Pipeline Statistics")
    click.echo("=" * 70)

    click.echo(f"\n--- Repositories ({len(repos_data)} defined) ---")
    click.echo(f"  Enabled:  {len(enabled)}")
    click.echo(f"  Disabled: {len(disabled)}")
    click.echo(f"  Cloned:   {len(cloned)}/{len(enabled)}")
    click.echo(f"  Stripped: {len(stripped)}/{len(enabled)}")

    # -- Chunks --
    chunks_by_repo: dict[str, list] = {}
    if CHUNKS_FILE.exists():
        chunks_raw = json.loads(CHUNKS_FILE.read_text())
        # Normalize: each value is a list of dicts
        for k, v in chunks_raw.items():
            chunks_by_repo[k] = v if isinstance(v, list) else []
    total_chunks = sum(len(v) for v in chunks_by_repo.values())

    click.echo(f"\n--- Extracted Chunks ({total_chunks} total, {len(chunks_by_repo)} repos) ---")
    if chunks_by_repo:
        source_counts: dict[str, int] = {}
        score_sum = 0.0
        score_count = 0
        for chunks in chunks_by_repo.values():
            for c in chunks:
                src = c.get("source", "unknown")
                source_counts[src] = source_counts.get(src, 0) + 1
                if "score" in c:
                    score_sum += c["score"]
                    score_count += 1
        click.echo(f"  By source: {source_counts}")
        if score_count:
            click.echo(f"  Avg score: {score_sum / score_count:.2f}")
    else:
        click.echo("  (no chunks file — run extract-chunks)")

    # -- Selected chunks --
    selected_by_repo: dict[str, list] = {}
    if SELECTED_FILE.exists():
        selected_raw = json.loads(SELECTED_FILE.read_text())
        for k, v in selected_raw.items():
            selected_by_repo[k] = v if isinstance(v, list) else []
    total_selected = sum(len(v) for v in selected_by_repo.values())

    pct = f" ({total_selected / total_chunks * 100:.1f}%)" if total_chunks else ""
    click.echo(f"\n--- Selected Chunks ({total_selected} total, {len(selected_by_repo)} repos){pct} ---")
    if selected_by_repo:
        sel_source_counts: dict[str, int] = {}
        for chunks in selected_by_repo.values():
            for c in chunks:
                src = c.get("source", "unknown")
                sel_source_counts[src] = sel_source_counts.get(src, 0) + 1
        click.echo(f"  By source: {sel_source_counts}")
    else:
        click.echo("  (no selected file — run select-chunks)")

    # -- Tasks --
    tasks_data: list[dict] = []
    if TASKS_FILE.exists():
        tasks_data = json.loads(TASKS_FILE.read_text())

    total_tasks = len(tasks_data)
    completed = [t for t in tasks_data if t.get("generation_status") == "completed"]
    failed = [t for t in tasks_data if t.get("generation_status") == "failed"]
    task_repos = sorted({t.get("repo", "") for t in tasks_data if t.get("repo")})

    click.echo(f"\n--- Generated Tasks ({total_tasks} total, {len(task_repos)} repos) ---")
    if tasks_data:
        click.echo(f"  Completed: {len(completed)}")
        click.echo(f"  Failed:    {len(failed)}")
        if total_tasks:
            click.echo(f"  Success rate: {len(completed) / total_tasks * 100:.1f}%")

        # Category breakdown
        cat_counts: dict[str, int] = {}
        for t in completed:
            cat = t.get("category", "unknown")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        click.echo(f"  By category:   {cat_counts}")

        # Verification status
        verdicts = [t.get("verification_verdict") for t in tasks_data]
        verified = [v for v in verdicts if v is not None]
        if verified:
            v_counts: dict[str, int] = {}
            for v in verified:
                v_counts[v] = v_counts.get(v, 0) + 1
            click.echo(f"  Verification: {v_counts} ({len(verdicts) - len(verified)} pending)")
    else:
        click.echo("  (no tasks file — run generate-tasks)")

    # -- LOC stats --
    cache_dir = PROJECT_ROOT / "tasks"
    loc_data = None if recount_loc else load_loc_cache(cache_dir)
    if loc_data is None and cloned:
        click.echo(f"\n--- Counting Lines of Code ... ---")
        loc_data = {}
        for rk in sorted(enabled.keys()):
            repo_path = REPOS_DIR / rk
            if not repo_path.exists():
                continue
            click.echo(f"  Counting {rk} ...", nl=False)
            loc_data[rk] = count_repo(repo_path)
            click.echo(f" {loc_data[rk].total_code:,} code lines ({loc_data[rk].total_files} files)")
        cache_path = save_loc_cache(loc_data, cache_dir)
        click.echo(f"  Cached to {cache_path}")
    elif loc_data:
        click.echo(f"\n--- Lines of Code (cached, use --recount-loc to refresh) ---")

    if loc_data:
        total_code = sum(r.total_code for r in loc_data.values())
        total_files = sum(r.total_files for r in loc_data.values())
        total_lines = sum(r.total_lines for r in loc_data.values())
        click.echo(f"  Total: {total_code:,} code / {total_lines:,} lines / {total_files:,} files")

        # Language breakdown across all repos
        lang_totals: dict[str, dict] = {}
        for rl in loc_data.values():
            for ls in rl.languages:
                if ls.language not in lang_totals:
                    lang_totals[ls.language] = {"files": 0, "code": 0, "comment": 0, "blank": 0}
                lang_totals[ls.language]["files"] += ls.files
                lang_totals[ls.language]["code"] += ls.code
                lang_totals[ls.language]["comment"] += ls.comment
                lang_totals[ls.language]["blank"] += ls.blank
        top_langs = sorted(lang_totals.items(), key=lambda x: x[1]["code"], reverse=True)[:8]
        click.echo(f"  Top languages:")
        for lang, counts in top_langs:
            pct = counts["code"] / total_code * 100 if total_code else 0
            click.echo(
                f"    {lang:<16} {counts['code']:>8,} code  {counts['comment']:>7,} comment  {counts['files']:>5} files  ({pct:.1f}%)"
            )

    # -- Per-repo breakdown table --
    all_repo_keys = sorted(enabled.keys())
    click.echo(f"\n--- Per-Repository Breakdown ---")
    if loc_data:
        click.echo(
            f"  {'Repo':<16} {'Chunks':>7} {'Selected':>9} {'Tasks':>6} {'OK':>5} {'Fail':>6} {'Code LOC':>9} {'Files':>6}"
        )
        click.echo(f"  {'-' * 16} {'-' * 7} {'-' * 9} {'-' * 6} {'-' * 5} {'-' * 6} {'-' * 9} {'-' * 6}")
    else:
        click.echo(f"  {'Repo':<16} {'Chunks':>7} {'Selected':>9} {'Tasks':>6} {'OK':>5} {'Fail':>6}")
        click.echo(f"  {'-' * 16} {'-' * 7} {'-' * 9} {'-' * 6} {'-' * 5} {'-' * 6}")

    total_loc_code = 0
    total_loc_files = 0
    for rk in all_repo_keys:
        n_chunks = len(chunks_by_repo.get(rk, []))
        n_selected = len(selected_by_repo.get(rk, []))
        repo_tasks = [t for t in tasks_data if t.get("repo") == rk]
        n_tasks = len(repo_tasks)
        n_ok = sum(1 for t in repo_tasks if t.get("generation_status") == "completed")
        n_fail = sum(1 for t in repo_tasks if t.get("generation_status") == "failed")
        if loc_data and rk in loc_data:
            n_code = loc_data[rk].total_code
            n_files = loc_data[rk].total_files
            total_loc_code += n_code
            total_loc_files += n_files
            click.echo(
                f"  {rk:<16} {n_chunks:>7} {n_selected:>9} {n_tasks:>6} {n_ok:>5} {n_fail:>6} {n_code:>9,} {n_files:>6}"
            )
        else:
            click.echo(f"  {rk:<16} {n_chunks:>7} {n_selected:>9} {n_tasks:>6} {n_ok:>5} {n_fail:>6}")

    # Totals row
    if loc_data:
        click.echo(f"  {'-' * 16} {'-' * 7} {'-' * 9} {'-' * 6} {'-' * 5} {'-' * 6} {'-' * 9} {'-' * 6}")
        click.echo(
            f"  {'TOTAL':<16} {total_chunks:>7} {total_selected:>9} {total_tasks:>6} {len(completed):>5} {len(failed):>6} {total_loc_code:>9,} {total_loc_files:>6}"
        )
    else:
        click.echo(f"  {'-' * 16} {'-' * 7} {'-' * 9} {'-' * 6} {'-' * 5} {'-' * 6}")
        click.echo(
            f"  {'TOTAL':<16} {total_chunks:>7} {total_selected:>9} {total_tasks:>6} {len(completed):>5} {len(failed):>6}"
        )
    click.echo()


@cli.command("list-tasks")
@click.option("--repo", default=None, help="Filter by repo name")
@click.option("--category", default=None, help="Filter by category")
def list_tasks(repo: str | None, category: str | None) -> None:
    """List all benchmark tasks."""
    tasks = load_tasks()
    if repo:
        tasks = [t for t in tasks if t.repo == repo]
    if category:
        tasks = [t for t in tasks if t.category.value == category]

    for t in tasks:
        click.echo(f"  [{t.id}] repo={t.repo}  cat={t.category.value}")
        click.echo(f"    Q: {t.question[:80]}...")
    click.echo(f"\n  Total: {len(tasks)} tasks")


if __name__ == "__main__":
    cli()
