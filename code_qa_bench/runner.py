"""Runner — execute an agent on benchmark tasks and collect answers."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Callable, Awaitable

from .models import AgentAnswer, Task

logger = logging.getLogger(__name__)

TASKS_FILE = Path(__file__).resolve().parent.parent / "tasks" / "tasks.json"
REPOS_DIR = Path(__file__).resolve().parent.parent / "repos"
STRIPPED_REPOS_DIR = Path(__file__).resolve().parent.parent / "repos_stripped"

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 2.0


def load_tasks(path: Path | None = None, *, include_failed: bool = False) -> list[Task]:
    """Load tasks from tasks.json.

    By default, only tasks with ``generation_status == "completed"`` are
    returned.  Pass ``include_failed=True`` to load everything (useful for
    diagnostics or resuming generation).
    """
    p = path or TASKS_FILE
    raw = json.loads(p.read_text())
    tasks = [Task(**t) for t in raw]
    if not include_failed:
        tasks = [t for t in tasks if t.generation_status == "completed"]
    return tasks


async def run_task(
    task: Task,
    agent: Callable[..., Awaitable],
    repos_dir: Path | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    on_progress: Callable[[str], None] | None = None,
) -> AgentAnswer:
    """Run a single task with retry logic for transient failures."""
    if repos_dir is not None:
        repo_path = repos_dir / task.repo
        if not repo_path.exists():
            raise FileNotFoundError(
                f"Repo '{task.repo}' not found at {repo_path}. "
                f"Run 'code-qa-bench setup-repos' then 'code-qa-bench strip-repos' first."
            )
    else:
        # closed-book: no repo access, pass empty path
        repo_path = Path("")

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            result = await agent(str(repo_path), task.question)
            return AgentAnswer(
                task_id=task.id,
                model="unknown",
                answer=result.text,
                files_read=result.files_read,
                trajectory=result.trajectory,
            )
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = retry_base_delay * (2 ** (attempt - 1))
                if on_progress:
                    on_progress(
                        f"    {task.id}: attempt {attempt}/{max_retries} failed ({exc}), retrying in {delay:.0f}s ..."
                    )
                await asyncio.sleep(delay)
            else:
                if on_progress:
                    on_progress(f"    {task.id}: FAILED after {max_retries} attempts: {exc}")
    raise last_exc  # type: ignore[misc]


def _load_existing_answers(path: Path) -> list[AgentAnswer]:
    """Load existing answers from output file for resume support."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        return [AgentAnswer(**a) for a in data.get("answers", [])]
    except Exception:
        return []


def _save_answers(
    path: Path, model_name: str, answers: list[AgentAnswer], condition: str = "stripped"
) -> None:
    """Write the full answers list to disk atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out_data = {
        "model": model_name,
        "condition": condition,
        "answers": [a.model_dump() for a in answers],
    }
    path.write_text(json.dumps(out_data, indent=2))


def _upsert_answer(all_answers: list[AgentAnswer], answer: AgentAnswer) -> None:
    """Replace an existing answer by task_id, or append if new."""
    for i, a in enumerate(all_answers):
        if a.task_id == answer.task_id:
            all_answers[i] = answer
            return
    all_answers.append(answer)


async def run_all(
    tasks: list[Task],
    agent: Callable[..., Awaitable],
    model_name: str = "unknown",
    repos_dir: Path | None = None,
    concurrency: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    on_progress: Callable[[str], None] | None = None,
    output_path: Path | None = None,
    retry_failed: bool = True,
    condition: str = "stripped",
) -> list[AgentAnswer]:
    """Run all tasks through the agent, with incremental save and resume.

    If *output_path* is provided, results are saved after every task.
    On resume, completed tasks are skipped and failed tasks are retried
    (unless *retry_failed* is ``False``).
    """
    # --- Resume support: load existing answers ---
    all_answers: list[AgentAnswer] = []
    completed_ids: set[str] = set()
    if output_path:
        all_answers = _load_existing_answers(output_path)
        completed_ids = {a.task_id for a in all_answers if a.status == "completed"}
        failed_ids = {a.task_id for a in all_answers if a.status == "failed"}
        if all_answers:
            if on_progress:
                on_progress(
                    f"Resuming: {len(completed_ids)} completed, "
                    f"{len(failed_ids)} failed, {len(all_answers)} total existing"
                )

    # --- Filter tasks to those needing work ---
    skip_ids = set(completed_ids)
    if not retry_failed:
        skip_ids |= {a.task_id for a in all_answers if a.status == "failed"}

    tasks_to_run = [t for t in tasks if t.id not in skip_ids]
    skipped = len(tasks) - len(tasks_to_run)
    if skipped and on_progress:
        on_progress(f"Skipping {skipped} already-completed tasks")

    sem = asyncio.Semaphore(concurrency)
    total = len(tasks_to_run)
    done_count = 0
    lock = asyncio.Lock()

    def _log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    async def _run(idx: int, task: Task) -> AgentAnswer:
        nonlocal done_count
        _log(f"  [{idx}/{total}] {task.id} started ...")
        t0 = time.monotonic()
        async with sem:
            try:
                answer = await run_task(
                    task,
                    agent,
                    repos_dir,
                    max_retries=max_retries,
                    retry_base_delay=retry_base_delay,
                    on_progress=on_progress,
                )
                answer.model = model_name
                answer.status = "completed"
            except Exception as exc:
                answer = AgentAnswer(
                    task_id=task.id,
                    model=model_name,
                    answer="",
                    status="failed",
                    error=str(exc),
                )
        elapsed = time.monotonic() - t0
        done_count += 1

        status_label = "done" if answer.status == "completed" else "FAILED"
        detail = f"{len(answer.files_read)} files read" if answer.status == "completed" else answer.error
        _log(f"  [{idx}/{total}] {task.id} {status_label} ({elapsed:.1f}s, {detail})")

        # Incremental save
        if output_path:
            async with lock:
                _upsert_answer(all_answers, answer)
                _save_answers(output_path, model_name, all_answers, condition)

        return answer

    new_answers = await asyncio.gather(*[_run(i, t) for i, t in enumerate(tasks_to_run, 1)])

    # Upsert any remaining (in case output_path was None)
    if not output_path:
        for ans in new_answers:
            _upsert_answer(all_answers, ans)

    # Final save for consistency
    if output_path:
        _save_answers(output_path, model_name, all_answers, condition)

    return all_answers
