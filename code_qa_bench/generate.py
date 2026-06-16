"""Generate benchmark tasks from repo documentation and code using an LLM.

Answer-first pipeline:
1. Extract documentation chunks and rank them deterministically
2. Top chunks ground LLM-generated answers (the LLM reads chunk + actual code via tools)
3. Questions are derived from those answers (the LLM also sees the code via tools)
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import os
import warnings
import re
from pathlib import Path
from typing import Any

from .agent import (
    api_call_with_retry,
    execute_tool,
    make_repo_tools,
    run_agent_loop,
    sanitize_content_blocks,
)
from .client import (
    get_api_timeout,
    get_client,
    get_max_per_file,
    get_max_retries,
    get_max_tokens,
    get_max_turns,
    get_verify_max_tokens,
    ModelConfig,
)
from .models import CATEGORY_SUBTYPES, Category, SubType, Task

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _call_with_progress(coro, tick_interval: float = 5) -> Any:
    """Await *coro* while printing elapsed-time dots every *tick_interval* seconds.

    Expects the caller already printed a leading label with ``end="", flush=True``.
    Prints `` 5s.. 10s.. 15s..`` inline until the coroutine completes.
    """
    task = asyncio.ensure_future(coro)
    elapsed = 0
    while not task.done():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=tick_interval)
        except asyncio.TimeoutError:
            elapsed += tick_interval
            print(f" {int(elapsed)}s..", end="", flush=True)
    return task.result()


# Limits for context sizes (chars)
_MAX_DOC_CHARS = 50_000
_MAX_CODE_CHARS = 100_000

_TASKS_PER_REPO = 5

# Per-repo task targets based on repo size tier.
# Large (>1500 .py files): 72, Medium (200-1000): 48, Small (<200): 24.
REPO_TIERS: dict[str, int] = {
    "django": 72,
    "pylint": 72,
    "sympy": 72,
    "scikit_learn": 48,
    "astropy": 48,
    "matplotlib": 48,
    "sphinx": 48,
    "pytest": 48,
    "xarray": 48,
    "seaborn": 24,
}

# ---------------------------------------------------------------------------
# Old single-shot prompt (kept for reference / backward compat)
# ---------------------------------------------------------------------------

_GENERATION_PROMPT = """\
You are generating benchmark tasks for a code-understanding evaluation.

You are given documentation and code for a Python repository called "{repo_name}".
Description: {repo_description}

Your job: produce exactly {num_tasks} Q&A tasks that test whether an AI agent can \
understand the **code** in this repo. The agent will see the code with all docstrings, \
comments, and documentation removed — so questions must require reading actual code logic.

## Task distribution (MUST follow balanced mix):
- "what" tasks (factual inquiry: architecture, concepts, dependencies)
- "why" tasks (causal explanation: design rationale, purpose, performance)
- "where" tasks (location: data/control-flow, feature location, identifier location)
- "how" tasks (procedural: system design, algorithms, API/framework)

## Task schema
Each task must be a JSON object with these fields:
- "id": string — unique identifier like "{repo_key}_gen_01"
- "repo": "{repo_key}" — always this value
- "question": string — the question to ask the agent
- "category": "what" | "why" | "where" | "how"
- "gold_answer": string — the correct/reference answer
- "rubric": list of strings — key points the answer should cover (3-5 points)
- "key_files": list of strings — relative file paths relevant to answering

## Rules
1. Gold answers MUST reference real file paths and function/class names from the code
2. key_files MUST be actual files that exist in the repo
3. Questions should require reading code, not just knowing documentation
4. Provide a thorough gold_answer and 3-5 rubric points for every task

## Documentation from the repo
{docs}

## Code from the repo
{code}

Respond with ONLY a JSON array of {num_tasks} task objects. No other text.
"""


# =========================================================================
# DocChunk dataclass
# =========================================================================


@dataclasses.dataclass
class DocChunk:
    source: str  # "readme", "doc_file", "docstring"
    file_path: str  # relative path
    heading: str  # section heading or function/class name
    content: str  # the chunk text
    score: float = 0.0


def save_chunks(chunks_by_repo: dict[str, list[DocChunk]], path: Path) -> None:
    """Serialize extracted chunks to a JSON file, keyed by repo."""
    data: dict[str, list[dict]] = {}
    for repo_key, chunks in chunks_by_repo.items():
        data[repo_key] = [dataclasses.asdict(c) for c in chunks]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_chunks(path: Path) -> dict[str, list[DocChunk]]:
    """Load chunks from a JSON file produced by save_chunks."""
    raw = json.loads(path.read_text())
    result: dict[str, list[DocChunk]] = {}
    for repo_key, chunk_list in raw.items():
        result[repo_key] = [DocChunk(**c) for c in chunk_list]
    return result


# =========================================================================
# Step 1: Extract chunks
# =========================================================================


def _extract_docstrings_from_file(source: str) -> list[str]:
    """Extract all docstrings from a Python source string."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return []

    docstrings: list[str] = []

    def _check_body(body: list[ast.stmt]) -> None:
        if not body:
            return
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            docstrings.append(first.value.value)

    _check_body(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _check_body(node.body)

    return docstrings


def _extract_qualified_docstrings(source: str, file_path: str) -> list[tuple[str, str]]:
    """Extract (qualified_name, docstring) pairs from a Python source string."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return []

    # Convert file path to module prefix: django/db/models/query.py -> django.db.models.query
    module = file_path.replace("/", ".").replace("\\", ".")
    if module.endswith(".py"):
        module = module[:-3]
    if module.endswith(".__init__"):
        module = module[: -len(".__init__")]

    results: list[tuple[str, str]] = []

    def _get_docstring(body: list[ast.stmt]) -> str | None:
        if not body:
            return None
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            return first.value.value
        return None

    # Module-level docstring
    ds = _get_docstring(tree.body)
    if ds:
        results.append((module, ds))

    # Walk classes and functions
    def _walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                name = f"{prefix}.{child.name}"
                ds = _get_docstring(child.body)
                if ds:
                    results.append((name, ds))
                _walk(child, name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}.{child.name}"
                ds = _get_docstring(child.body)
                if ds:
                    results.append((name, ds))

    _walk(tree, module)
    return results


def extract_readme_chunks(repo_path: Path) -> list[DocChunk]:
    """Split README by ## headings into chunks."""
    repo_path = Path(repo_path)
    chunks: list[DocChunk] = []

    for pattern in ["README*", "readme*"]:
        for f in repo_path.glob(pattern):
            if not f.is_file():
                continue
            try:
                content = f.read_text(errors="replace")
            except Exception:
                continue

            rel = str(f.relative_to(repo_path))
            sections = re.split(r"(?m)^(##\s+.+)$", content)

            # First section (before any ##) is the intro
            if sections[0].strip():
                chunks.append(
                    DocChunk(
                        source="readme",
                        file_path=rel,
                        heading="(intro)",
                        content=sections[0].strip(),
                    )
                )

            # Remaining come in (heading, body) pairs
            for i in range(1, len(sections), 2):
                heading = sections[i].strip().lstrip("#").strip()
                body = sections[i + 1].strip() if i + 1 < len(sections) else ""
                if body:
                    chunks.append(
                        DocChunk(
                            source="readme",
                            file_path=rel,
                            heading=heading,
                            content=body,
                        )
                    )

    return chunks


def _split_rst_headings(content: str) -> list[tuple[str, str]]:
    """Split RST content by underline headings (=, -, ~, ^, ").

    Returns a list of (heading, body) tuples.  The first entry may have
    heading="(intro)" for content that precedes any heading.
    """
    # RST headings: a text line followed by a line of repeated punctuation
    # characters (at least 3) that is at least as long as the text.
    rst_heading_re = re.compile(r"^(.+)\n([=\-~^\"]{3,})$", re.MULTILINE)

    sections: list[tuple[str, str]] = []
    last_end = 0
    last_heading: str | None = None

    for m in rst_heading_re.finditer(content):
        title = m.group(1).strip()
        underline = m.group(2)
        # RST spec: underline must be at least as long as the title
        if len(underline) < len(title):
            continue

        # Everything between the previous heading and this one is the body
        body_text = content[last_end : m.start()].strip()
        if last_heading is None and body_text:
            sections.append(("(intro)", body_text))
        elif last_heading is not None:
            sections.append((last_heading, body_text))

        last_heading = title
        last_end = m.end()

    # Trailing body after the last heading
    if last_heading is not None:
        trailing = content[last_end:].strip()
        sections.append((last_heading, trailing))
    elif not sections and content.strip():
        # No headings found at all — whole file is one intro chunk
        sections.append(("(intro)", content.strip()))

    return sections


def extract_doc_file_chunks(repo_path: Path) -> list[DocChunk]:
    """Walk docs/ and doc/ dirs, split .md/.rst files by headings."""
    repo_path = Path(repo_path)
    chunks: list[DocChunk] = []

    for doc_dir_name in ["docs", "doc"]:
        doc_dir = repo_path / doc_dir_name
        if not doc_dir.is_dir():
            continue
        for f in sorted(doc_dir.rglob("*")):
            if not f.is_file() or f.suffix not in (".md", ".rst"):
                continue
            try:
                content = f.read_text(errors="replace")
            except Exception:
                continue

            rel = str(f.relative_to(repo_path))

            # Try markdown ## headings first
            md_sections = re.split(r"(?m)^(##\s+.+)$", content)
            md_heading_count = (len(md_sections) - 1) // 2

            # Try RST underline headings
            rst_sections = _split_rst_headings(content)
            rst_heading_count = sum(1 for h, _ in rst_sections if h != "(intro)")

            # Use whichever method found more headings
            if md_heading_count >= rst_heading_count and md_heading_count > 0:
                # Markdown path
                if md_sections[0].strip():
                    chunks.append(
                        DocChunk(
                            source="doc_file",
                            file_path=rel,
                            heading="(intro)",
                            content=md_sections[0].strip(),
                        )
                    )
                for i in range(1, len(md_sections), 2):
                    heading = md_sections[i].strip().lstrip("#").strip()
                    body = md_sections[i + 1].strip() if i + 1 < len(md_sections) else ""
                    if body:
                        chunks.append(
                            DocChunk(
                                source="doc_file",
                                file_path=rel,
                                heading=heading,
                                content=body,
                            )
                        )
            elif rst_sections:
                # RST path
                for heading, body in rst_sections:
                    if body:
                        chunks.append(
                            DocChunk(
                                source="doc_file",
                                file_path=rel,
                                heading=heading,
                                content=body,
                            )
                        )

    return chunks


# Directories to skip when walking repo for Python files
_SKIP_DIRS = {
    ".venv",
    "venv",
    ".env",
    "env",
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    "node_modules",
    ".eggs",
    "*.egg-info",
    "build",
    "dist",
}


def _iter_py_files(repo_path: Path) -> list[Path]:
    """Walk repo for .py files, skipping non-project directories."""
    result: list[Path] = []
    for py_file in sorted(repo_path.rglob("*.py")):
        parts = py_file.relative_to(repo_path).parts
        if any(p in _SKIP_DIRS or p.endswith(".egg-info") for p in parts):
            continue
        result.append(py_file)
    return result


def extract_docstring_chunks(repo_path: Path) -> list[DocChunk]:
    """Walk all .py files, emit one chunk per top-level class/function.

    - Module-level docstring → its own chunk (heading = module path)
    - Each top-level class → one chunk with its methods' docstrings grouped
    - Each top-level function → its own chunk
    - Files with only a module docstring and no classes/functions → one chunk
    """
    repo_path = Path(repo_path)
    chunks: list[DocChunk] = []

    for py_file in _iter_py_files(repo_path):
        try:
            source = py_file.read_text(errors="replace")
            tree = ast.parse(source)
        except Exception:
            continue
        rel = str(py_file.relative_to(repo_path))

        # Module path
        module = rel.replace("/", ".").replace("\\", ".")
        if module.endswith(".py"):
            module = module[:-3]
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]

        def _get_docstring(body: list[ast.stmt]) -> str | None:
            if not body:
                return None
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                return first.value.value
            return None

        # Module-level docstring
        mod_ds = _get_docstring(tree.body)
        if mod_ds:
            chunks.append(
                DocChunk(source="docstring", file_path=rel, heading=module, content=mod_ds.strip())
            )

        # Top-level classes and functions
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                name = f"{module}.{node.name}"
                parts: list[str] = []
                class_ds = _get_docstring(node.body)
                if class_ds:
                    parts.append(f"{name}:\n  {class_ds.strip()}")
                # Collect method docstrings
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        meth_ds = _get_docstring(child.body)
                        if meth_ds:
                            parts.append(f"{name}.{child.name}:\n  {meth_ds.strip()}")
                if parts:
                    chunks.append(
                        DocChunk(source="docstring", file_path=rel, heading=name, content="\n\n".join(parts))
                    )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_ds = _get_docstring(node.body)
                if func_ds:
                    name = f"{module}.{node.name}"
                    chunks.append(
                        DocChunk(source="docstring", file_path=rel, heading=name, content=func_ds.strip())
                    )

    return chunks


def extract_all_chunks(repo_path: Path) -> list[DocChunk]:
    """Extract all documentation chunks from a repo."""
    return extract_readme_chunks(repo_path) + extract_doc_file_chunks(repo_path) + extract_docstring_chunks(repo_path)


# =========================================================================
# Step 2: Score & Select Chunks
# =========================================================================

_GENERIC_HEADINGS = {
    "installation",
    "license",
    "contributing",
    "changelog",
    "authors",
    "install",
    "credits",
    "copyright",
}


def score_chunk(chunk: DocChunk) -> float:
    """Deterministic heuristic scoring for a documentation chunk."""
    score = 0.0
    path_lower = chunk.file_path.lower()
    content_lower = chunk.content.lower()
    length = len(chunk.content)

    # Length sweet spot: 200-8000 chars (file-level docstring chunks are larger)
    if 200 <= length <= 8000:
        score += 2

    # Contains code references: backtick identifiers, module.Class.method, file paths,
    # or RST role references like :func:`name`, :class:`name`, :meth:`name`, :mod:`name`
    if (
        re.search(r"`[a-zA-Z_]\w*`", chunk.content)
        or re.search(r"\b\w+\.\w+\.\w+\b", chunk.content)
        or re.search(r"\b\w+/\w+\.py\b", chunk.content)
        or re.search(r":[a-z]+:`[^`]+`", chunk.content)
    ):
        score += 3

    # Behavioral keywords
    behavioral = {"returns", "raises", "calls", "when", "if", "default", "parameter"}
    if any(kw in content_lower for kw in behavioral):
        score += 2

    # Source type bonus: docstrings are more code-proximal
    if chunk.source == "docstring":
        score += 1

    # Generic heading penalty
    if chunk.heading.lower().strip() in _GENERIC_HEADINGS:
        score -= 2

    # --- Path-based penalties ---

    # Test file penalty: test docstrings describe test behavior, not library design
    if "/test" in path_lower or "test_" in path_lower:
        score -= 2

    # Vendored/external code penalty: third-party code, not the repo's own design
    if any(seg in path_lower for seg in ("extern", "vendor", "_vendor", "compat")):
        score -= 2

    # Example/gallery penalty: tutorial-like, less architectural
    if "example" in path_lower or "gallery" in path_lower:
        score -= 1

    # --- Content-quality penalties ---

    # Stacked one-liner docstrings: many glued trivial docstrings with no substance
    colon_nl_count = chunk.content.count(":\n")
    if colon_nl_count > 8 and length > 0:
        # Average section length is short → lots of trivial one-liners
        avg_section_len = length / (colon_nl_count + 1)
        if avg_section_len < 80:
            score -= 2

    # RST directive-heavy: mostly markup scaffolding, little explanatory content
    lines = chunk.content.splitlines()
    if lines:
        directive_lines = sum(1 for ln in lines if ln.lstrip().startswith(".. "))
        if directive_lines > 5 and directive_lines / len(lines) > 0.3:
            score -= 1

    # --- Content-quality bonuses ---

    # Structured doc sections: Parameters + Returns or Examples = strong QA material
    has_params = "parameters" in content_lower or "params" in content_lower
    has_returns = "returns" in content_lower
    has_examples = "examples" in content_lower
    if has_params and (has_returns or has_examples):
        score += 1

    # Doctest examples: concrete usage demonstrating behavior
    if ">>> " in chunk.content:
        score += 1

    # Deep module path bonus: specific, implementation-focused code
    is_noise_path = "/test" in path_lower or "test_" in path_lower or "example" in path_lower or "gallery" in path_lower
    if chunk.file_path.count("/") >= 3 and not is_noise_path:
        score += 1

    return score


def select_chunks(
    chunks: list[DocChunk],
    num: int | None = 5,
    *,
    min_score: float | None = None,
    max_per_file: int | None = None,
    sources: list[str] | None = None,
) -> list[DocChunk]:
    """Select top chunks by score with configurable constraints.

    Args:
        num: How many chunks to select. None means no limit (select all
            that pass the filters — use with *min_score* to get all chunks
            above a threshold).
        min_score: Drop chunks below this score before selecting.
        max_per_file: Max chunks from the same file_path (diversity).
            Defaults to config.json ``max_per_file`` (fallback: 2).
        sources: If given, only keep chunks whose source is in this list.
    """
    if max_per_file is None:
        max_per_file = get_max_per_file()
    # Score any un-scored chunks
    for c in chunks:
        if c.score == 0.0:
            c.score = score_chunk(c)

    pool = list(chunks)

    if sources:
        pool = [c for c in pool if c.source in sources]

    if min_score is not None:
        pool = [c for c in pool if c.score >= min_score]

    sorted_chunks = sorted(pool, key=lambda c: c.score, reverse=True)

    selected: list[DocChunk] = []
    file_counts: dict[str, int] = {}

    for chunk in sorted_chunks:
        if num is not None and len(selected) >= num:
            break
        count = file_counts.get(chunk.file_path, 0)
        if count >= max_per_file:
            continue
        selected.append(chunk)
        file_counts[chunk.file_path] = count + 1

    return selected


# =========================================================================
# Kept functions: extract_docs, build_code_context (used by existing tests)
# =========================================================================


def extract_docs(repo_path: Path) -> str:
    """Extract documentation from a repo: README, docs/, and docstrings."""
    repo_path = Path(repo_path)
    parts: list[str] = []

    # README files
    for pattern in ["README*", "readme*"]:
        for f in repo_path.glob(pattern):
            if f.is_file():
                try:
                    content = f.read_text(errors="replace")
                    parts.append(f"=== {f.name} ===\n{content}\n")
                except Exception:
                    pass

    # docs/ and doc/ directories
    for doc_dir_name in ["docs", "doc"]:
        doc_dir = repo_path / doc_dir_name
        if doc_dir.is_dir():
            for f in sorted(doc_dir.rglob("*")):
                if f.is_file() and f.suffix in (".md", ".rst", ".txt"):
                    try:
                        content = f.read_text(errors="replace")
                        rel = f.relative_to(repo_path)
                        parts.append(f"=== {rel} ===\n{content}\n")
                    except Exception:
                        pass

    # Docstrings from Python files
    docstring_parts: list[str] = []
    for py_file in sorted(repo_path.rglob("*.py")):
        try:
            source = py_file.read_text(errors="replace")
            docstrings = _extract_docstrings_from_file(source)
            if docstrings:
                rel = py_file.relative_to(repo_path)
                for ds in docstrings:
                    docstring_parts.append(f"[{rel}] {ds.strip()}")
        except Exception:
            pass

    if docstring_parts:
        parts.append("=== Docstrings ===\n" + "\n\n".join(docstring_parts))

    result = "\n\n".join(parts)
    if len(result) > _MAX_DOC_CHARS:
        result = result[:_MAX_DOC_CHARS] + "\n... (truncated)"
    return result


def build_code_context(repo_path: Path) -> str:
    """Build code context from all Python files, prioritizing important files."""
    repo_path = Path(repo_path)

    # Collect all .py files
    py_files = sorted(repo_path.rglob("*.py"))

    # Prioritize: __init__.py first, then smaller files
    def _sort_key(p: Path) -> tuple[int, int, str]:
        name = p.name
        priority = 0 if name == "__init__.py" else 1
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        return (priority, size, str(p))

    py_files.sort(key=_sort_key)

    parts: list[str] = []
    total_chars = 0

    for py_file in py_files:
        try:
            content = py_file.read_text(errors="replace")
        except Exception:
            continue

        rel = py_file.relative_to(repo_path)
        entry = f"--- {rel} ---\n{content}\n"

        if total_chars + len(entry) > _MAX_CODE_CHARS:
            parts.append(f"\n... (truncated, {len(py_files) - len(parts)} files omitted)")
            break

        parts.append(entry)
        total_chars += len(entry)

    return "\n".join(parts)


# =========================================================================
# Agentic Tool-Use Infrastructure
# =========================================================================


# =========================================================================
# Agentic Tool-Use Infrastructure (delegated to agent.py)
# =========================================================================

# Keep private aliases so internal callers and tests don't break
_make_repo_tools = make_repo_tools
_execute_tool = execute_tool
_sanitize_content_blocks = sanitize_content_blocks
_api_call_with_retry = api_call_with_retry
_run_agent_loop = run_agent_loop


# =========================================================================
# Step 3: Generate Answer for Each Chunk (agentic)
# =========================================================================

_ANSWER_SYSTEM_PROMPT = """\
You are generating a gold-standard answer for a code-understanding benchmark.
You have tools to explore the repository: read_file, list_directory, search_code.

Your answer will be used as the ground truth to judge AI agents. It must contain \
specific, verifiable facts that can ONLY be known by reading the actual source code.

Exploration strategy:
1. Start by locating the code referenced in the documentation chunk
2. Read the primary file(s) and identify the key functions/classes
3. Go ONE LEVEL DEEPER: trace at least one callee, one parent class, or one \
related module to understand how the code connects to the broader system
4. Your answer must include facts you discovered from code that are NOT stated \
in the documentation chunk — this is what makes the benchmark challenging"""

_ANSWER_USER_PROMPT = """\
The following documentation chunk from "{repo_name}" identifies the TOPIC for \
your answer. Use it to know WHAT to investigate — but your answer must go \
beyond it by reading actual code.

--- chunk ---
[{source}: {file_path}] {heading}
{content}
--- end chunk ---

Target question type: "{category}" (sub-type: "{sub_type}")

Exploration guidance by category:
- "what": Read the module structure, class hierarchies, and imports to map \
architecture and dependencies
- "why": Look for code patterns that reveal design decisions — defensive checks, \
performance optimizations, fallback logic, configuration options
- "where": Trace the call chain: who calls this, what does it call, where does \
data flow through
- "how": Read the implementation line by line — understand the algorithm, the \
state transitions, the edge case handling

Your job:
1. Use tools to find and read the source code related to this documentation
2. Go deeper: trace at least one callee, parent class, or import to understand \
how this code fits into the system
3. Write an answer that includes specific code details NOT found in the \
documentation chunk above

When done exploring, respond with JSON (no tool calls):
{{
  "answer": "...",
  "key_files": ["relative/path.py", ...],
  "code_evidence": [
    "specific fact you verified by reading code (include file + function name)",
    ...
  ]
}}

Your answer MUST include at least 3 items in code_evidence."""

_ANSWER_RETRY_HINT = """
The following files from your answer don't exist in the repo: {missing}.
Please re-check the actual file paths using the tools and correct your answer.

Remember to respond with JSON:
{{
  "answer": "...",
  "key_files": ["relative/path.py", ...],
  "code_evidence": ["fact verified from code (include file + function name)", ...]
}}"""


async def generate_answer_for_chunk(
    chunk: DocChunk,
    repo_path: Path,
    model: str,
    repo_name: str = "",
    model_cfg: ModelConfig | None = None,
    category: str = "how",
    sub_type: str = "system_design",
) -> dict[str, Any]:
    """Generate a grounded answer for a documentation chunk using agentic tool use."""
    client = get_client(model_cfg)

    user_prompt = _ANSWER_USER_PROMPT.format(
        repo_name=repo_name or repo_path.name,
        source=chunk.source,
        file_path=chunk.file_path,
        heading=chunk.heading,
        content=chunk.content,
        category=category,
        sub_type=sub_type,
    )

    raw_text = (
        await _run_agent_loop(
            client,
            model,
            _ANSWER_SYSTEM_PROMPT,
            user_prompt,
            repo_path,
            max_turns=get_max_turns(),
            max_tokens=get_max_tokens(),
        )
    ).text

    answer_data = _parse_llm_response_single(raw_text)

    # Validate key_files exist
    missing = [kf for kf in answer_data.get("key_files", []) if not (repo_path / kf).exists()]
    if missing:
        # Retry with a hint
        retry_prompt = user_prompt + _ANSWER_RETRY_HINT.format(missing=missing)
        raw_text = (
            await _run_agent_loop(
                client,
                model,
                _ANSWER_SYSTEM_PROMPT,
                retry_prompt,
                repo_path,
                max_turns=get_max_turns(),
                max_tokens=get_max_tokens(),
            )
        ).text
        answer_data = _parse_llm_response_single(raw_text)

    # Log code_evidence quality (warn if shallow, but don't fail)
    evidence = answer_data.get("code_evidence", [])
    if len(evidence) < 3:
        print(f"    WARNING: code_evidence has only {len(evidence)} items (expected >= 3)")

    return answer_data


# =========================================================================
# Step 3 (alt): Doc-Dependent Answer Generation (no code exploration)
# =========================================================================

_DOC_DEPENDENT_SYSTEM_PROMPT = """\
You are generating a gold-standard answer for a code-understanding benchmark.
You do NOT have access to any tools — you must derive your answer entirely from \
the documentation excerpt provided.

Your answer will be used as the ground truth to judge AI agents. It must contain \
specific facts that are ONLY found in documentation, comments, or docstrings — \
NOT derivable from reading code structure alone.

Focus on information that would be LOST if documentation were stripped:
- Design rationale and "why" explanations
- Deprecation warnings and migration guidance
- Usage caveats, edge cases, and gotchas documented in prose
- Performance characteristics described in comments
- Intended usage patterns and anti-patterns
- Historical context and backward-compatibility notes"""

_DOC_DEPENDENT_USER_PROMPT = """\
The following documentation chunk from "{repo_name}" contains information that \
would NOT be apparent from code structure alone. Generate a Q&A pair that \
specifically tests knowledge of this documentation-only information.

--- chunk ---
[{source}: {file_path}] {heading}
{content}
--- end chunk ---

Target question type: "{category}" (sub-type: "{sub_type}")

Focus by category:
- "what": Definitions, concepts, or semantics explained only in docs (not obvious from names/types)
- "why": Design rationale, trade-offs, or historical reasons stated in comments/docs
- "where": Usage guidance, recommended patterns, or integration points described in prose
- "how": Behavioral details, edge cases, or algorithms explained in documentation but \
not self-evident from implementation

Your job:
1. Identify the most valuable doc-dependent information in this chunk
2. Write a detailed answer that relies on this documentation-specific knowledge
3. Ensure the answer would be IMPOSSIBLE to produce by reading only the stripped \
source code (no comments, no docstrings, no docs)

Respond with JSON:
{{
  "answer": "A detailed answer that relies on documentation-specific information",
  "key_files": ["relative/path.py", ...],
  "doc_evidence": [
    "specific fact from the documentation that cannot be derived from code alone",
    ...
  ]
}}

Your answer MUST include at least 3 items in doc_evidence. Each item should be a \
fact that would be completely lost if docs/comments were removed."""


async def generate_answer_from_doc_only(
    chunk: DocChunk,
    repo_path: Path,
    model: str,
    repo_name: str = "",
    model_cfg: ModelConfig | None = None,
    category: str = "how",
    sub_type: str = "system_design",
) -> dict[str, Any]:
    """Generate a doc-dependent answer from a documentation chunk (no code exploration).

    Single-turn LLM call — no tools, no repo access. The answer is derived purely
    from the documentation chunk content, targeting information that would be lost
    if docs were stripped.
    """
    client = get_client(model_cfg)

    user_prompt = _DOC_DEPENDENT_USER_PROMPT.format(
        repo_name=repo_name or repo_path.name,
        source=chunk.source,
        file_path=chunk.file_path,
        heading=chunk.heading,
        content=chunk.content,
        category=category,
        sub_type=sub_type,
    )

    response = await api_call_with_retry(
        client,
        model=model,
        max_tokens=get_max_tokens(),
        system=_DOC_DEPENDENT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    raw_text = "".join(b.text for b in response.content if b.type == "text")
    answer_data = _parse_llm_response_single(raw_text)

    # Normalize: doc_evidence → code_evidence for compatibility with downstream pipeline
    if "doc_evidence" in answer_data and "code_evidence" not in answer_data:
        answer_data["code_evidence"] = answer_data.pop("doc_evidence")

    return answer_data


# =========================================================================
# Step 3.5: Verify Answer Against Documentation
# =========================================================================

_VERIFY_SYSTEM_PROMPT = """\
You are a strict fact-checker for a code-understanding benchmark. Your job is to \
compare a generated answer against the original documentation it was derived from \
and flag any contradictions, hallucinations, or unsupported claims."""

_VERIFY_USER_PROMPT = """\
Original documentation chunk:
--- doc ---
[{source}: {file_path}] {heading}
{content}
--- end doc ---

Generated gold answer:
--- answer ---
{answer}
--- end answer ---

Compare the answer against the documentation. For each claim in the answer:
- Is it supported by the documentation?
- Does it contradict the documentation?
- Is it a plausible extrapolation, or a hallucination?

Respond with JSON:
{{
  "verdict": "pass" | "fail" | "warn",
  "issues": ["issue1", ...],
  "summary": "one-line summary of verification result"
}}

Rules:
- "pass": all claims are supported or are reasonable code-level details beyond the doc scope
- "warn": minor issues — e.g. imprecise wording, but no factual errors
- "fail": clear contradiction with the documentation, or fabricated claims about behavior \
the documentation explicitly describes differently"""


async def verify_answer_against_docs(
    answer_data: dict[str, Any],
    chunk: DocChunk,
    model: str,
    model_cfg: ModelConfig | None = None,
) -> dict[str, Any]:
    """Cross-check a gold answer against the documentation chunk it was derived from.

    Returns {"verdict": "pass"|"fail"|"warn", "issues": [...], "summary": "..."}.
    This is a single LLM call (no tools needed — just text comparison).
    """
    client = get_client(model_cfg)

    user_prompt = _VERIFY_USER_PROMPT.format(
        source=chunk.source,
        file_path=chunk.file_path,
        heading=chunk.heading,
        content=chunk.content,
        answer=answer_data.get("answer", ""),
    )

    response = await _call_with_progress(
        _api_call_with_retry(
            client,
            timeout=0,  # no timeout — single-shot verification can take a while with opus
            model=model,
            max_tokens=get_verify_max_tokens(),
            system=_VERIFY_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ),
        tick_interval=5,
    )

    raw_text = "".join(b.text for b in response.content if b.type == "text")
    return _parse_llm_response_single(raw_text)


# =========================================================================
# Step 3.6: Strip-Verification Pass (doc-leakage mitigation)
# =========================================================================

_STRIP_VERIFY_SYSTEM_PROMPT = """\
You are an auditor for a code-understanding benchmark. Your job is to identify \
"doc-leakage" — claims in a gold answer that come from documentation but are \
NOT recoverable by reading the stripped source code alone.

Stripped code has ALL docstrings, comments, and documentation files removed. \
Only bare Python source remains: function/class definitions, logic, imports."""

_STRIP_VERIFY_USER_PROMPT = """\
A gold answer was generated by reading documented source code. The benchmark \
will evaluate agents on STRIPPED code (no docs/comments). We need to ensure \
every claim in the gold answer can be verified from stripped code alone.

Gold answer:
--- answer ---
{answer}
--- end answer ---

Key files referenced (stripped versions shown below):
{stripped_files}

For each factual claim in the gold answer, decide:
- KEEP: the claim is verifiable from the stripped code (function names, class \
hierarchies, imports, control flow, variable names, algorithm logic)
- REMOVE: the claim relies on documentation that has been stripped (design \
rationale stated only in docstrings, purpose descriptions from README, \
parameter semantics from docstrings, "this implements X pattern" from comments)
- REWRITE: the claim is partially verifiable — keep the code-verifiable part, \
drop the documentation-only part

Respond with JSON:
{{
  "claims": [
    {{"claim": "...", "verdict": "keep|remove|rewrite", "reason": "..."}},
    ...
  ],
  "revised_answer": "the gold answer with REMOVE claims deleted and REWRITE \
claims adjusted — preserve all KEEP claims verbatim",
  "doc_leakage_fraction": 0.0 to 1.0,
  "summary": "one-line summary"
}}

If ALL claims are KEEP, set revised_answer to the original answer unchanged."""


async def strip_verify_answer(
    answer_data: dict[str, Any],
    repo_path: Path,
    model: str,
    model_cfg: ModelConfig | None = None,
) -> dict[str, Any]:
    """Check whether a gold answer's claims are recoverable from stripped code.

    Reads the stripped versions of key_files and asks an LLM to audit each
    claim.  Returns the audit result including a revised_answer with
    doc-leakage claims removed.
    """
    from .strip import strip_python_file

    client = get_client(model_cfg)
    key_files = answer_data.get("key_files", [])
    answer_text = answer_data.get("answer", "")

    # Build stripped file contents for the prompt
    stripped_parts: list[str] = []
    for rel_path in key_files[:10]:  # cap at 10 files to stay within context
        full_path = repo_path / rel_path
        if not full_path.exists() or not full_path.is_file():
            stripped_parts.append(f"--- {rel_path} (not found) ---")
            continue
        try:
            source = full_path.read_text(errors="replace")
        except Exception:
            stripped_parts.append(f"--- {rel_path} (unreadable) ---")
            continue

        if rel_path.endswith(".py"):
            stripped_source = strip_python_file(source)
        else:
            stripped_source = source  # non-Python files: keep as-is

        # Truncate very large files
        if len(stripped_source) > 15_000:
            stripped_source = stripped_source[:15_000] + "\n... (truncated)"

        stripped_parts.append(f"--- {rel_path} ---\n{stripped_source}\n--- end {rel_path} ---")

    if not stripped_parts:
        stripped_parts.append("(no key files available)")

    stripped_files_text = "\n\n".join(stripped_parts)

    user_prompt = _STRIP_VERIFY_USER_PROMPT.format(
        answer=answer_text,
        stripped_files=stripped_files_text,
    )

    response = await _call_with_progress(
        _api_call_with_retry(
            client,
            timeout=0,
            model=model,
            max_tokens=get_verify_max_tokens(),
            system=_STRIP_VERIFY_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ),
        tick_interval=5,
    )

    raw_text = "".join(b.text for b in response.content if b.type == "text")
    return _parse_llm_response_single(raw_text)


# =========================================================================
# Step 4: Generate Question for Each Answer (agentic)
# =========================================================================

_QUESTION_SYSTEM_PROMPT = """\
You are writing questions for a code-understanding benchmark. The questions should \
sound like a curious developer asking a colleague — short, natural, and conversational.

Rules:
- One sentence, max ~25 words
- Do NOT mention file paths, directory names, or line numbers
- Do NOT use phrases like "provide a comprehensive analysis", "describe in detail", \
"trace through", "for each step identify"
- Use natural language: "What happens when...", "How does X work?", "Why does X do Y?"
- The agent being tested will see code with ALL docstrings, comments, and docs removed
- You have tools to read files, list directories, and search code to verify accuracy"""

_QUESTION_USER_PROMPT = """\
Gold answer (what the correct response should cover):
{answer}

Target question type: "{category}" (sub-type: "{sub_type}")

Write a short, natural "{category}" question that this answer would correctly respond to.

Category guidance — your question MUST match the target type:
- "what": Ask about structure, definition, or relationships. Start with "What..."
  Examples: "What components make up the caching subsystem?", \
"What subclasses inherit from BaseHandler?"
- "why": Ask about rationale, purpose, or design decisions. Start with "Why..."
  Examples: "Why does the ORM use lazy evaluation for querysets?", \
"Why is the middleware designed as a stack?"
- "where": Ask about location of features, data flow, or identifiers. Start with "Where..."
  Examples: "Where is the request routing logic implemented?", \
"Where does the signal dispatcher store registered receivers?"
- "how": Ask about implementation, algorithms, or system operation. Start with "How..."
  Examples: "How does the template engine resolve variable lookups?", \
"How does the ORM translate a .filter() call into SQL?"

Bad examples (DO NOT write like these):
- "Trace through function X in file Y and describe in detail..."
- "Provide a comprehensive architectural analysis of..."
- "For each of the following methods, explain..."

The question must be answerable ONLY by reading source code (no docs).

Respond with JSON:
{{
  "question": "...",
  "rubric": ["point1", ...]
}}"""


async def generate_question_for_answer(
    answer_data: dict[str, Any],
    chunk: DocChunk,
    repo_path: Path,
    model: str,
    model_cfg: ModelConfig | None = None,
    category: str = "how",
    sub_type: str = "system_design",
) -> dict[str, Any]:
    """Generate a question for a given gold answer using agentic tool use."""
    client = get_client(model_cfg)

    user_prompt = _QUESTION_USER_PROMPT.format(
        answer=answer_data.get("answer", ""),
        category=category,
        sub_type=sub_type,
    )

    raw_text = (
        await _run_agent_loop(
            client,
            model,
            _QUESTION_SYSTEM_PROMPT,
            user_prompt,
            repo_path,
            max_turns=get_max_turns(),
            max_tokens=get_max_tokens(),
        )
    ).text

    return _parse_llm_response_single(raw_text)


# =========================================================================
# LLM response parsing
# =========================================================================


def _parse_llm_response(text: str) -> list[dict[str, Any]]:
    """Parse LLM response as a JSON array, handling optional markdown fences."""
    cleaned = text.strip()

    # Remove markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return json.loads(_sanitize_json_string(cleaned))


def _sanitize_json_string(s: str) -> str:
    """Fix common LLM JSON mistakes that cause json.loads() to fail.

    Handles: escaped single quotes (\'), unescaped control chars, trailing commas.
    """
    # Fix escaped single quotes: \' -> ' (invalid in JSON, LLMs produce this often)
    s = s.replace("\\'", "'")
    # Fix trailing commas before } or ] (common LLM mistake)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _try_json_loads(s: str) -> dict | None:
    """Try json.loads with sanitization fallback. Returns dict or None."""
    try:
        result = json.loads(s)
        return result[0] if isinstance(result, list) else result
    except (json.JSONDecodeError, ValueError):
        pass
    # Retry with sanitized string
    try:
        result = json.loads(_sanitize_json_string(s))
        return result[0] if isinstance(result, list) else result
    except (json.JSONDecodeError, ValueError):
        return None


def _parse_llm_response_single(text: str) -> dict[str, Any]:
    """Parse LLM response as a single JSON object.

    Tries multiple strategies:
    1. Markdown fenced code block
    2. Raw JSON parse
    3. Extract first {...} from mixed text
    Each strategy tries raw first, then with JSON sanitization.
    """
    if not text or not text.strip():
        raise ValueError("Empty LLM response — agent returned no text")

    cleaned = text.strip()

    # Strategy 1: markdown fences
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL)
    if fence_match:
        result = _try_json_loads(fence_match.group(1).strip())
        if result is not None:
            return result

    # Strategy 2: direct parse
    result = _try_json_loads(cleaned)
    if result is not None:
        return result

    # Strategy 3: find first { ... } block (greedy from first { to last })
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        result = _try_json_loads(brace_match.group(0))
        if result is not None:
            return result

    # All strategies failed — show what the LLM returned
    preview = cleaned[:300]
    raise ValueError(f"Could not extract JSON from LLM response ({len(cleaned)} chars). Preview: {preview!r}")


# =========================================================================
# Step 5: Assemble Tasks & Pipeline
# =========================================================================


async def generate_tasks_for_repo(
    repo_name: str,
    repo_key: str,
    repo_description: str,
    repo_path: Path,
    model: str = "claude-sonnet-4-20250514",
    num_tasks: int | None = None,
    max_retries: int | None = None,
    chunks: list[DocChunk] | None = None,
    skip_verification: bool = False,
    model_cfg: ModelConfig | None = None,
    completed_ids: set[str] | None = None,
    output_path: Path | None = None,
    all_tasks: list[Task] | None = None,
    concurrency: int = 1,
    chunk_buffer: int = 5,
    doc_dependent: bool = False,
) -> tuple[list[Task], set[str]]:
    """Generate tasks for a single repo using the answer-first pipeline.

    If *chunks* is provided, uses them directly (already extracted and scored).
    Otherwise falls back to extracting from the repo.
    *num_tasks*: how many chunks to use. None means use the repo's tier target
    from REPO_TIERS (falls back to all chunks if repo is not in REPO_TIERS).
    *doc_dependent*: if True, generate answers from documentation only (no code
    exploration), skip strip-verification. Produces doc-dependent Q&A.

    Resume support:
    - *completed_ids*: task IDs already completed — will be skipped.
    - *output_path*: where to save tasks incrementally after each one.
    - *all_tasks*: mutable list of all tasks — new/updated tasks are appended in-place.

    Returns (new_tasks, updated_ids) where updated_ids includes both previously
    completed and newly processed task IDs.
    """
    repo_path = Path(repo_path)
    max_retries = max_retries if max_retries is not None else get_max_retries()
    if completed_ids is None:
        completed_ids = set()
    updated_ids = set(completed_ids)

    # Resolve effective task count: explicit > REPO_TIERS > all chunks
    effective_num = num_tasks if num_tasks is not None else REPO_TIERS.get(repo_key)

    def _chunk_to_source_doc(c: DocChunk) -> str:
        """Format a chunk as a readable source document string."""
        return f"[{c.source}: {c.file_path}] {c.heading}\n{c.content}"

    # Step 1 & 2: Use provided chunks or extract fresh (over-select for backup pool)
    select_total = (effective_num + chunk_buffer) if effective_num else None
    if chunks is not None:
        all_selected = select_chunks(chunks, num=select_total)
    else:
        all_chunks = extract_all_chunks(repo_path)
        if not all_chunks:
            raise ValueError(f"No documentation chunks found in {repo_path}")
        all_selected = select_chunks(all_chunks, num=select_total)

    if not all_selected:
        raise ValueError(f"No chunks passed selection in {repo_path}")

    selected = all_selected[:effective_num] if effective_num else all_selected
    backup_chunks = all_selected[effective_num:] if effective_num and len(all_selected) > effective_num else []

    # --- Balance enforcement: assign category + sub_type per chunk via round-robin ---
    _categories = [Category.WHAT, Category.WHY, Category.WHERE, Category.HOW]
    assignments: list[tuple[str, str]] = []
    for i in range(len(selected)):
        cat = _categories[i % len(_categories)]
        subs = CATEGORY_SUBTYPES[cat]
        sub = subs[(i // len(_categories)) % len(subs)]
        assignments.append((cat.value, sub.value))

    # Steps 3, 3.5 & 4: Generate answer, verify, then generate question
    new_tasks: list[Task] = []
    _state_lock = asyncio.Lock()  # protects new_tasks, updated_ids, all_tasks, _save_tasks
    _sem = asyncio.Semaphore(concurrency)

    async def _process_chunk(idx: int, chunk: DocChunk, assigned_cat: str, assigned_sub: str) -> None:
        """Process a single chunk: generate answer → verify → generate question."""
        task_id = f"{repo_key}_gen_{idx:02d}"
        total = len(selected)

        # Skip already-completed tasks (no lock needed — completed_ids is read-only here)
        if task_id in completed_ids:
            print(f"  Task {idx}/{total} ({task_id}): already completed — skipping")
            return

        async with _sem:
            # --- Step 3: Generate answer (with retries) ---
            answer_data = None
            for attempt in range(1, max_retries + 1):
                print(
                    f"  Task {idx}/{total} [{assigned_cat}/{assigned_sub}]: "
                    f"generating {'doc-dependent ' if doc_dependent else ''}answer from chunk '{chunk.heading}'"
                    f"{f' (retry {attempt}/{max_retries})' if attempt > 1 else ''} ..."
                )
                try:
                    if doc_dependent:
                        answer_data = await generate_answer_from_doc_only(
                            chunk,
                            repo_path,
                            model,
                            repo_name=repo_name,
                            model_cfg=model_cfg,
                            category=assigned_cat,
                            sub_type=assigned_sub,
                        )
                    else:
                        answer_data = await generate_answer_for_chunk(
                            chunk,
                            repo_path,
                            model,
                            repo_name=repo_name,
                            model_cfg=model_cfg,
                            category=assigned_cat,
                            sub_type=assigned_sub,
                        )
                    break  # success
                except Exception as e:
                    print(f"    Error [{type(e).__name__}]: {e!r}")
                    if attempt < max_retries:
                        wait = 2**attempt
                        print(f"    Retrying in {wait}s ...")
                        await asyncio.sleep(wait)
                    else:
                        print(f"    FAILED after {max_retries} attempts — marking task {task_id} as failed")

            if answer_data is None:
                # Save a failed task placeholder
                failed_task = Task(
                    id=task_id,
                    repo=repo_key,
                    question="",
                    category=assigned_cat,
                    sub_type=assigned_sub,
                    gold_answer="",
                    source_doc=_chunk_to_source_doc(chunk),
                    generation_status="failed",
                    generation_error="answer generation failed after max retries",
                )
                async with _state_lock:
                    new_tasks.append(failed_task)
                    updated_ids.add(task_id)
                    _append_or_replace_task(all_tasks, failed_task)
                    if output_path:
                        _save_tasks(all_tasks, output_path)
                return

            # --- Step 3.5: Verify answer against documentation (with retries) ---
            verification_verdict = None
            verification_issues: list[str] = []
            if not skip_verification:
                for attempt in range(1, max_retries + 1):
                    print(
                        f"  Task {idx}/{total}: verifying answer against docs"
                        f"{f' (retry {attempt}/{max_retries})' if attempt > 1 else ''} ...",
                        end="",
                        flush=True,
                    )
                    try:
                        verification = await verify_answer_against_docs(
                            answer_data,
                            chunk,
                            model,
                            model_cfg=model_cfg,
                        )
                        verification_verdict = verification.get("verdict", "pass")
                        summary = verification.get("summary", "")
                        verification_issues = verification.get("issues", [])
                        if verification_verdict == "fail":
                            print(f" FAIL: {summary}")
                            for issue in verification_issues:
                                print(f"      - {issue}")
                            print(f"    Skipping task {task_id} — gold answer contradicts documentation")
                        elif verification_verdict == "warn":
                            print(f" WARN: {summary}")
                        else:
                            print(f" {verification_verdict}")
                        break  # success (even if verdict is fail — that's a valid result)
                    except Exception as e:
                        print(f" error [{type(e).__name__}]: {e!r}")
                        if attempt < max_retries:
                            wait = 2**attempt
                            print(f"    Retrying in {wait}s ...")
                            await asyncio.sleep(wait)
                        else:
                            print(f"    Verification FAILED after {max_retries} attempts — proceeding without")

                if verification_verdict == "fail":
                    # Save as failed (verification rejected)
                    failed_task = Task(
                        id=task_id,
                        repo=repo_key,
                        question="",
                        category=assigned_cat,
                        sub_type=assigned_sub,
                        gold_answer=answer_data.get("answer", ""),
                        key_files=answer_data.get("key_files", []),
                        source_doc=_chunk_to_source_doc(chunk),
                        verification_verdict="fail",
                        verification_issues=verification_issues,
                        strip_verify_leakage=None,
                        strip_verify_summary=None,
                        generation_status="failed",
                        generation_error="verification failed — answer contradicts documentation",
                    )
                    async with _state_lock:
                        new_tasks.append(failed_task)
                        updated_ids.add(task_id)
                        _append_or_replace_task(all_tasks, failed_task)
                        if output_path:
                            _save_tasks(all_tasks, output_path)
                    return
            else:
                print(f"  Task {idx}/{total}: skipping verification (--skip-verification)")

            # --- Step 3.6: Strip-verification pass (doc-leakage mitigation) ---
            # Skip for doc-dependent mode (we WANT doc-dependent answers)
            strip_leakage: float | None = None
            strip_summary: str | None = None
            if not skip_verification and not doc_dependent:
                for attempt in range(1, max_retries + 1):
                    print(
                        f"  Task {idx}/{total}: strip-verifying answer"
                        f"{f' (retry {attempt}/{max_retries})' if attempt > 1 else ''} ...",
                        end="",
                        flush=True,
                    )
                    try:
                        sv_result = await strip_verify_answer(
                            answer_data,
                            repo_path,
                            model,
                            model_cfg=model_cfg,
                        )
                        strip_leakage = sv_result.get("doc_leakage_fraction", 0.0)
                        strip_summary = sv_result.get("summary", "")
                        revised = sv_result.get("revised_answer", "")

                        if strip_leakage is not None and strip_leakage > 0.5:
                            print(f" HIGH LEAKAGE ({strip_leakage:.0%}): {strip_summary}")
                            # Replace the answer with the revised version
                            if revised and revised != answer_data.get("answer", ""):
                                print(f"    Using revised answer (doc-leakage claims removed)")
                                answer_data["answer"] = revised
                        elif strip_leakage is not None and strip_leakage > 0.0:
                            print(f" leakage {strip_leakage:.0%}: {strip_summary}")
                            # Moderate leakage — use revised answer if available
                            if revised and revised != answer_data.get("answer", ""):
                                answer_data["answer"] = revised
                        else:
                            print(f" clean")
                        break
                    except Exception as e:
                        print(f" error [{type(e).__name__}]: {e!r}")
                        if attempt < max_retries:
                            wait = 2**attempt
                            print(f"    Retrying in {wait}s ...")
                            await asyncio.sleep(wait)
                        else:
                            print(f"    Strip-verification FAILED after {max_retries} attempts — proceeding without")

            # --- Step 4: Generate question (with retries) ---
            question_data = None
            for attempt in range(1, max_retries + 1):
                print(
                    f"  Task {idx}/{total}: generating question"
                    f"{f' (retry {attempt}/{max_retries})' if attempt > 1 else ''} ...",
                    end="",
                    flush=True,
                )
                try:
                    question_data = await generate_question_for_answer(
                        answer_data,
                        chunk,
                        repo_path,
                        model,
                        model_cfg=model_cfg,
                        category=assigned_cat,
                        sub_type=assigned_sub,
                    )
                    print(" done")
                    break  # success
                except Exception as e:
                    print(f" error [{type(e).__name__}]: {e!r}")
                    if attempt < max_retries:
                        wait = 2**attempt
                        print(f"    Retrying in {wait}s ...")
                        await asyncio.sleep(wait)
                    else:
                        print(f"    FAILED after {max_retries} attempts — marking task {task_id} as failed")

            if question_data is None:
                # Save a failed task with the answer we got
                failed_task = Task(
                    id=task_id,
                    repo=repo_key,
                    question="",
                    category=assigned_cat,
                    sub_type=assigned_sub,
                    gold_answer=answer_data.get("answer", ""),
                    key_files=answer_data.get("key_files", []),
                    source_doc=_chunk_to_source_doc(chunk),
                    verification_verdict=verification_verdict,
                    verification_issues=verification_issues,
                    strip_verify_leakage=strip_leakage,
                    strip_verify_summary=strip_summary,
                    generation_status="failed",
                    generation_error="question generation failed after max retries",
                )
                async with _state_lock:
                    new_tasks.append(failed_task)
                    updated_ids.add(task_id)
                    _append_or_replace_task(all_tasks, failed_task)
                    if output_path:
                        _save_tasks(all_tasks, output_path)
                return

            # Assemble completed Task
            task = Task(
                id=task_id,
                repo=repo_key,
                question=question_data.get("question", ""),
                category=assigned_cat,
                sub_type=assigned_sub,
                gold_answer=answer_data.get("answer", ""),
                rubric=question_data.get("rubric", []),
                key_files=answer_data.get("key_files", []),
                source_doc=_chunk_to_source_doc(chunk),
                verification_verdict=verification_verdict,
                verification_issues=verification_issues,
                strip_verify_leakage=strip_leakage,
                strip_verify_summary=strip_summary,
                generation_status="completed",
            )
            async with _state_lock:
                new_tasks.append(task)
                updated_ids.add(task_id)
                _append_or_replace_task(all_tasks, task)
                if output_path:
                    _save_tasks(all_tasks, output_path)
            print(f"  Task {task_id}: saved ✓")

    # Phase 1: Launch all primary chunks concurrently (bounded by semaphore)
    await asyncio.gather(*[
        _process_chunk(idx, chunk, *assignments[idx - 1])
        for idx, chunk in enumerate(selected, 1)
    ])

    # Phase 2: Retry failed slots with backup chunks
    if backup_chunks:
        backup_iter = iter(backup_chunks)
        exhausted = False
        while not exhausted:
            failed_indices = []
            for idx in range(1, len(selected) + 1):
                task_id = f"{repo_key}_gen_{idx:02d}"
                if task_id in completed_ids:
                    continue  # was already completed before this run
                # Check if this task failed in new_tasks
                is_failed = any(t.id == task_id and t.generation_status == "failed" for t in new_tasks)
                is_completed = any(t.id == task_id and t.generation_status == "completed" for t in new_tasks)
                if is_failed and not is_completed:
                    failed_indices.append(idx)
            if not failed_indices:
                break
            retried_any = False
            for idx in failed_indices:
                backup_chunk = next(backup_iter, None)
                if backup_chunk is None:
                    exhausted = True
                    break
                cat, sub = assignments[idx - 1]
                task_id = f"{repo_key}_gen_{idx:02d}"
                print(f"  Retrying {task_id} with backup chunk '{backup_chunk.heading}' ...")
                await _process_chunk(idx, backup_chunk, cat, sub)
                retried_any = True
            if not retried_any:
                break

    # Step 5: Final validation — check category distribution
    completed_tasks = [t for t in new_tasks if t.generation_status == "completed"]
    if completed_tasks:
        raw_tasks = [t.model_dump() for t in completed_tasks]
        # Convert enum values to strings for validation
        for rt in raw_tasks:
            for k, v in rt.items():
                if hasattr(v, "value"):
                    rt[k] = v.value
        validation_errors = validate_generated_tasks(raw_tasks, repo_path)
        if validation_errors:
            print(f"  Validation warnings: {validation_errors}")

    return new_tasks, updated_ids


def validate_generated_tasks(tasks: list[dict[str, Any]], repo_path: Path) -> list[str]:
    """Validate generated tasks against the actual repo.

    Returns a list of error messages (empty if valid).
    """
    errors: list[str] = []
    repo_path = Path(repo_path)

    # Check category distribution — expect roughly balanced across what/why/where/how
    categories = [t.get("category") for t in tasks]
    cat_counts = {c: categories.count(c) for c in set(categories)}
    n = len(tasks)
    expected_per_cat = n / 4  # balanced 4-way split

    for cat in ("what", "why", "where", "how"):
        count = cat_counts.get(cat, 0)
        # Warn if any category has zero tasks or is severely imbalanced
        if count == 0 and n >= 4:
            errors.append(f"No '{cat}' tasks generated (expected ~{expected_per_cat:.0f})")

    # Check key_files exist
    for task in tasks:
        for kf in task.get("key_files", []):
            full_path = repo_path / kf
            if not full_path.exists():
                errors.append(f"Task {task.get('id')}: key_file '{kf}' does not exist")

    return errors


def _append_or_replace_task(all_tasks: list[Task] | None, task: Task) -> None:
    """Append a task to the list, replacing any existing task with the same ID."""
    if all_tasks is None:
        return
    for i, t in enumerate(all_tasks):
        if t.id == task.id:
            all_tasks[i] = task
            return
    all_tasks.append(task)


def _save_tasks(tasks: list[Task], output_path: Path) -> None:
    """Save tasks to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = [t.model_dump() for t in tasks]
    output_path.write_text(json.dumps(output_data, indent=2))


def _load_existing_tasks(output_path: Path) -> list[Task]:
    """Load existing tasks from output file for resume support."""
    if not output_path.exists():
        return []
    try:
        data = json.loads(output_path.read_text())
        return [Task(**t) for t in data]
    except Exception:
        return []


async def generate_all_tasks(
    repos_dir: Path,
    repos_json: Path,
    output_path: Path,
    model: str = "claude-sonnet-4-20250514",
    num_tasks: int | None = None,
    chunks_path: Path | None = None,
    skip_verification: bool = False,
    model_cfg: ModelConfig | None = None,
    concurrency: int = 1,
    chunk_buffer: int = 5,
    doc_dependent: bool = False,
    exclude_chunks_from: Path | None = None,
) -> list[Task]:
    """Generate tasks for all repos and write to output_path.

    Supports resume: loads existing tasks from output_path, skips completed
    ones, retries failed ones, and generates remaining tasks.  Each task is
    saved immediately after completion (success or failure).

    *exclude_chunks_from*: path to an existing tasks.json — chunks used in
    those tasks will be excluded from selection (prevents overlap between sets).
    """
    repos = json.loads(repos_json.read_text())

    # Load pre-extracted chunks if available
    chunks_by_repo: dict[str, list[DocChunk]] = {}
    if chunks_path and chunks_path.exists():
        chunks_by_repo = load_chunks(chunks_path)
        print(f"Loaded pre-extracted chunks from {chunks_path}")

    # Exclude chunks already used in another task set
    if exclude_chunks_from and exclude_chunks_from.exists():
        exclude_tasks = json.loads(exclude_chunks_from.read_text())
        # Build exclusion set: (repo, file_path, heading_prefix)
        used_chunks: set[tuple[str, str, str]] = set()
        for t in exclude_tasks:
            src = t.get("source_doc", "")
            repo = t.get("repo", "")
            # source_doc format: "[{source}: {file_path}] {heading}\n{content}"
            match = re.match(r"\[[^:]+:\s*([^\]]+)\]\s*(.+?)(?:\n|$)", src)
            if match and repo:
                used_chunks.add((repo, match.group(1).strip(), match.group(2).strip()))
        # Filter out used chunks from each repo
        for repo_key, chunks in chunks_by_repo.items():
            before = len(chunks)
            chunks_by_repo[repo_key] = [
                c for c in chunks
                if (repo_key, c.file_path, c.heading) not in used_chunks
            ]
            after = len(chunks_by_repo[repo_key])
            if before != after:
                print(f"  {repo_key}: excluded {before - after} already-used chunks ({after} remaining)")
        print(f"Excluded chunks from {exclude_chunks_from} ({len(used_chunks)} total)")

    # Resume support: load existing tasks
    existing_tasks = _load_existing_tasks(output_path)
    existing_by_id: dict[str, Task] = {t.id: t for t in existing_tasks}
    completed_ids = {t.id for t in existing_tasks if t.generation_status == "completed"}
    failed_ids = {t.id for t in existing_tasks if t.generation_status == "failed"}
    if existing_tasks:
        print(
            f"Resuming: {len(completed_ids)} completed, {len(failed_ids)} failed, "
            f"{len(existing_tasks)} total existing tasks"
        )

    # Build the full task list — we'll update it incrementally
    all_tasks: list[Task] = list(existing_tasks)

    for repo_key, info in repos.items():
        if not info.get("enabled", True):
            print(f"Skipping {repo_key} (disabled)")
            continue
        repo_path = repos_dir / repo_key
        if not repo_path.exists():
            print(f"Skipping {repo_key} — not cloned")
            continue

        label = f"{num_tasks}" if num_tasks else "all"
        print(f"Generating {label} tasks for {repo_key} ...")
        new_tasks, repo_updated_ids = await generate_tasks_for_repo(
            repo_name=info.get("url", repo_key).rstrip("/").rsplit("/", 1)[-1],
            repo_key=repo_key,
            repo_description=info.get("description", ""),
            repo_path=repo_path,
            model=model,
            num_tasks=num_tasks,
            chunks=chunks_by_repo.get(repo_key),
            skip_verification=skip_verification,
            model_cfg=model_cfg,
            completed_ids=completed_ids,
            output_path=output_path,
            all_tasks=all_tasks,
            concurrency=concurrency,
            chunk_buffer=chunk_buffer,
            doc_dependent=doc_dependent,
        )
        completed_ids.update(repo_updated_ids)
        new_completed = sum(1 for t in new_tasks if t.generation_status == "completed")
        new_failed = sum(1 for t in new_tasks if t.generation_status == "failed")
        print(f"  {repo_key}: {new_completed} completed, {new_failed} failed ({len(new_tasks)} processed)")

    # Final save
    _save_tasks(all_tasks, output_path)
    completed = sum(1 for t in all_tasks if t.generation_status == "completed")
    failed = sum(1 for t in all_tasks if t.generation_status == "failed")
    print(f"\nDone: {completed} completed, {failed} failed, {len(all_tasks)} total")
    print(f"Wrote to {output_path}")

    return all_tasks
