"""Shared agentic infrastructure and built-in agent implementations.

This module contains:
1. Repo exploration tools (read_file, list_directory, search_code)
2. The core multi-turn agent loop
3. Built-in agent callables for benchmark evaluation
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from .client import UnifiedClient, get_api_timeout, get_client, get_max_retries

# =========================================================================
# Tool definitions
# =========================================================================


def make_repo_tools() -> list[dict]:
    """Return tool definitions for repo exploration."""
    return [
        {
            "name": "read_file",
            "description": (
                "Read the contents of a file. Returns numbered lines and a header "
                "showing the range and total line count. For large files, use "
                "start_line and num_lines to read in chunks."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within the repo",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to read (1-based, default: 1)",
                    },
                    "num_lines": {
                        "type": "integer",
                        "description": "Number of lines to read (default: entire file)",
                    },
                },
                "required": ["path"],
            },
        },
        {
            "name": "list_directory",
            "description": "List files and subdirectories in a directory.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path (empty string for root)",
                    }
                },
                "required": ["path"],
            },
        },
        {
            "name": "search_code",
            "description": "Search for a regex pattern across code and documentation files in the repo "
            "(.py, .md, .rst, .txt). "
            "Uses Python regex syntax (case-insensitive). Falls back to literal match on invalid regex.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern to search for (e.g. 'def test_.*fixture', 'class.*Mixin')",
                    }
                },
                "required": ["pattern"],
            },
        },
    ]


# =========================================================================
# Tool execution
# =========================================================================


def _resolve_within_repo(repo_path: Path, rel: str) -> Path:
    """Resolve a relative path and ensure it stays within the repo root."""
    target = (repo_path / rel).resolve()
    if not str(target).startswith(str(repo_path.resolve())):
        raise PermissionError(f"Path escapes repository: {rel}")
    return target


def execute_tool(name: str, input_args: dict, repo_path: Path) -> str:
    """Execute a repo exploration tool and return the result string."""
    repo_path = Path(repo_path)

    if name == "read_file":
        rel = input_args["path"]
        target = _resolve_within_repo(repo_path, rel)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel}")
        all_lines = target.read_text(errors="replace").splitlines()
        total = len(all_lines)

        start = max(1, input_args.get("start_line", 1))
        num = input_args.get("num_lines")
        if num is not None:
            end = min(start + num - 1, total)
        else:
            end = total
        selected = all_lines[start - 1 : end]

        # Build numbered output with header
        numbered = [f"{start + i:>6}\t{line}" for i, line in enumerate(selected)]
        header = f"[{rel}] lines {start}-{end} of {total}"
        output = header + "\n" + "\n".join(numbered)

        # Safety limit
        if len(output) > 50_000:
            output = output[:50_000] + "\n... (truncated at 50k chars)"
        return output

    elif name == "list_directory":
        rel = input_args.get("path", "")
        target = _resolve_within_repo(repo_path, rel) if rel else repo_path
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {rel}")
        entries = []
        for entry in sorted(os.listdir(target)):
            full = target / entry
            prefix = "d/" if full.is_dir() else ""
            entries.append(f"{prefix}{entry}")
        return "\n".join(entries)

    elif name == "search_code":
        pattern = input_args["pattern"]
        # Try to compile as regex (case-insensitive); fall back to literal
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
            use_regex = True
        except re.error:
            compiled = None
            use_regex = False
        results: list[str] = []
        total_chars = 0
        _search_extensions = ("*.py", "*.md", "*.rst", "*.txt")
        search_files = sorted(
            f for ext in _search_extensions for f in repo_path.rglob(ext)
        )
        for py_file in search_files:
            try:
                lines = py_file.read_text(errors="replace").splitlines()
            except Exception:
                continue
            rel = str(py_file.relative_to(repo_path))
            for line_num, line in enumerate(lines, 1):
                matched = compiled.search(line) if use_regex else (pattern in line)
                if matched:
                    entry = f"{rel}:{line_num}: {line}"
                    total_chars += len(entry) + 1
                    if total_chars > 20_000:
                        results.append("... (truncated at 20k chars)")
                        return "\n".join(results)
                    results.append(entry)
        return "\n".join(results) if results else f"No matches found for '{pattern}'"

    else:
        raise ValueError(f"Unknown tool: {name}")


# =========================================================================
# API helpers
# =========================================================================


def sanitize_content_blocks(content) -> list[dict]:
    """Convert SDK response content blocks to plain dicts with only expected fields.

    Some API proxies (e.g. Bedrock) reject extra fields like 'text' on tool_use
    blocks. This strips everything down to the canonical schema.
    """
    sanitized: list[dict] = []
    for block in content:
        if block.type == "text":
            sanitized.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            sanitized.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                }
            )
    return sanitized


async def api_call_with_retry(client, max_retries: int | None = None, timeout: float | None = None, **kwargs):
    """Call client.create_message with retry + exponential backoff for 429/5xx.

    *max_retries*: defaults to config's max_retries (3).
    *timeout*: per-call timeout in seconds, defaults to config's api_timeout (30).
    Prevents hanging on slow proxies or network issues.
    """
    if max_retries is None:
        max_retries = get_max_retries()
    if timeout is None:
        timeout = get_api_timeout()
    for attempt in range(max_retries):
        try:
            coro = client.create_message(**kwargs)
            if timeout and timeout > 0:
                return await asyncio.wait_for(coro, timeout=timeout)
            else:
                return await coro
        except asyncio.TimeoutError:
            if attempt < max_retries - 1:
                wait = 2**attempt * 5
                print(f"    API call timed out ({timeout}s), retrying in {wait}s ...")
                await asyncio.sleep(wait)
            else:
                raise TimeoutError(f"API call timed out after {max_retries} attempts ({timeout}s each)")
        except anthropic.RateLimitError:
            if attempt < max_retries - 1:
                wait = 2**attempt * 5  # 5s, 10s, 20s
                print(f"    Rate limited, retrying in {wait}s ...")
                await asyncio.sleep(wait)
            else:
                raise
        except anthropic.InternalServerError:
            if attempt < max_retries - 1:
                wait = 2**attempt * 3
                print(f"    Server error, retrying in {wait}s ...")
                await asyncio.sleep(wait)
            else:
                raise


# =========================================================================
# Core agent loop
# =========================================================================


@dataclass
class AgentResult:
    """Result from an agent run, including the trajectory for analysis."""

    text: str
    files_read: list[str] = field(default_factory=list)
    trajectory: list[dict] = field(default_factory=list)


_DEFAULT_CONTEXT_BUDGET = 200_000  # chars across all tool results
_TRUNCATED_PLACEHOLDER = "[earlier tool result truncated to save context]"


def _estimate_messages_chars(messages: list[dict]) -> int:
    """Rough char count of all message content (for budget tracking)."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += len(block.get("content", "")) + len(block.get("text", ""))
    return total


def _trim_oldest_tool_results(messages: list[dict], budget: int) -> None:
    """Replace the content of the oldest tool_result blocks until under budget.

    Walks messages from oldest to newest, replacing tool_result content with
    a short placeholder.  Skips error results (they're already short).
    Preserves the most recent 2 user messages with tool results untouched.
    """
    # Find indices of user messages that contain tool_results
    tool_msg_indices = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
    ]
    # Protect the most recent 2 tool-result messages
    trimmable = tool_msg_indices[:-2] if len(tool_msg_indices) > 2 else []

    for idx in trimmable:
        if _estimate_messages_chars(messages) <= budget:
            return
        msg = messages[idx]
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result" and not block.get("is_error"):
                block["content"] = _TRUNCATED_PLACEHOLDER


async def run_agent_loop(
    client: UnifiedClient,
    model: str,
    system_prompt: str,
    user_prompt: str,
    repo_path: Path,
    max_turns: int = 15,
    max_tokens: int | None = 4096,
    context_budget: int = _DEFAULT_CONTEXT_BUDGET,
) -> AgentResult:
    """Core agentic loop: let the LLM use tools to explore the repo, then return result with trajectory."""
    tools = make_repo_tools()
    messages: list[dict] = [{"role": "user", "content": user_prompt}]

    # Accumulate text from all turns — the final JSON may come from any turn
    all_text_parts: list[str] = []
    files_read: list[str] = []

    # When nearing the turn limit, warn the agent to wrap up
    _BUDGET_WARNING = (
        "You are running low on turns. Stop exploring and produce "
        "your final JSON response NOW based on what you have learned "
        "so far. Do NOT make any more tool calls."
    )
    budget_warn_at = max(1, max_turns - 3)  # warn 3 turns before limit

    response = None
    for turn in range(max_turns):
        # Inject budget warning near the limit
        if turn == budget_warn_at:
            messages.append(
                {
                    "role": "user",
                    "content": _BUDGET_WARNING,
                }
            )
        print(f"      turn {turn + 1}/{max_turns}: calling API ...", end="", flush=True)
        try:
            response = await api_call_with_retry(
                client,
                model=model,
                max_tokens=max_tokens,
                system=system_prompt,
                tools=tools,
                messages=messages,
            )
        except Exception as e:
            print(f" FAILED [{type(e).__name__}]: {e!r}")
            raise

        # Collect any text blocks from this turn
        turn_text = "".join(b.text for b in response.content if b.type == "text")
        if turn_text.strip():
            all_text_parts.append(turn_text)

        if response.stop_reason == "end_turn":
            print(f" done (end_turn)")
            # Append the final assistant message so it appears in the trajectory
            messages.append(
                {
                    "role": "assistant",
                    "content": sanitize_content_blocks(response.content),
                }
            )
            # Prefer the last turn's text (most likely to be the final JSON)
            text = turn_text if turn_text.strip() else "\n".join(all_text_parts)
            return AgentResult(text=text, files_read=files_read, trajectory=messages)

        if response.stop_reason == "tool_use":
            tool_names = [b.name for b in response.content if b.type == "tool_use"]
            print(f" tools: {', '.join(tool_names)}")
            # Sanitize content blocks to avoid extra fields rejected by proxies
            messages.append(
                {
                    "role": "assistant",
                    "content": sanitize_content_blocks(response.content),
                }
            )
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    if block.name == "read_file":
                        files_read.append(block.input.get("path", ""))
                    try:
                        result = execute_tool(block.name, block.input, repo_path)
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            }
                        )
                    except Exception as e:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": str(e),
                                "is_error": True,
                            }
                        )
            messages.append({"role": "user", "content": tool_results})

            # Trim oldest tool results if context budget exceeded
            if _estimate_messages_chars(messages) > context_budget:
                _trim_oldest_tool_results(messages, context_budget)
        else:
            # max_tokens or other stop — still capture the final response in trajectory
            messages.append(
                {
                    "role": "assistant",
                    "content": sanitize_content_blocks(response.content),
                }
            )
            break

    return AgentResult(text="\n".join(all_text_parts), files_read=files_read, trajectory=messages)


# =========================================================================
# Built-in agent implementation
# =========================================================================

_STRIPPED_SYSTEM_PROMPT = """\
You are a code understanding agent. You have tools to read files, list directories, \
and search code in a Python repository.

Your job: answer the user's question about this codebase by exploring the actual \
source code. The repository has been stripped of all docstrings, comments, and \
documentation files — you must derive your understanding from code structure, \
naming conventions, control flow, and type signatures alone.

Be specific: reference concrete file paths, function names, class names, and \
line-level details. Do not guess — use the tools to verify before answering."""

_ORIGINAL_SYSTEM_PROMPT = """\
You are a code understanding agent. You have tools to read files, list directories, \
and search code in a Python repository.

Your job: answer the user's question about this codebase by exploring the source \
code AND its documentation. The repository includes full docstrings, comments, \
and documentation files (.md, .rst, .txt) — use ALL of these to build a thorough \
understanding.

Strategy: start by searching for relevant documentation (README, docs/, CHANGELOG, \
.rst/.md files) and reading docstrings in source files. Documentation often contains \
design rationale, usage caveats, deprecation warnings, and migration guidance that \
cannot be inferred from code structure alone.

Be specific: reference concrete file paths, function names, class names, and \
line-level details. Do not guess — use the tools to verify before answering."""

# Keep backward-compatible alias
_AGENTIC_SYSTEM_PROMPT = _STRIPPED_SYSTEM_PROMPT


async def agentic_agent(
    repo_path: str,
    question: str,
    *,
    model: str,
    client: UnifiedClient | None = None,
    max_turns: int = 15,
    max_tokens: int | None = 4096,
    condition: str = "stripped",
) -> AgentResult:
    """Multi-turn agentic agent with tool use. Returns AgentResult with text, files_read, trajectory."""
    client = client or get_client()

    if condition == "original":
        system_prompt = _ORIGINAL_SYSTEM_PROMPT
    else:
        system_prompt = _STRIPPED_SYSTEM_PROMPT

    return await run_agent_loop(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_prompt=question,
        repo_path=Path(repo_path),
        max_turns=max_turns,
        max_tokens=max_tokens,
    )


_CLOSED_BOOK_SYSTEM_PROMPT = """\
You are a software engineering expert. Answer the following question about a \
Python repository based on your knowledge and reasoning. You do NOT have access \
to the actual source code — answer from memory and general understanding only.

Be as specific as you can: mention file paths, function names, class names, and \
implementation details if you know them. If you are unsure, say so explicitly."""


async def closed_book_agent(
    question: str,
    *,
    model: str,
    client: UnifiedClient | None = None,
    max_tokens: int | None = 4096,
) -> AgentResult:
    """Single-turn agent with no repo access (closed-book condition)."""
    client = client or get_client()

    response = await api_call_with_retry(
        client,
        model=model,
        max_tokens=max_tokens,
        system=_CLOSED_BOOK_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    )

    text = "".join(b.text for b in response.content if b.type == "text")
    return AgentResult(
        text=text,
        files_read=[],
        trajectory=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": text},
        ],
    )
