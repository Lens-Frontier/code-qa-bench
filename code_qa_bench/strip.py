"""Strip docstrings, comments, and documentation files from repos."""

from __future__ import annotations

import ast
import io
import shutil
import tokenize
import warnings
from pathlib import Path

# Documentation file patterns to remove
_DOC_PATTERNS = [
    "README*",
    "*.md",
    "*.rst",
    "CHANGELOG*",
    "CONTRIBUTING*",
]

_DOC_DIRS = ["docs", "doc", ".git"]


def _find_docstring_info(source: str) -> list[tuple[int, int, bool]]:
    """Find docstrings in source and whether they are the sole body statement.

    Returns list of (start_line, end_line, needs_pass) tuples.
    Lines are 1-indexed, inclusive. needs_pass is True when the docstring is
    the only statement in its parent body (class/function), so removing it
    would leave an empty body.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return []

    results: list[tuple[int, int, bool]] = []

    def _check_body(body: list[ast.stmt], is_module: bool = False) -> None:
        if not body:
            return
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            needs_pass = not is_module and len(body) == 1
            results.append((first.lineno, first.end_lineno or first.lineno, needs_pass))

    # Module-level docstring — never needs pass
    _check_body(tree.body, is_module=True)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _check_body(node.body)

    return results


def _strip_docstrings(source: str) -> str:
    """Remove docstrings from Python source, preserving all other formatting.

    When a docstring is the only statement in a body, replaces it with ``pass``
    to keep the file syntactically valid.
    """
    info = _find_docstring_info(source)
    if not info:
        return source

    lines = source.splitlines(keepends=True)

    # Build a map: line_number -> action
    skip_lines: set[int] = set()
    # For "needs_pass" docstrings, replace the first line with `pass` and skip the rest
    pass_replacements: dict[int, str] = {}

    for start, end, needs_pass in info:
        if needs_pass:
            # Determine indentation from the docstring's first line
            first_line = lines[start - 1]
            indent = first_line[: len(first_line) - len(first_line.lstrip())]
            pass_replacements[start] = indent + "pass\n"
            for line_no in range(start + 1, end + 1):
                skip_lines.add(line_no)
        else:
            for line_no in range(start, end + 1):
                skip_lines.add(line_no)

    result_lines: list[str] = []
    for i, line in enumerate(lines, 1):
        if i in pass_replacements:
            result_lines.append(pass_replacements[i])
        elif i not in skip_lines:
            result_lines.append(line)

    return "".join(result_lines)


def _strip_comments(source: str) -> str:
    """Remove comments from Python source using tokenize.

    Full-line comments → remove entire line.
    Inline comments → truncate at comment start.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        return source

    lines = source.splitlines(keepends=True)
    # Collect comment info: line_no (1-indexed) -> (col_offset, is_full_line)
    comment_lines: dict[int, int] = {}
    full_line_comments: set[int] = set()

    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            line_no = tok.start[0]
            col = tok.start[1]
            # Check if it's a full-line comment (only whitespace before #)
            if line_no <= len(lines):
                text_before = lines[line_no - 1][:col]
                if text_before.strip() == "":
                    full_line_comments.add(line_no)
                else:
                    comment_lines[line_no] = col

    result: list[str] = []
    for i, line in enumerate(lines, 1):
        if i in full_line_comments:
            continue  # Remove entire line
        if i in comment_lines:
            col = comment_lines[i]
            trimmed = line[:col].rstrip()
            # Preserve the newline
            if line.endswith("\n"):
                result.append(trimmed + "\n")
            else:
                result.append(trimmed)
        else:
            result.append(line)
    return "".join(result)


def strip_python_file(source: str) -> str:
    """Strip docstrings and comments from a Python source string.

    Order: docstrings first (AST), then comments (tokenize).
    Falls back to tokenize-only if AST parsing fails.
    """
    if not source.strip():
        return source

    # Try AST-based docstring stripping first
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(source)
        result = _strip_docstrings(source)
    except SyntaxError:
        # Fall back to comment-only stripping
        result = source

    result = _strip_comments(result)
    return result


def strip_repo(repo_name: str, src_dir: Path, dest_dir: Path) -> Path:
    """Copy a repo from src_dir to dest_dir, then strip it in-place.

    Returns the path to the stripped repo.
    """
    src = Path(src_dir) / repo_name
    dest = Path(dest_dir) / repo_name

    if dest.exists():
        shutil.rmtree(dest)

    shutil.copytree(src, dest)

    # Remove documentation directories
    for dir_name in _DOC_DIRS:
        dir_path = dest / dir_name
        if dir_path.is_dir():
            shutil.rmtree(dir_path)

    # Remove documentation files (glob patterns)
    for pattern in _DOC_PATTERNS:
        for f in dest.rglob(pattern):
            if f.is_file():
                f.unlink()

    # Strip Python files in-place
    for py_file in dest.rglob("*.py"):
        try:
            source = py_file.read_text(errors="replace")
            stripped = strip_python_file(source)
            py_file.write_text(stripped)
        except Exception:
            # Binary or unreadable files — skip
            pass

    return dest


def strip_all_repos(src_dir: Path, dest_dir: Path, repos_json: Path | None = None) -> None:
    """Strip all repos found in src_dir into dest_dir.

    If repos_json is provided, only strip repos with "enabled": true.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    if repos_json and repos_json.exists():
        import json

        all_repos = json.loads(repos_json.read_text())
        enabled_names = {k for k, v in all_repos.items() if v.get("enabled", True)}
    else:
        enabled_names = None

    repos = [d for d in Path(src_dir).iterdir() if d.is_dir() and d.name != ".git"]
    count = 0
    for repo_path in sorted(repos):
        if repo_path.name.startswith("."):
            continue
        if enabled_names is not None and repo_path.name not in enabled_names:
            print(f"Skipping {repo_path.name} (disabled)")
            continue
        print(f"Stripping {repo_path.name} ...")
        strip_repo(repo_path.name, src_dir, dest_dir)
        count += 1

    print(f"Done — stripped {count} repos into {dest_dir}")
