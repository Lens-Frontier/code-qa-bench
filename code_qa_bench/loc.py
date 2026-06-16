"""Lines-of-code counter using cloc (with pure-Python fallback).

Uses ``cloc --json`` when available for accurate counting across all
languages.  Falls back to a simple Python-based counter if cloc is not
installed.  Results can be cached to disk and reloaded later.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class LangSummary:
    language: str = ""
    files: int = 0
    code: int = 0
    comment: int = 0
    blank: int = 0

    @property
    def total(self) -> int:
        return self.code + self.comment + self.blank


@dataclass
class RepoLOC:
    repo: str = ""
    languages: list[LangSummary] = field(default_factory=list)

    @property
    def total_code(self) -> int:
        return sum(l.code for l in self.languages)

    @property
    def total_files(self) -> int:
        return sum(l.files for l in self.languages)

    @property
    def total_lines(self) -> int:
        return sum(l.total for l in self.languages)


# ---------------------------------------------------------------------------
# cloc-based counting (preferred)
# ---------------------------------------------------------------------------


def _has_cloc() -> bool:
    return shutil.which("cloc") is not None


def _count_repo_cloc(repo_path: Path) -> RepoLOC:
    """Count LOC using ``cloc --json``."""
    result = subprocess.run(
        ["cloc", "--json", "--quiet", str(repo_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    data = json.loads(result.stdout)

    langs: list[LangSummary] = []
    for key, val in data.items():
        if key in ("header", "SUM"):
            continue
        if not isinstance(val, dict) or "code" not in val:
            continue
        langs.append(
            LangSummary(
                language=key,
                files=val.get("nFiles", 0),
                code=val.get("code", 0),
                comment=val.get("comment", 0),
                blank=val.get("blank", 0),
            )
        )

    langs.sort(key=lambda l: l.code, reverse=True)
    return RepoLOC(repo=repo_path.name, languages=langs)


# ---------------------------------------------------------------------------
# Pure-Python fallback
# ---------------------------------------------------------------------------

# (extensions, single-line comment prefix, block comment start/end or None)
_LANGUAGES: dict[str, tuple[list[str], str | None, tuple[str, str] | None]] = {
    "Python": ([".py"], "#", ('"""', '"""')),
    "JavaScript": ([".js", ".mjs", ".cjs"], "//", ("/*", "*/")),
    "TypeScript": ([".ts", ".tsx"], "//", ("/*", "*/")),
    "Java": ([".java"], "//", ("/*", "*/")),
    "C": ([".c", ".h"], "//", ("/*", "*/")),
    "C++": ([".cpp", ".cc", ".cxx", ".hpp", ".hxx"], "//", ("/*", "*/")),
    "Go": ([".go"], "//", ("/*", "*/")),
    "Rust": ([".rs"], "//", ("/*", "*/")),
    "Ruby": ([".rb"], "#", ("=begin", "=end")),
    "Shell": ([".sh", ".bash", ".zsh"], "#", None),
    "YAML": ([".yml", ".yaml"], "#", None),
    "TOML": ([".toml"], "#", None),
    "JSON": ([".json"], None, None),
    "Markdown": ([".md", ".mdx"], None, None),
    "HTML": ([".html", ".htm"], None, ("<!--", "-->")),
    "CSS": ([".css"], None, ("/*", "*/")),
    "SQL": ([".sql"], "--", ("/*", "*/")),
}

_EXT_MAP: dict[str, str] = {}
for _lang, (_exts, _, _) in _LANGUAGES.items():
    for _ext in _exts:
        _EXT_MAP[_ext] = _lang

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "venv",
    ".venv",
    "env",
    ".env",
    "build",
    "dist",
    "egg-info",
    ".eggs",
}


def _count_file_py(path: Path, language: str) -> tuple[int, int, int]:
    """Return (code, comment, blank) for a single file."""
    _, line_comment, block_comment = _LANGUAGES[language]
    code = comment = blank = 0
    try:
        lines = path.read_text(errors="replace").splitlines()
    except Exception:
        return 0, 0, 0

    in_block = False
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            blank += 1
            continue
        if in_block:
            comment += 1
            if block_comment and block_comment[1] in line:
                in_block = False
            continue
        if block_comment and line.startswith(block_comment[0]):
            comment += 1
            if block_comment[1] in line[len(block_comment[0]) :]:
                continue
            in_block = True
            continue
        if line_comment and line.startswith(line_comment):
            comment += 1
            continue
        code += 1
    return code, comment, blank


def _count_repo_python(repo_path: Path) -> RepoLOC:
    """Fallback: count LOC using pure Python."""
    by_lang: dict[str, LangSummary] = {}
    for path in sorted(repo_path.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        language = _EXT_MAP.get(path.suffix.lower())
        if not language:
            continue
        c, cm, b = _count_file_py(path, language)
        if c + cm + b == 0:
            continue
        if language not in by_lang:
            by_lang[language] = LangSummary(language=language)
        s = by_lang[language]
        s.files += 1
        s.code += c
        s.comment += cm
        s.blank += b

    langs = sorted(by_lang.values(), key=lambda l: l.code, reverse=True)
    return RepoLOC(repo=repo_path.name, languages=langs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def count_repo(repo_path: Path) -> RepoLOC:
    """Count LOC for a repo.  Uses cloc if available, else Python fallback."""
    if _has_cloc():
        try:
            return _count_repo_cloc(repo_path)
        except Exception:
            pass
    return _count_repo_python(repo_path)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

_CACHE_FILE = "loc_stats.json"


def save_loc_cache(results: dict[str, RepoLOC], cache_dir: Path) -> Path:
    """Save LOC results to a JSON cache file."""
    cache_path = cache_dir / _CACHE_FILE
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = {repo: asdict(loc) for repo, loc in results.items()}
    cache_path.write_text(json.dumps(data, indent=2))
    return cache_path


def load_loc_cache(cache_dir: Path) -> dict[str, RepoLOC] | None:
    """Load LOC results from cache.  Returns None if cache doesn't exist."""
    cache_path = cache_dir / _CACHE_FILE
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text())
        results = {}
        for repo, d in data.items():
            langs = [LangSummary(**l) for l in d.get("languages", [])]
            results[repo] = RepoLOC(repo=d.get("repo", repo), languages=langs)
        return results
    except Exception:
        return None
