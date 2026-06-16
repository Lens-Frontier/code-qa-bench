"""Tests for code_qa_bench.generate."""

import json
import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from code_qa_bench.agent import AgentResult
from code_qa_bench.generate import (
    DocChunk,
    _execute_tool,
    _make_repo_tools,
    _parse_llm_response,
    _run_agent_loop,
    build_code_context,
    extract_all_chunks,
    extract_doc_file_chunks,
    extract_docs,
    extract_docstring_chunks,
    extract_readme_chunks,
    generate_answer_for_chunk,
    generate_question_for_answer,
    load_chunks,
    save_chunks,
    score_chunk,
    select_chunks,
    strip_verify_answer,
    validate_generated_tasks,
)


# =========================================================================
# Existing tests (14 tests)
# =========================================================================


class TestExtractDocs:
    def test_reads_readme(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "README.md").write_text("# My Project\nSome docs")
        (repo / "main.py").write_text("x = 1\n")

        result = extract_docs(repo)
        assert "My Project" in result
        assert "Some docs" in result

    def test_reads_docs_dir(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        docs = repo / "docs"
        docs.mkdir()
        (docs / "guide.md").write_text("Guide content")

        result = extract_docs(repo)
        assert "Guide content" in result

    def test_extracts_docstrings(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text('"""Module level docstring."""\n\ndef foo():\n    """Foo docs."""\n    pass\n')

        result = extract_docs(repo)
        assert "Module level docstring" in result
        assert "Foo docs" in result

    def test_empty_repo(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()

        result = extract_docs(repo)
        assert result == ""


class TestBuildCodeContext:
    def test_includes_python_files(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "__init__.py").write_text("# init\n")
        (repo / "main.py").write_text("def main():\n    pass\n")

        result = build_code_context(repo)
        assert "__init__.py" in result
        assert "main.py" in result
        assert "def main():" in result

    def test_prioritizes_init_files(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "zebra.py").write_text("z = 1\n")
        (repo / "__init__.py").write_text("i = 1\n")

        result = build_code_context(repo)
        # __init__.py should appear before zebra.py
        init_pos = result.index("__init__.py")
        zebra_pos = result.index("zebra.py")
        assert init_pos < zebra_pos


class TestValidateGeneratedTasks:
    def _make_tasks(self, repo_path):
        """Create a valid set of 4 tasks (one per category)."""
        (repo_path / "main.py").write_text("x = 1\n")
        (repo_path / "utils.py").write_text("y = 2\n")
        return [
            {
                "id": "test_gen_01",
                "repo": "test",
                "question": "What does main.py define?",
                "category": "what",
                "gold_answer": "main.py does X",
                "rubric": ["point1"],
                "key_files": ["main.py"],
            },
            {
                "id": "test_gen_02",
                "repo": "test",
                "question": "Why is it designed this way?",
                "category": "why",
                "gold_answer": "The code does X",
                "rubric": ["point1", "point2"],
                "key_files": ["main.py"],
            },
            {
                "id": "test_gen_03",
                "repo": "test",
                "question": "Where is X implemented?",
                "category": "where",
                "gold_answer": "Found in utils.py",
                "rubric": ["point1"],
                "key_files": ["utils.py"],
            },
            {
                "id": "test_gen_04",
                "repo": "test",
                "question": "How does X work?",
                "category": "how",
                "gold_answer": "Located in main.py",
                "rubric": ["point1"],
                "key_files": ["main.py"],
            },
        ]

    def test_valid_tasks(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        tasks = self._make_tasks(repo)
        errors = validate_generated_tasks(tasks, repo)
        assert errors == []

    def test_missing_key_file(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        tasks = self._make_tasks(repo)
        # Point to a non-existent file
        tasks[0]["key_files"] = ["nonexistent.py"]
        errors = validate_generated_tasks(tasks, repo)
        assert any("nonexistent.py" in e for e in errors)

    def test_wrong_category_distribution(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("x = 1\n")
        tasks = self._make_tasks(repo)
        # Make all tasks "how" — should warn about missing what/why/where
        for t in tasks:
            t["category"] = "how"
        errors = validate_generated_tasks(tasks, repo)
        assert any("what" in e for e in errors)
        assert any("why" in e for e in errors)
        assert any("where" in e for e in errors)


class TestParseLLMResponse:
    def test_plain_json(self):
        data = [{"id": "test_01", "question": "Q?"}]
        result = _parse_llm_response(json.dumps(data))
        assert result == data

    def test_with_markdown_fences(self):
        data = [{"id": "test_01", "question": "Q?"}]
        text = f"```json\n{json.dumps(data, indent=2)}\n```"
        result = _parse_llm_response(text)
        assert result == data

    def test_with_plain_fences(self):
        data = [{"id": "test_01"}]
        text = f"```\n{json.dumps(data)}\n```"
        result = _parse_llm_response(text)
        assert result == data

    def test_invalid_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            _parse_llm_response("not json at all")


# =========================================================================
# New tests (22 tests)
# =========================================================================


class TestDocChunk:
    def test_chunk_dataclass_fields(self):
        chunk = DocChunk(
            source="readme",
            file_path="README.md",
            heading="Usage",
            content="Some usage info",
            score=5.0,
        )
        assert chunk.source == "readme"
        assert chunk.file_path == "README.md"
        assert chunk.heading == "Usage"
        assert chunk.content == "Some usage info"
        assert chunk.score == 5.0

    def test_chunk_default_score(self):
        chunk = DocChunk(
            source="docstring",
            file_path="mod.py",
            heading="mod.foo",
            content="A docstring",
        )
        assert chunk.score == 0.0

    def test_save_and_load_roundtrip(self, tmp_path):
        chunks_by_repo = {
            "myrepo": [
                DocChunk(source="readme", file_path="README.md", heading="Intro", content="Hello world", score=3.5),
                DocChunk(source="docstring", file_path="mod.py", heading="mod.foo", content="Foo docs", score=7.0),
            ],
        }
        path = tmp_path / "chunks.json"
        save_chunks(chunks_by_repo, path)

        loaded = load_chunks(path)
        assert list(loaded.keys()) == ["myrepo"]
        assert len(loaded["myrepo"]) == 2
        c = loaded["myrepo"][0]
        assert c.source == "readme"
        assert c.file_path == "README.md"
        assert c.score == 3.5

    def test_save_and_load_multiple_repos(self, tmp_path):
        chunks_by_repo = {
            "repo_a": [DocChunk(source="readme", file_path="README.md", heading="A", content="aaa", score=1.0)],
            "repo_b": [DocChunk(source="docstring", file_path="b.py", heading="b.func", content="bbb", score=2.0)],
        }
        path = tmp_path / "chunks.json"
        save_chunks(chunks_by_repo, path)

        loaded = load_chunks(path)
        assert set(loaded.keys()) == {"repo_a", "repo_b"}
        assert loaded["repo_b"][0].heading == "b.func"


class TestScoreChunk:
    def test_score_length_sweet_spot(self):
        # Content between 200-8000 chars should get +2
        chunk = DocChunk(source="readme", file_path="README.md", heading="About", content="x" * 500)
        s = score_chunk(chunk)
        # 500 chars, no code refs, no behavioral keywords, not docstring, not generic heading
        assert s == 2.0

    def test_score_code_references(self):
        # Backtick identifiers should get +3
        chunk = DocChunk(
            source="readme",
            file_path="README.md",
            heading="API",
            content="Use `my_function` to process data",
        )
        s = score_chunk(chunk)
        # <200 chars (no length bonus), has code ref (+3), no behavioral kw, not docstring
        assert s == 3.0

    def test_score_behavioral_keywords(self):
        # "returns" should get +2
        chunk = DocChunk(
            source="readme",
            file_path="README.md",
            heading="API",
            content="This function returns a list of items when called with default parameter",
        )
        s = score_chunk(chunk)
        # <200 chars (no length bonus), no code ref, behavioral kw (+2), not docstring
        assert s == 2.0

    def test_score_docstring_bonus(self):
        # source="docstring" gets +1
        chunk = DocChunk(
            source="docstring",
            file_path="mod.py",
            heading="mod.foo",
            content="Short",
        )
        s = score_chunk(chunk)
        # <100 chars, no code ref, no behavioral kw, docstring (+1)
        assert s == 1.0

    def test_score_generic_heading_penalty(self):
        # "installation" heading gets -2
        chunk = DocChunk(
            source="readme",
            file_path="README.md",
            heading="Installation",
            content="pip install mypackage",
        )
        s = score_chunk(chunk)
        # <100 chars, no code ref, no behavioral kw, not docstring, generic heading (-2)
        assert s == -2.0


class TestSelectChunks:
    def test_selects_top_by_score(self):
        chunks = [
            DocChunk(source="readme", file_path="a.md", heading="A", content="x" * 500),
            DocChunk(source="readme", file_path="b.md", heading="B", content="short"),
            DocChunk(source="readme", file_path="c.md", heading="C", content="y" * 300),
        ]
        selected = select_chunks(chunks, num=2)
        assert len(selected) == 2
        # Both 500-char and 300-char chunks should be selected (length sweet spot)
        paths = {c.file_path for c in selected}
        assert "a.md" in paths
        assert "c.md" in paths

    def test_diversity_constraint(self):
        # 4 chunks from same file, only 2 should be selected from it
        chunks = [
            DocChunk(source="docstring", file_path="mod.py", heading="A", content="returns a value " * 20),
            DocChunk(source="docstring", file_path="mod.py", heading="B", content="returns b value " * 20),
            DocChunk(source="docstring", file_path="mod.py", heading="C", content="returns c value " * 20),
            DocChunk(source="docstring", file_path="mod.py", heading="D", content="returns d value " * 20),
            DocChunk(source="readme", file_path="README.md", heading="E", content="returns e value " * 20),
        ]
        selected = select_chunks(chunks, num=4)
        mod_count = sum(1 for c in selected if c.file_path == "mod.py")
        assert mod_count <= 2

    def test_returns_requested_count(self):
        chunks = [
            DocChunk(source="readme", file_path="a.md", heading="A", content="content a"),
            DocChunk(source="readme", file_path="b.md", heading="B", content="content b"),
        ]
        # Request 5, but only 2 available
        selected = select_chunks(chunks, num=5)
        assert len(selected) == 2


class TestExtractChunks:
    def test_extract_readme_chunks(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "README.md").write_text("# Project\nIntro text\n## Usage\nHow to use\n## API\nAPI reference")
        chunks = extract_readme_chunks(repo)
        assert len(chunks) >= 2
        headings = {c.heading for c in chunks}
        assert "Usage" in headings
        assert "API" in headings

    def test_extract_docstring_chunks(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text(
            textwrap.dedent('''\
            """Module docstring."""

            class Foo:
                """Foo class docs."""

                def bar(self):
                    """Bar method docs."""
                    pass
        ''')
        )
        chunks = extract_docstring_chunks(repo)
        # One chunk for module docstring + one chunk for Foo class (with methods)
        assert len(chunks) == 2
        mod_chunk = [c for c in chunks if c.heading == "mod"][0]
        assert mod_chunk.file_path == "mod.py"
        assert "Module docstring" in mod_chunk.content
        class_chunk = [c for c in chunks if c.heading == "mod.Foo"][0]
        assert "mod.Foo:" in class_chunk.content
        assert "mod.Foo.bar:" in class_chunk.content

    def test_extract_all_chunks_combines(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "README.md").write_text("# Proj\nIntro\n## Usage\nUsage text")
        docs = repo / "docs"
        docs.mkdir()
        (docs / "guide.md").write_text("## Guide Section\nGuide content")
        (repo / "mod.py").write_text('"""Module doc."""\n')

        chunks = extract_all_chunks(repo)
        sources = {c.source for c in chunks}
        assert "readme" in sources
        assert "doc_file" in sources
        assert "docstring" in sources


class TestRepoTools:
    def test_read_file_tool(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "hello.py").write_text("print('hello')")
        result = _execute_tool("read_file", {"path": "hello.py"}, repo)
        assert "print('hello')" in result

    def test_read_file_nonexistent(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        with pytest.raises(FileNotFoundError):
            _execute_tool("read_file", {"path": "nope.py"}, repo)

    def test_list_directory_tool(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "file.py").write_text("x = 1")
        sub = repo / "subdir"
        sub.mkdir()
        result = _execute_tool("list_directory", {"path": ""}, repo)
        assert "file.py" in result
        assert "d/subdir" in result

    def test_search_code_tool(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def hello_world():\n    return 42\n")
        (repo / "other.py").write_text("x = 1\n")
        result = _execute_tool("search_code", {"pattern": "hello_world"}, repo)
        assert "main.py:1:" in result
        assert "hello_world" in result


def _make_mock_response(stop_reason, content_blocks):
    """Create a mock API response."""
    response = MagicMock()
    response.stop_reason = stop_reason
    response.content = content_blocks
    return response


def _make_text_block(text):
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _make_tool_use_block(tool_id, name, input_args):
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = name
    block.input = input_args
    return block


class TestAgentLoop:
    @pytest.mark.asyncio
    async def test_loop_handles_tool_use_then_end_turn(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def foo(): pass\n")

        # First response: tool_use to read a file
        tool_block = _make_tool_use_block("t1", "read_file", {"path": "main.py"})
        resp1 = _make_mock_response("tool_use", [tool_block])

        # Second response: end_turn with text
        text_block = _make_text_block('{"result": "done"}')
        resp2 = _make_mock_response("end_turn", [text_block])

        mock_client = MagicMock()
        mock_client.create_message = AsyncMock(side_effect=[resp1, resp2])

        result = await _run_agent_loop(
            mock_client,
            "test-model",
            "system",
            "user prompt",
            repo,
            max_turns=5,
        )
        assert '"result"' in result.text
        assert mock_client.create_message.call_count == 2

    @pytest.mark.asyncio
    async def test_loop_max_turns_fallback(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("x = 1\n")

        # Always return tool_use — never end_turn
        tool_block = _make_tool_use_block("t1", "read_file", {"path": "main.py"})
        text_block = _make_text_block("partial text")
        resp = _make_mock_response("tool_use", [text_block, tool_block])

        mock_client = MagicMock()
        mock_client.create_message = AsyncMock(return_value=resp)

        result = await _run_agent_loop(
            mock_client,
            "test-model",
            "system",
            "user prompt",
            repo,
            max_turns=2,
        )
        # Should return whatever text exists after max_turns
        assert "partial text" in result.text
        assert mock_client.create_message.call_count == 2


class TestGenerateAnswerForChunk:
    @pytest.mark.asyncio
    async def test_generates_valid_answer_json(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def foo(): pass\n")

        chunk = DocChunk(
            source="docstring",
            file_path="main.py",
            heading="mod.foo",
            content="Foo does something",
        )

        answer_json = json.dumps(
            {
                "answer": "foo() is defined in main.py and does nothing",
                "key_files": ["main.py"],
                "code_evidence": [
                    "foo() is defined in main.py with an empty body",
                    "foo() takes no arguments",
                    "foo() returns None implicitly",
                ],
            }
        )

        with (
            patch("code_qa_bench.generate._run_agent_loop", new_callable=AsyncMock) as mock_loop,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_loop.return_value = AgentResult(text=answer_json)

            result = await generate_answer_for_chunk(chunk, repo, "test-model")

        assert result["answer"] == "foo() is defined in main.py and does nothing"
        assert result["key_files"] == ["main.py"]

    @pytest.mark.asyncio
    async def test_retries_on_missing_key_file(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "actual.py").write_text("x = 1\n")

        chunk = DocChunk(
            source="docstring",
            file_path="actual.py",
            heading="mod",
            content="Module doc",
        )

        # First call returns a non-existent key_file
        bad_answer = json.dumps(
            {
                "answer": "answer text",
                "key_files": ["nonexistent.py"],
                "code_evidence": ["some fact"],
            }
        )
        # Second call returns corrected key_file
        good_answer = json.dumps(
            {
                "answer": "corrected answer",
                "key_files": ["actual.py"],
                "code_evidence": ["fact1", "fact2", "fact3"],
            }
        )

        with (
            patch("code_qa_bench.generate._run_agent_loop", new_callable=AsyncMock) as mock_loop,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_loop.side_effect = [AgentResult(text=bad_answer), AgentResult(text=good_answer)]

            result = await generate_answer_for_chunk(chunk, repo, "test-model")

        assert result["key_files"] == ["actual.py"]
        assert mock_loop.call_count == 2


class TestGenerateQuestionForAnswer:
    @pytest.mark.asyncio
    async def test_generates_valid_question_json(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def foo(): pass\n")

        answer_data = {
            "answer": "foo() is in main.py",
            "key_files": ["main.py"],
            "difficulty": "easy",
        }
        chunk = DocChunk(
            source="docstring",
            file_path="main.py",
            heading="mod.foo",
            content="Foo does something",
        )

        question_json = json.dumps(
            {
                "question": "What does the foo() function in main.py do?",
                "rubric": ["mentions main.py", "describes foo behavior"],
            }
        )

        with (
            patch("code_qa_bench.generate._run_agent_loop", new_callable=AsyncMock) as mock_loop,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_loop.return_value = AgentResult(text=question_json)

            result = await generate_question_for_answer(answer_data, chunk, repo, "test-model")

        assert "foo()" in result["question"]
        assert len(result["rubric"]) == 2


class TestStripVerifyAnswer:
    @pytest.mark.asyncio
    async def test_clean_answer_passes(self, tmp_path):
        """Answer with only code-verifiable claims should pass clean."""
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def foo():\n    return 42\n")

        answer_data = {
            "answer": "foo() returns 42",
            "key_files": ["main.py"],
        }

        sv_response = json.dumps(
            {
                "claims": [
                    {"claim": "foo() returns 42", "verdict": "keep", "reason": "visible in code"}
                ],
                "revised_answer": "foo() returns 42",
                "doc_leakage_fraction": 0.0,
                "summary": "All claims verifiable from stripped code",
            }
        )

        mock_response = _make_mock_response("end_turn", [_make_text_block(sv_response)])

        with (
            patch("code_qa_bench.generate._api_call_with_retry", new_callable=AsyncMock) as mock_api,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_api.return_value = mock_response
            result = await strip_verify_answer(answer_data, repo, "test-model")

        assert result["doc_leakage_fraction"] == 0.0
        assert len(result["claims"]) == 1
        assert result["claims"][0]["verdict"] == "keep"

    @pytest.mark.asyncio
    async def test_leaky_answer_returns_revised(self, tmp_path):
        """Answer with doc-leakage claims should return a revised answer."""
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("def foo():\n    return 42\n")

        answer_data = {
            "answer": "foo() implements the Visitor pattern and returns 42",
            "key_files": ["main.py"],
        }

        sv_response = json.dumps(
            {
                "claims": [
                    {"claim": "implements the Visitor pattern", "verdict": "remove", "reason": "only in docstring"},
                    {"claim": "returns 42", "verdict": "keep", "reason": "visible in code"},
                ],
                "revised_answer": "foo() returns 42",
                "doc_leakage_fraction": 0.5,
                "summary": "1 of 2 claims rely on documentation",
            }
        )

        mock_response = _make_mock_response("end_turn", [_make_text_block(sv_response)])

        with (
            patch("code_qa_bench.generate._api_call_with_retry", new_callable=AsyncMock) as mock_api,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_api.return_value = mock_response
            result = await strip_verify_answer(answer_data, repo, "test-model")

        assert result["doc_leakage_fraction"] == 0.5
        assert result["revised_answer"] == "foo() returns 42"

    @pytest.mark.asyncio
    async def test_strips_python_files_before_sending(self, tmp_path):
        """Key files should have docstrings/comments stripped in the prompt."""
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text('def foo():\n    """This docstring should be stripped."""\n    return 42\n')

        answer_data = {
            "answer": "foo() returns 42",
            "key_files": ["main.py"],
        }

        sv_response = json.dumps(
            {
                "claims": [],
                "revised_answer": "foo() returns 42",
                "doc_leakage_fraction": 0.0,
                "summary": "clean",
            }
        )

        mock_response = _make_mock_response("end_turn", [_make_text_block(sv_response)])

        with (
            patch("code_qa_bench.generate._api_call_with_retry", new_callable=AsyncMock) as mock_api,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_api.return_value = mock_response
            result = await strip_verify_answer(answer_data, repo, "test-model")

            # Verify the API was called and the prompt contains stripped code
            mock_api.assert_called_once()
            call_kwargs = mock_api.call_args
            messages = call_kwargs.kwargs.get("messages") or call_kwargs[1].get("messages")
            prompt_text = messages[0]["content"]
            # The stripped file should NOT contain the docstring
            assert "This docstring should be stripped" not in prompt_text
            # But should contain the function definition
            assert "def foo():" in prompt_text

    @pytest.mark.asyncio
    async def test_handles_missing_key_files(self, tmp_path):
        """Should handle gracefully when key_files don't exist."""
        repo = tmp_path / "repo"
        repo.mkdir()

        answer_data = {
            "answer": "something about nonexistent code",
            "key_files": ["does_not_exist.py"],
        }

        sv_response = json.dumps(
            {
                "claims": [],
                "revised_answer": "something about nonexistent code",
                "doc_leakage_fraction": 0.0,
                "summary": "no files to check",
            }
        )

        mock_response = _make_mock_response("end_turn", [_make_text_block(sv_response)])

        with (
            patch("code_qa_bench.generate._api_call_with_retry", new_callable=AsyncMock) as mock_api,
            patch("code_qa_bench.generate.get_client"),
        ):
            mock_api.return_value = mock_response
            result = await strip_verify_answer(answer_data, repo, "test-model")

        assert result["doc_leakage_fraction"] == 0.0
