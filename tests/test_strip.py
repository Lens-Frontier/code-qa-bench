"""Tests for code_qa_bench.strip."""

import textwrap
from pathlib import Path

from code_qa_bench.strip import strip_python_file, strip_repo


class TestStripDocstrings:
    def test_module_level(self):
        source = textwrap.dedent('''\
            """Module docstring."""

            x = 1
        ''')
        result = strip_python_file(source)
        assert '"""Module docstring."""' not in result
        assert "x = 1" in result

    def test_function_level(self):
        source = textwrap.dedent('''\
            def foo():
                """Function docstring."""
                return 1
        ''')
        result = strip_python_file(source)
        assert '"""Function docstring."""' not in result
        assert "return 1" in result
        assert "def foo():" in result

    def test_class_level(self):
        source = textwrap.dedent('''\
            class Foo:
                """Class docstring."""
                x = 1
        ''')
        result = strip_python_file(source)
        assert '"""Class docstring."""' not in result
        assert "class Foo:" in result
        assert "x = 1" in result

    def test_multiline_docstring(self):
        source = textwrap.dedent('''\
            def bar():
                """
                Multi
                line
                docstring.
                """
                return 2
        ''')
        result = strip_python_file(source)
        assert "Multi" not in result
        assert "docstring" not in result
        assert "return 2" in result

    def test_docstring_only_body_gets_pass(self):
        source = textwrap.dedent('''\
            class Empty:
                """Only a docstring."""
        ''')
        result = strip_python_file(source)
        assert '"""Only a docstring."""' not in result
        assert "class Empty:" in result
        assert "pass" in result
        compile(result, "<test>", "exec")  # must be valid Python

    def test_function_docstring_only_body_gets_pass(self):
        source = textwrap.dedent('''\
            def noop():
                """Does nothing."""
        ''')
        result = strip_python_file(source)
        assert '"""Does nothing."""' not in result
        assert "def noop():" in result
        assert "pass" in result
        compile(result, "<test>", "exec")


class TestStripComments:
    def test_full_line_comment(self):
        source = textwrap.dedent("""\
            # This is a comment
            x = 1
        """)
        result = strip_python_file(source)
        assert "# This is a comment" not in result
        assert "x = 1" in result

    def test_inline_comment(self):
        source = "x = 1  # inline comment\n"
        result = strip_python_file(source)
        assert "# inline comment" not in result
        assert "x = 1" in result


class TestPreservation:
    def test_preserves_string_with_hash(self):
        source = 'x = "# not a comment"\n'
        result = strip_python_file(source)
        assert '"# not a comment"' in result

    def test_preserves_string_with_triple_quotes(self):
        source = textwrap.dedent('''\
            x = '"""not a docstring"""'
        ''')
        result = strip_python_file(source)
        assert '\'"""not a docstring"""\'' in result

    def test_preserves_string_assignment(self):
        source = textwrap.dedent('''\
            def foo():
                msg = """this is a string, not a docstring"""
                return msg
        ''')
        result = strip_python_file(source)
        # String assigned to a variable is not a docstring
        assert "this is a string" in result


class TestEdgeCases:
    def test_handles_syntax_error(self):
        source = "def foo(\n"  # invalid syntax
        result = strip_python_file(source)
        # Should not crash, returns something
        assert isinstance(result, str)

    def test_empty_file(self):
        result = strip_python_file("")
        assert result == ""

    def test_whitespace_only(self):
        result = strip_python_file("   \n\n   \n")
        assert isinstance(result, str)


class TestStripRepo:
    def test_removes_docs(self, tmp_path):
        """strip_repo should remove README.md and docs/ directory."""
        src = tmp_path / "src"
        repo = src / "myrepo"
        repo.mkdir(parents=True)

        # Create doc files
        (repo / "README.md").write_text("# Hello")
        (repo / "CHANGELOG.md").write_text("Changes")
        docs_dir = repo / "docs"
        docs_dir.mkdir()
        (docs_dir / "guide.md").write_text("Guide")

        # Create a .py file
        (repo / "main.py").write_text('"""Module doc."""\nx = 1\n')

        dest = tmp_path / "dest"
        dest.mkdir()

        result_path = strip_repo("myrepo", src, dest)

        assert result_path.exists()
        assert not (result_path / "README.md").exists()
        assert not (result_path / "CHANGELOG.md").exists()
        assert not (result_path / "docs").exists()

    def test_preserves_code_structure(self, tmp_path):
        """Stripped .py files should still exist and be valid Python."""
        src = tmp_path / "src"
        repo = src / "myrepo"
        repo.mkdir(parents=True)

        source = textwrap.dedent('''\
            """Module doc."""
            # A comment
            def hello():
                """Say hello."""
                return "hello"
        ''')
        (repo / "app.py").write_text(source)

        pkg = repo / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('"""Package."""\n')
        (pkg / "util.py").write_text("# util\ndef add(a, b):\n    return a + b\n")

        dest = tmp_path / "dest"
        dest.mkdir()

        result_path = strip_repo("myrepo", src, dest)

        # Files still exist
        assert (result_path / "app.py").exists()
        assert (result_path / "pkg" / "__init__.py").exists()
        assert (result_path / "pkg" / "util.py").exists()

        # Files are valid Python
        for py_file in result_path.rglob("*.py"):
            content = py_file.read_text()
            compile(content, str(py_file), "exec")  # raises SyntaxError if invalid

    def test_removes_git_dir(self, tmp_path):
        """strip_repo should remove .git/ directory."""
        src = tmp_path / "src"
        repo = src / "myrepo"
        repo.mkdir(parents=True)
        git_dir = repo / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("[core]")
        (repo / "main.py").write_text("x = 1\n")

        dest = tmp_path / "dest"
        dest.mkdir()

        result_path = strip_repo("myrepo", src, dest)
        assert not (result_path / ".git").exists()
        assert (result_path / "main.py").exists()
