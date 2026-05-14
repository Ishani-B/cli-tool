"""
unit tests for the read, write, and prompt tools.
write tests mock user input so we never actually touch the filesystem interactively.
"""

import pytest
from pathlib import Path
from unittest.mock import patch

from gemcode.tools.read import read_file, MAX_FILE_SIZE_BYTES
from gemcode.tools.write import write_file, _guess_lexer
from gemcode.llm.prompts import build_system_prompt, inject_context_message


# --- read_file ---

def test_read_file_returns_content(tmp_path):
    f = tmp_path / "hello.py"
    f.write_text("print('hello')\n")
    result = read_file("hello.py", tmp_path)
    assert "print('hello')" in result


def test_read_file_missing_returns_error(tmp_path):
    result = read_file("does_not_exist.py", tmp_path)
    assert result.startswith("error:")
    assert "does not exist" in result


def test_read_file_blocks_path_traversal(tmp_path):
    result = read_file("../../etc/passwd", tmp_path)
    assert result.startswith("error:")
    assert "outside the project root" in result


def test_read_file_directory_returns_error(tmp_path):
    (tmp_path / "subdir").mkdir()
    result = read_file("subdir", tmp_path)
    assert result.startswith("error:")
    assert "directory" in result


def test_read_file_truncates_large_file(tmp_path):
    f = tmp_path / "big.txt"
    f.write_bytes(b"x" * (MAX_FILE_SIZE_BYTES + 1000))
    result = read_file("big.txt", tmp_path)
    assert "truncated" in result
    assert len(result) <= MAX_FILE_SIZE_BYTES + 100  # some slack for the header


# --- write_file ---

def test_write_file_creates_new_file_on_confirm(tmp_path):
    with patch("builtins.input", return_value="y"):
        result = write_file("new_file.py", "x = 1\n", tmp_path)
    assert (tmp_path / "new_file.py").exists()
    assert (tmp_path / "new_file.py").read_text() == "x = 1\n"
    assert "successfully wrote" in result


def test_write_file_cancelled_on_deny(tmp_path):
    with patch("builtins.input", return_value="n"):
        result = write_file("new_file.py", "x = 1\n", tmp_path)
    assert not (tmp_path / "new_file.py").exists()
    assert "cancelled" in result


def test_write_file_default_is_no(tmp_path):
    # empty enter should default to no
    with patch("builtins.input", return_value=""):
        result = write_file("new_file.py", "x = 1\n", tmp_path)
    assert not (tmp_path / "new_file.py").exists()


def test_write_file_overwrites_existing_on_confirm(tmp_path):
    f = tmp_path / "existing.py"
    f.write_text("old content\n")
    with patch("builtins.input", return_value="y"):
        write_file("existing.py", "new content\n", tmp_path)
    assert f.read_text() == "new content\n"


def test_write_file_creates_parent_dirs(tmp_path):
    with patch("builtins.input", return_value="y"):
        write_file("deep/nested/file.py", "x = 1\n", tmp_path)
    assert (tmp_path / "deep" / "nested" / "file.py").exists()


def test_write_file_blocks_path_traversal(tmp_path):
    result = write_file("../../evil.py", "rm -rf /\n", tmp_path)
    assert result.startswith("error:")
    assert "outside the project root" in result


def test_guess_lexer_known_extensions():
    assert _guess_lexer("foo.py") == "python"
    assert _guess_lexer("foo.ts") == "typescript"
    assert _guess_lexer("foo.json") == "json"


def test_guess_lexer_unknown_falls_back_to_text():
    assert _guess_lexer("foo.xyz") == "text"


# --- prompts ---

def test_build_system_prompt_contains_base_instructions():
    p = build_system_prompt()
    assert "gemcode" in p
    assert "read_file" in p
    assert "confirm" in p


def test_build_system_prompt_includes_codebase_map():
    p = build_system_prompt(codebase_map_text="[foo.py] (python)\n  functions: bar")
    assert "foo.py" in p
    assert "bar" in p


def test_build_system_prompt_includes_extra_context():
    p = build_system_prompt(extra_context="def secret(): pass")
    assert "def secret" in p


def test_inject_context_inserts_before_last_user_message():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]
    enriched = inject_context_message(history, "extra context")
    last_user_idx = next(i for i, m in enumerate(enriched) if m.get("content") == "second question")
    assert enriched[last_user_idx - 1]["role"] == "system"
    assert "extra context" in enriched[last_user_idx - 1]["content"]


def test_inject_context_does_not_mutate_original():
    history = [{"role": "user", "content": "hi"}]
    inject_context_message(history, "context")
    assert len(history) == 1  # original unchanged
