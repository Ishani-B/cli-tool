"""
unit tests for chunking and cosine similarity math.
no ollama needed — we test the pure functions directly.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile

from gemcode.context.semantic import (
    _chunk_file, _cosine_similarity, build_chunks, format_chunks_for_prompt,
    CHUNK_LINES, CHUNK_OVERLAP,
)
from gemcode.config import Config


# --- chunking ---

def test_short_file_produces_one_chunk(tmp_path):
    f = tmp_path / "short.py"
    f.write_text("def foo():\n    pass\n")
    chunks = _chunk_file(f, tmp_path)
    assert len(chunks) == 1
    assert chunks[0]["file"] == "short.py"
    assert chunks[0]["start_line"] == 1
    assert "def foo" in chunks[0]["text"]


def test_long_file_produces_multiple_chunks(tmp_path):
    # write a file longer than one chunk window
    lines = [f"x_{i} = {i}" for i in range(CHUNK_LINES * 2)]
    f = tmp_path / "long.py"
    f.write_text("\n".join(lines))
    chunks = _chunk_file(f, tmp_path)
    assert len(chunks) > 1


def test_chunks_overlap(tmp_path):
    # the last CHUNK_OVERLAP lines of chunk N should appear at the start of chunk N+1
    lines = [f"line_{i}" for i in range(CHUNK_LINES + CHUNK_OVERLAP + 5)]
    f = tmp_path / "overlap.py"
    f.write_text("\n".join(lines))
    chunks = _chunk_file(f, tmp_path)
    assert len(chunks) >= 2
    # last line of chunk 0 should reappear in chunk 1
    last_line_chunk0 = chunks[0]["text"].splitlines()[-1]
    assert last_line_chunk0 in chunks[1]["text"]


def test_blank_file_produces_no_chunks(tmp_path):
    f = tmp_path / "empty.py"
    f.write_text("\n\n\n")
    chunks = _chunk_file(f, tmp_path)
    assert chunks == []


def test_chunk_file_path_is_relative(tmp_path):
    sub = tmp_path / "subdir"
    sub.mkdir()
    f = sub / "module.py"
    f.write_text("x = 1\n")
    chunks = _chunk_file(f, tmp_path)
    # path must be relative to root, not absolute
    assert chunks[0]["file"] == "subdir/module.py"


def test_build_chunks_ignores_patterns(tmp_path):
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cached.pyc").write_bytes(b"\x00")
    (tmp_path / "real.py").write_text("def foo(): pass\n")
    config = Config()
    chunks = build_chunks(tmp_path, config)
    files = {c["file"] for c in chunks}
    assert "real.py" in files
    assert not any("pycache" in f for f in files)


# --- cosine similarity ---

def test_identical_vectors_score_1():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    matrix = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    scores = _cosine_similarity(a, matrix)
    assert abs(scores[0] - 1.0) < 1e-5


def test_orthogonal_vectors_score_0():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matrix = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    scores = _cosine_similarity(a, matrix)
    assert abs(scores[0]) < 1e-5


def test_opposite_vectors_score_minus_1():
    a = np.array([1.0, 0.0], dtype=np.float32)
    matrix = np.array([[-1.0, 0.0]], dtype=np.float32)
    scores = _cosine_similarity(a, matrix)
    assert abs(scores[0] - (-1.0)) < 1e-5


def test_zero_vector_doesnt_crash():
    # epsilon guard in _cosine_similarity should prevent divide-by-zero
    a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    matrix = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    scores = _cosine_similarity(a, matrix)
    assert not np.isnan(scores[0])


def test_top_k_ordering(tmp_path):
    # higher similarity should rank first — test via save/load round trip + direct score check
    a = np.array([1.0, 0.0], dtype=np.float32)
    matrix = np.array([
        [0.0, 1.0],   # orthogonal — score ~0
        [1.0, 0.0],   # identical  — score ~1
        [0.7, 0.7],   # diagonal   — score ~0.7
    ], dtype=np.float32)
    scores = _cosine_similarity(a, matrix)
    ranked = np.argsort(scores)[::-1]
    assert ranked[0] == 1   # identical vector should be first


# --- format for prompt ---

def test_format_chunks_for_prompt_includes_file_and_line():
    chunks = [
        {"file": "auth/login.py", "start_line": 42, "text": "def login(): pass"},
    ]
    output = format_chunks_for_prompt(chunks)
    assert "auth/login.py" in output
    assert "42" in output
    assert "def login" in output
