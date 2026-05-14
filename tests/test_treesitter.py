"""
unit tests for tree-sitter symbol extraction.
no ollama, no disk — we pass source bytes directly to the extractors.
"""

import pytest
from pathlib import Path
from gemcode.context.treesitter import _extract_python, _extract_js_ts, _JS_LANG, _TS_LANG


# --- python extraction ---

def test_python_extracts_class_names():
    src = b"class Foo:\n    pass\nclass Bar(Foo):\n    pass\n"
    syms = _extract_python(Path("test.py"), src)
    assert "Foo" in syms.classes
    assert "Bar" in syms.classes


def test_python_extracts_function_names():
    src = b"def hello():\n    pass\ndef world(x, y):\n    return x + y\n"
    syms = _extract_python(Path("test.py"), src)
    assert "hello" in syms.functions
    assert "world" in syms.functions


def test_python_extracts_import_statement():
    src = b"import os\nimport os.path\n"
    syms = _extract_python(Path("test.py"), src)
    assert "os" in syms.imports


def test_python_extracts_from_import():
    src = b"from pathlib import Path\nfrom collections import defaultdict\n"
    syms = _extract_python(Path("test.py"), src)
    assert "pathlib" in syms.imports
    assert "collections" in syms.imports


def test_python_decorated_function():
    # decorators wrap the function_definition in a decorated_definition node —
    # we need to unwrap it to still get the function name
    src = b"@staticmethod\ndef helper():\n    pass\n"
    syms = _extract_python(Path("test.py"), src)
    assert "helper" in syms.functions


def test_python_empty_file():
    syms = _extract_python(Path("test.py"), b"")
    assert syms.classes == []
    assert syms.functions == []
    assert syms.imports == []


def test_python_syntax_error_doesnt_crash():
    # tree-sitter is error-tolerant and produces partial trees for broken files
    src = b"def (broken syntax:\n    !!!\n"
    syms = _extract_python(Path("test.py"), src)
    # we just care it doesn't raise — partial results are acceptable
    assert isinstance(syms.classes, list)


# --- javascript extraction ---

def test_js_extracts_function_declaration():
    src = b"function greet(name) { return 'hi ' + name; }\n"
    syms = _extract_js_ts(Path("test.js"), src, _JS_LANG, "javascript")
    assert "greet" in syms.functions


def test_js_extracts_arrow_function():
    src = b"const add = (a, b) => a + b;\n"
    syms = _extract_js_ts(Path("test.js"), src, _JS_LANG, "javascript")
    assert "add" in syms.functions


def test_js_extracts_class():
    src = b"class Animal {\n  constructor() {}\n}\n"
    syms = _extract_js_ts(Path("test.js"), src, _JS_LANG, "javascript")
    assert "Animal" in syms.classes


def test_js_extracts_import():
    src = b'import React from "react";\nimport { useState } from "react";\n'
    syms = _extract_js_ts(Path("test.js"), src, _JS_LANG, "javascript")
    assert "react" in syms.imports


# --- codebase map ---

def test_codebase_map_prompt_text_contains_file_path():
    from gemcode.context.treesitter import CodebaseMap, FileSymbols
    cmap = CodebaseMap(root="/tmp/proj")
    cmap.files.append(FileSymbols(
        path="src/auth.py",
        language="python",
        imports=["hashlib"],
        classes=["AuthHandler"],
        functions=["login", "logout"],
    ))
    text = cmap.to_prompt_text()
    assert "src/auth.py" in text
    assert "AuthHandler" in text
    assert "login" in text
    assert "hashlib" in text


def test_codebase_map_caps_imports_at_8():
    from gemcode.context.treesitter import CodebaseMap, FileSymbols
    cmap = CodebaseMap(root="/tmp/proj")
    cmap.files.append(FileSymbols(
        path="noisy.py",
        language="python",
        imports=[f"mod{i}" for i in range(20)],
    ))
    text = cmap.to_prompt_text()
    # only the first 8 imports should appear
    assert "mod7" in text
    assert "mod8" not in text
