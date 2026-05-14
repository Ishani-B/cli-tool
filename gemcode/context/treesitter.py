"""
walks the project directory and uses tree-sitter to extract a compact structural
map of the codebase. the goal is NOT to dump raw file contents — it's to give the
llm a navigable skeleton: what files exist, what symbols they define, what they import.

this runs on `gemcode init` and again whenever the user explicitly re-indexes.

note on tree-sitter 0.25: the query execution api (lang.query() + captures()) was
removed in this version. we walk the AST manually using node.children and
child_by_field_name() instead, which is actually more reliable across versions.
"""

from pathlib import Path
from dataclasses import dataclass, field
import fnmatch
from typing import Callable

import tree_sitter_python as tspython
import tree_sitter_javascript as tsjavascript
import tree_sitter_typescript as tstypescript
from tree_sitter import Language, Parser, Node

from gemcode.config import Config


# --- language registry ---
# map file extensions to their tree-sitter language objects.
# we build the Language objects once at module load so we don't pay the cost per file.
_PY_LANG = Language(tspython.language())
_JS_LANG = Language(tsjavascript.language())
# typescript grammar ships separate parsers for .ts and .tsx
_TS_LANG = Language(tstypescript.language_typescript())
_TSX_LANG = Language(tstypescript.language_tsx())

LANG_MAP: dict[str, Language] = {
    ".py":  _PY_LANG,
    ".js":  _JS_LANG,
    ".jsx": _JS_LANG,
    ".ts":  _TS_LANG,
    ".tsx": _TSX_LANG,
}


@dataclass
class FileSymbols:
    """everything we extract from a single source file."""
    path: str                        # relative path from project root
    language: str                    # e.g. "python", "typescript"
    imports: list[str] = field(default_factory=list)   # what this file depends on
    classes: list[str] = field(default_factory=list)   # class names defined here
    functions: list[str] = field(default_factory=list) # top-level function names


@dataclass
class CodebaseMap:
    """the full structural snapshot of a project."""
    root: str
    files: list[FileSymbols] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        """
        serializes the map into a compact text block suitable for injecting into
        a system prompt. we keep it dense — the llm doesn't need prose here, just
        enough to know where to look and what each file provides.
        """
        lines = [f"project root: {self.root}", ""]
        for f in self.files:
            lines.append(f"[{f.path}] ({f.language})")
            if f.imports:
                lines.append(f"  imports: {', '.join(f.imports[:8])}")  # cap at 8 to avoid noise
            if f.classes:
                lines.append(f"  classes: {', '.join(f.classes)}")
            if f.functions:
                lines.append(f"  functions: {', '.join(f.functions[:12])}")
            lines.append("")
        return "\n".join(lines)


# --- AST walking helpers ---
# tree-sitter 0.25 removed query execution from the python bindings.
# instead we walk nodes recursively, collecting those whose type matches what we want.

def _collect_nodes(root: Node, target_types: set[str]) -> list[Node]:
    """
    depth-first walk of the AST, collecting all nodes whose type is in target_types.
    stops descending into a branch only when it finds a match (definitions don't nest
    in ways we care about for this use case).
    """
    results = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in target_types:
            results.append(node)
        else:
            # push children in reverse so we process left-to-right
            stack.extend(reversed(node.children))
    return results


def _node_text(node: Node | None) -> str | None:
    """extract utf-8 text from a node, returning None if the node is missing."""
    if node is None:
        return None
    if node.text is None:
        return None
    return node.text.decode("utf-8", errors="replace")


def _extract_python(path: Path, source: bytes) -> FileSymbols:
    """
    parse a python file and extract imports, class names, and function names.
    we only collect top-level and class-level definitions — nested closures are noise.
    """
    parser = Parser(_PY_LANG)
    tree = parser.parse(source)
    syms = FileSymbols(path=str(path), language="python")

    for node in _collect_nodes(tree.root_node, {"import_statement", "import_from_statement",
                                                  "class_definition", "function_definition",
                                                  "decorated_definition"}):
        if node.type == "import_statement":
            # `import os.path` — grab the dotted names
            for child in node.children:
                if child.type in ("dotted_name", "aliased_import"):
                    name = _node_text(child.children[0] if child.type == "aliased_import" else child)
                    if name:
                        syms.imports.append(name)

        elif node.type == "import_from_statement":
            # `from pathlib import Path` — grab the module name
            module = node.child_by_field_name("module_name")
            name = _node_text(module)
            if name:
                syms.imports.append(name)

        elif node.type == "class_definition":
            name = _node_text(node.child_by_field_name("name"))
            if name:
                syms.classes.append(name)

        elif node.type in ("function_definition", "decorated_definition"):
            # decorated_definition wraps `def foo` with `@decorator` — unwrap to get the name
            actual = node
            if node.type == "decorated_definition":
                actual = node.child_by_field_name("definition") or node
            name = _node_text(actual.child_by_field_name("name"))
            if name:
                syms.functions.append(name)

    return syms


def _extract_js_ts(path: Path, source: bytes, lang: Language, lang_name: str) -> FileSymbols:
    """
    parse a js/ts file and extract imports, class names, and function names.
    handles both `function foo()` declarations and `const foo = () =>` arrow functions.
    """
    parser = Parser(lang)
    tree = parser.parse(source)
    syms = FileSymbols(path=str(path), language=lang_name)

    for node in _collect_nodes(tree.root_node, {
        # js grammar uses import_statement, not import_declaration
        "import_statement", "class_declaration",
        "function_declaration", "lexical_declaration",
    }):
        if node.type == "import_statement":
            # the source string is a direct child of type "string" — not a named field.
            # we grab the string_fragment child to get the text without quotes.
            for child in node.children:
                if child.type == "string":
                    for fragment in child.children:
                        if fragment.type == "string_fragment":
                            name = _node_text(fragment)
                            if name:
                                syms.imports.append(name)
                    break

        elif node.type == "class_declaration":
            name = _node_text(node.child_by_field_name("name"))
            if name:
                syms.classes.append(name)

        elif node.type == "function_declaration":
            name = _node_text(node.child_by_field_name("name"))
            if name:
                syms.functions.append(name)

        elif node.type == "lexical_declaration":
            # look for `const foo = () => ...` or `const foo = function() ...`
            for child in node.children:
                if child.type == "variable_declarator":
                    val = child.child_by_field_name("value")
                    if val and val.type in ("arrow_function", "function"):
                        name = _node_text(child.child_by_field_name("name"))
                        if name:
                            syms.functions.append(name)

    return syms


def _should_ignore(path: Path, root: Path, patterns: list[str]) -> bool:
    """
    check the path against each ignore glob. we test both the filename alone
    and each path component so patterns like '__pycache__' catch nested dirs.
    """
    rel = path.relative_to(root)
    parts = rel.parts
    for pattern in patterns:
        if fnmatch.fnmatch(path.name, pattern):
            return True
        for part in parts:
            if fnmatch.fnmatch(part, pattern):
                return True
    return False


def build_codebase_map(root: Path, config: Config) -> CodebaseMap:
    """
    entry point: walk the project tree, parse every supported source file,
    and return a CodebaseMap. files that can't be parsed are silently skipped.
    """
    cmap = CodebaseMap(root=str(root))

    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file():
            continue
        if _should_ignore(fpath, root, config.ignore_patterns):
            continue

        ext = fpath.suffix.lower()
        if ext not in config.supported_extensions:
            continue

        # read raw bytes — tree-sitter works on bytes, not strings
        try:
            source = fpath.read_bytes()
        except (PermissionError, OSError):
            continue

        rel_path = fpath.relative_to(root)

        if ext == ".py":
            syms = _extract_python(rel_path, source)
        elif ext in (".js", ".jsx"):
            syms = _extract_js_ts(rel_path, source, _JS_LANG, "javascript")
        elif ext == ".ts":
            syms = _extract_js_ts(rel_path, source, _TS_LANG, "typescript")
        elif ext == ".tsx":
            syms = _extract_js_ts(rel_path, source, _TSX_LANG, "tsx")
        else:
            # for non-parseable but supported extensions (.md, .json, etc.)
            # just record the file exists — no symbol extraction
            syms = FileSymbols(path=str(rel_path), language=ext.lstrip("."))

        cmap.files.append(syms)

    return cmap
