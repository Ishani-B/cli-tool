"""
write_file tool implementation.

always asks the user to confirm before touching the filesystem.
shows a diff if the file already exists so the user can see what's changing
before they say yes.
"""

from pathlib import Path

from rich.console import Console
from rich.syntax import Syntax
from rich.panel import Panel

console = Console()


def write_file(path_str: str, content: str, root: Path) -> str:
    """
    write content to a file after user confirmation.
    if the file exists, show a before/after so the user isn't flying blind.
    returns a result string that goes back into the model's context.
    """
    target = (root / path_str).resolve()

    # same traversal guard as read_file
    try:
        target.relative_to(root.resolve())
    except ValueError:
        return f"error: path '{path_str}' is outside the project root"

    # show existing content if we're overwriting
    if target.exists() and target.is_file():
        existing = target.read_text(encoding="utf-8", errors="replace")
        console.print(f"\n[yellow]write_file:[/yellow] '{path_str}' already exists.")
        console.print("[dim]current content:[/dim]")
        console.print(Panel(
            Syntax(existing[:2000], _guess_lexer(path_str), theme="monokai"),
            title="current",
        ))
        console.print("[dim]new content:[/dim]")
        console.print(Panel(
            Syntax(content[:2000], _guess_lexer(path_str), theme="monokai"),
            title="proposed",
        ))
    else:
        console.print(f"\n[yellow]write_file:[/yellow] will create '{path_str}'")
        console.print(Panel(
            Syntax(content[:2000], _guess_lexer(path_str), theme="monokai"),
            title="new file",
        ))

    # the confirmation gate — everything above is just preview
    confirmed = _confirm(f"write to '{path_str}'?")
    if not confirmed:
        return f"write to '{path_str}' cancelled by user"

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"successfully wrote {len(content)} characters to '{path_str}'"


def _confirm(prompt: str) -> bool:
    """simple y/n prompt. defaults to no on empty input so accidental enters don't write files."""
    try:
        answer = input(f"{prompt} [y/N] ").strip().lower()
        return answer in ("y", "yes")
    except (KeyboardInterrupt, EOFError):
        return False


def _guess_lexer(path: str) -> str:
    """map file extension to a pygments lexer name for syntax highlighting."""
    ext = Path(path).suffix.lower()
    return {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".tsx": "tsx", ".jsx": "jsx", ".json": "json",
        ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
        ".md": "markdown", ".sh": "bash", ".go": "go",
        ".rs": "rust", ".c": "c", ".cpp": "cpp", ".h": "c",
    }.get(ext, "text")
