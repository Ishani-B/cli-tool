"""
cli entry point — defines the commands the user actually types.

  gemcode init          build the codebase index in the current directory
  gemcode reindex       incrementally update the index for changed files only
  gemcode chat          start an interactive session
  gemcode chat "..."    send a single message non-interactively (useful for scripting)
  gemcode doctor        check that everything needed to run gemcode is in place
"""

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from gemcode.config import Config, load_ignore_patterns

app = typer.Typer(
    name="gemcode",
    help="a local coding assistant powered by gemma via ollama",
    # don't add --install-completion noise to the help output
    add_completion=False,
)
console = Console()


def _get_root() -> Path:
    """the project root is always the current working directory when gemcode is invoked."""
    return Path.cwd()


@app.command()
def init(
    model: str = typer.Option("gemma3:4b", "--model", "-m", help="ollama model tag to use"),
    embed_model: str = typer.Option("nomic-embed-text", "--embed-model", help="ollama model for embeddings"),
):
    """
    index the current directory. builds a tree-sitter symbol map and embeds all
    code chunks for semantic search. run this once per project, and re-run after
    large refactors.
    """
    root = _get_root()
    config = Config(model=model, embed_model=embed_model, ignore_patterns=load_ignore_patterns(root))

    console.print(f"[bold]gemcode init[/bold] — indexing [dim]{root}[/dim]")
    console.print(f"[dim]model: {config.model} | embed: {config.embed_model}[/dim]\n")

    from gemcode.context.indexer import run_init
    asyncio.run(run_init(root, config))


@app.command()
def reindex(
    model: str = typer.Option("gemma3:4b", "--model", "-m", help="ollama model tag to use"),
    embed_model: str = typer.Option("nomic-embed-text", "--embed-model", help="ollama model for embeddings"),
):
    """
    incrementally update the index. only re-embeds files that changed since the
    last init or reindex. much faster than a full init on large projects.
    """
    root = _get_root()
    config = Config(model=model, embed_model=embed_model, ignore_patterns=load_ignore_patterns(root))

    console.print(f"[bold]gemcode reindex[/bold] — checking [dim]{root}[/dim] for changes")

    from gemcode.context.indexer import run_reindex
    asyncio.run(run_reindex(root, config))


@app.command()
def chat(
    message: Optional[str] = typer.Argument(None, help="optional single message (non-interactive)"),
    model: str = typer.Option("gemma3:4b", "--model", "-m", help="ollama model tag to use"),
    embed_model: str = typer.Option("nomic-embed-text", "--embed-model", help="ollama model for embeddings"),
    context: Optional[list[str]] = typer.Option(None, "--context", "-c", help="files to pre-load into context"),
):
    """
    start a coding session. if a message is provided, run it once and exit.
    otherwise, enter an interactive repl.

    use --context to pre-load specific files so the model can reference them
    without having to call read_file first:
      gemcode chat --context src/auth.py --context src/db.py
    """
    root = _get_root()
    config = Config(model=model, embed_model=embed_model, ignore_patterns=load_ignore_patterns(root))

    if message:
        asyncio.run(_run_single(message, root, config, context_files=context or []))
    else:
        asyncio.run(_run_interactive(root, config, context_files=context or []))


@app.command()
def doctor(
    model: str = typer.Option("gemma3:4b", "--model", "-m", help="chat model to check"),
    embed_model: str = typer.Option("nomic-embed-text", "--embed-model", help="embed model to check"),
):
    """
    check that everything gemcode needs is installed and configured.
    prints a fix command for anything that's wrong so you don't have to guess.
    """
    asyncio.run(_run_doctor(model, embed_model, _get_root()))


async def _run_doctor(model: str, embed_model: str, root: Path) -> None:
    import httpx
    from gemcode.context.indexer import get_map_path, get_manifest_path
    from gemcode.config import get_index_path

    ok = True

    def check(label: str, passed: bool, fix: str = "") -> None:
        nonlocal ok
        if passed:
            console.print(f"[green]✓[/green]  {label}")
        else:
            console.print(f"[red]✗[/red]  {label}")
            if fix:
                console.print(f"   [dim]fix: {fix}[/dim]")
            ok = False

    # 1. ollama reachable
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        ollama_ok = r.status_code == 200
        models_available = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        ollama_ok = False
        models_available = []

    check("ollama is running", ollama_ok, fix="ollama serve")

    # 2. required models pulled
    chat_ok = any(m == model or m.startswith(model) for m in models_available)
    embed_ok = any(m == embed_model or m.startswith(embed_model) for m in models_available)
    check(f"chat model '{model}' is available", chat_ok, fix=f"ollama pull {model}")
    check(f"embed model '{embed_model}' is available", embed_ok, fix=f"ollama pull {embed_model}")

    # 3. project index exists
    index_exists = get_index_path(root).exists()
    map_exists = get_map_path(root).exists()
    manifest_exists = get_manifest_path(root).exists()

    check("codebase index exists (.gemcode/index.npz)", index_exists, fix="gemcode init")
    check("codebase map exists (.gemcode/map.json)", map_exists, fix="gemcode init")
    check(
        "manifest exists (.gemcode/manifest.json) — needed for gemcode reindex",
        manifest_exists,
        fix="gemcode init  (or gemcode reindex if index already exists)",
    )

    console.print()
    if ok:
        console.print("[bold green]all checks passed. gemcode is ready.[/bold green]")
    else:
        console.print("[bold yellow]some checks failed — run the fix commands above.[/bold yellow]")


async def _run_interactive(root: Path, config: Config, context_files: list[str]) -> None:
    from gemcode.llm.loop import run_session
    await run_session(root, config, context_files=context_files)


async def _run_single(message: str, root: Path, config: Config, context_files: list[str]) -> None:
    """
    one-shot mode: build history with just the system prompt + user message,
    run one agent turn, print result, and exit.
    """
    from gemcode.llm.client import OllamaClient
    from gemcode.llm.prompts import build_system_prompt
    from gemcode.llm.loop import _agent_turn, build_context_messages
    from gemcode.context.indexer import load_codebase_map_text

    client = OllamaClient(config)

    if not await client.is_available():
        console.print("[red]ollama is not running.[/red] start it with `ollama serve`")
        raise typer.Exit(1)

    codebase_map = load_codebase_map_text(root)
    system_prompt = build_system_prompt(codebase_map_text=codebase_map)
    history: list[dict] = [{"role": "system", "content": system_prompt}]
    history.extend(build_context_messages(context_files, root))
    history.append({"role": "user", "content": message})

    await _agent_turn(history, client, root, config)
    await client.close()
