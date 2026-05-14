"""
orchestrates tree-sitter and semantic indexing together.

two entry points:
  run_init    — full index from scratch, called by `gemcode init`
  run_reindex — incremental update, called by `gemcode reindex`

the incremental path uses a manifest (.gemcode/manifest.json) that records the
mtime of every file at the time it was last indexed. on reindex we:
  1. compare current mtimes to the manifest
  2. re-embed only new or modified files
  3. drop chunks belonging to deleted files
  4. update the manifest so the next reindex is cheap too

the tree-sitter map is always rebuilt from scratch — it's fast (no network calls)
and keeping it in sync with the manifest would add complexity for little gain.
"""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from gemcode.config import Config, get_gemcode_dir
from gemcode.context.treesitter import build_codebase_map
from gemcode.context import semantic

console = Console()


def get_map_path(root: Path) -> Path:
    return get_gemcode_dir(root) / "map.json"


def get_manifest_path(root: Path) -> Path:
    return get_gemcode_dir(root) / "manifest.json"


def load_codebase_map_text(root: Path) -> str | None:
    """load the pre-built codebase map as prompt text. returns None if not yet indexed."""
    map_path = get_map_path(root)
    if not map_path.exists():
        return None
    data = json.loads(map_path.read_text())
    return data.get("prompt_text")


def _load_manifest(root: Path) -> dict[str, float]:
    """
    load the mtime manifest from disk.
    returns {} if no manifest exists (e.g. first time after gemcode init ran before
    we added manifest support — the next reindex will treat everything as new).
    """
    path = get_manifest_path(root)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _save_manifest(root: Path, manifest: dict[str, float]) -> None:
    get_manifest_path(root).write_text(json.dumps(manifest, indent=2))


def _build_current_mtimes(root: Path, config: Config) -> dict[str, float]:
    """
    walk the repo and return {relative_path_str: mtime} for every file we'd index.
    reuses the same ignore + extension logic as the semantic chunker so the two
    stay in sync — we don't want the manifest to track files we'd never embed.
    """
    import fnmatch

    mtimes: dict[str, float] = {}
    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file():
            continue
        rel_parts = fpath.relative_to(root).parts
        skip = False
        for pattern in config.ignore_patterns:
            if any(fnmatch.fnmatch(p, pattern) for p in rel_parts):
                skip = True
                break
        if skip:
            continue
        if fpath.suffix.lower() not in config.supported_extensions:
            continue
        rel = str(fpath.relative_to(root))
        mtimes[rel] = fpath.stat().st_mtime
    return mtimes


def _diff_manifest(
    old: dict[str, float],
    current: dict[str, float],
) -> tuple[list[str], list[str]]:
    """
    compare old manifest to current mtimes. returns:
      changed — files that are new or whose mtime increased
      deleted — files present in old manifest but gone from disk
    """
    changed = [
        path for path, mtime in current.items()
        if old.get(path, 0) < mtime
    ]
    deleted = [path for path in old if path not in current]
    return changed, deleted


async def run_init(root: Path, config: Config) -> None:
    """
    full index from scratch. always re-embeds everything and overwrites the manifest.
    use this once per project, then use `gemcode reindex` for updates.
    """
    gemcode_dir = get_gemcode_dir(root)
    gemcode_dir.mkdir(exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:

        task = progress.add_task("scanning codebase with tree-sitter...", total=None)
        cmap = build_codebase_map(root, config)
        get_map_path(root).write_text(json.dumps({
            "prompt_text": cmap.to_prompt_text(),
            "file_count": len(cmap.files),
        }))
        progress.update(task, description=f"indexed {len(cmap.files)} files with tree-sitter")
        progress.remove_task(task)

        task = progress.add_task("chunking files...", total=None)
        chunks = semantic.build_chunks(root, config)
        progress.update(task, description=f"created {len(chunks)} chunks, embedding now...")

        embeddings = await semantic.embed_chunks(chunks, config)
        progress.update(task, description="saving index to disk...")

        semantic.save_index(root, chunks, embeddings)

        # write manifest so future reindexes know what was indexed and when
        manifest = _build_current_mtimes(root, config)
        _save_manifest(root, manifest)

        progress.remove_task(task)

    console.print(f"[green]done.[/green] indexed {len(cmap.files)} files, {len(chunks)} chunks.")
    console.print(f"index saved to [dim]{gemcode_dir}[/dim]")


async def run_reindex(root: Path, config: Config) -> None:
    """
    incremental reindex: only re-embed files that changed since the last run.

    strategy:
      - diff current mtimes against the manifest to find changed + deleted files
      - load existing chunks/embeddings from disk
      - drop chunks belonging to deleted or changed files (they'll be re-chunked)
      - chunk + embed only the changed files
      - merge new embeddings into the existing matrix and save
    """
    gemcode_dir = get_gemcode_dir(root)

    # can't reindex if we've never done a full init
    if not semantic.get_index_path(root).exists():
        console.print("[yellow]no existing index found. running full init instead.[/yellow]")
        await run_init(root, config)
        return

    old_manifest = _load_manifest(root)
    current_mtimes = _build_current_mtimes(root, config)
    changed, deleted = _diff_manifest(old_manifest, current_mtimes)

    if not changed and not deleted:
        console.print("[green]nothing changed since last index.[/green]")
        return

    console.print(f"[dim]{len(changed)} changed, {len(deleted)} deleted[/dim]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:

        # --- rebuild tree-sitter map (always fast, no ollama) ---
        task = progress.add_task("rebuilding codebase map...", total=None)
        cmap = build_codebase_map(root, config)
        get_map_path(root).write_text(json.dumps({
            "prompt_text": cmap.to_prompt_text(),
            "file_count": len(cmap.files),
        }))
        progress.remove_task(task)

        # --- load existing index and strip out stale chunks ---
        task = progress.add_task("pruning stale chunks...", total=None)
        result = semantic.load_index(root)
        if result is None:
            # index files corrupted — fall back to full init
            progress.remove_task(task)
            console.print("[yellow]index appears corrupt. running full init.[/yellow]")
            await run_init(root, config)
            return

        existing_chunks, existing_embeddings = result

        # a chunk is stale if its file was deleted or changed (it'll be re-chunked fresh)
        stale_paths = set(deleted) | set(changed)
        keep_mask = [c["file"] not in stale_paths for c in existing_chunks]
        kept_chunks = [c for c, keep in zip(existing_chunks, keep_mask) if keep]
        kept_embeddings = existing_embeddings[keep_mask]

        progress.update(task, description=f"kept {len(kept_chunks)} chunks, dropped {len(existing_chunks) - len(kept_chunks)}")
        progress.remove_task(task)

        # --- chunk + embed only changed files ---
        if changed:
            task = progress.add_task(f"embedding {len(changed)} changed files...", total=None)
            new_chunks: list[dict] = []
            for rel_path in changed:
                fpath = root / rel_path
                if fpath.exists():
                    new_chunks.extend(semantic._chunk_file(fpath, root))

            if new_chunks:
                new_embeddings = await semantic.embed_chunks(new_chunks, config)
                # stack kept + new into the final arrays
                merged_chunks = kept_chunks + new_chunks
                merged_embeddings = np.vstack([kept_embeddings, new_embeddings])
            else:
                merged_chunks = kept_chunks
                merged_embeddings = kept_embeddings

            progress.remove_task(task)
        else:
            merged_chunks = kept_chunks
            merged_embeddings = kept_embeddings

        # --- save updated index + manifest ---
        task = progress.add_task("saving...", total=None)
        semantic.save_index(root, merged_chunks, merged_embeddings)
        _save_manifest(root, current_mtimes)
        progress.remove_task(task)

    console.print(
        f"[green]reindex done.[/green] "
        f"{len(merged_chunks)} chunks total "
        f"({len(changed)} files updated, {len(deleted)} deleted)."
    )
