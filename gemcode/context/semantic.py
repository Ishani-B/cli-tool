"""
semantic search over the codebase.

the flow is:
  1. on init, chunk every file into overlapping windows of lines
  2. embed each chunk by calling ollama's /api/embeddings endpoint
  3. save embeddings + chunk text to .gemcode/index.npz and chunks.json
  4. at query time, embed the user's message and find the nearest chunks
     by cosine similarity, then return their text for prompt injection.

we use numpy for the math — no vector db needed for codebases under ~50k lines.
for larger repos we'd want something like faiss, but that's scope creep for now.
"""

from pathlib import Path
import json

import numpy as np

from gemcode.config import Config, get_index_path, get_chunks_path, get_gemcode_dir


# how many lines per chunk. smaller = more precise retrieval but more embeddings to store.
# 40 lines is roughly one function — a good unit of meaning for code.
CHUNK_LINES = 40

# overlap between adjacent chunks so we don't slice a function in half
CHUNK_OVERLAP = 8


def _chunk_file(path: Path, root: Path) -> list[dict]:
    """
    split a file into overlapping line windows. each chunk carries the relative
    file path and start line so the llm can tell the user exactly where to look.
    """
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    rel = str(path.relative_to(root))
    chunks = []
    step = CHUNK_LINES - CHUNK_OVERLAP
    for i in range(0, max(1, len(lines)), step):
        window = lines[i : i + CHUNK_LINES]
        if not any(l.strip() for l in window):
            # skip chunks that are entirely blank — no signal there
            continue
        chunks.append({
            "file": rel,
            "start_line": i + 1,  # 1-indexed so it matches editor line numbers
            "text": "\n".join(window),
        })
    return chunks


def build_chunks(root: Path, config: Config) -> list[dict]:
    """
    walk the repo and produce chunks from every supported file.
    skips the .gemcode dir itself and anything in ignore_patterns.
    """
    import fnmatch

    chunks = []
    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file():
            continue
        # reuse the same ignore logic as treesitter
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
        chunks.extend(_chunk_file(fpath, root))
    return chunks


async def embed_chunks(chunks: list[dict], config: Config) -> np.ndarray:
    """
    call ollama's embedding endpoint for every chunk and stack the vectors
    into a float32 matrix of shape (n_chunks, embedding_dim).

    we do this sequentially rather than batching because ollama's embed endpoint
    doesn't support batching — each call processes one string.
    """
    import httpx

    vectors = []
    async with httpx.AsyncClient(base_url=config.ollama_url, timeout=60.0) as client:
        for i, chunk in enumerate(chunks):
            resp = await client.post("/api/embeddings", json={
                "model": config.embed_model,
                "prompt": chunk["text"],
            })
            resp.raise_for_status()
            vec = resp.json()["embedding"]
            vectors.append(vec)

    return np.array(vectors, dtype=np.float32)


def save_index(root: Path, chunks: list[dict], embeddings: np.ndarray) -> None:
    """persist chunks as json and embeddings as a compressed numpy array."""
    gemcode_dir = get_gemcode_dir(root)
    gemcode_dir.mkdir(exist_ok=True)

    get_chunks_path(root).write_text(json.dumps(chunks, indent=2))
    # npz is numpy's own archive format — smaller than csv, loads instantly
    np.savez_compressed(get_index_path(root), embeddings=embeddings)


def load_index(root: Path) -> tuple[list[dict], np.ndarray] | None:
    """
    load persisted index from disk. returns None if no index exists yet
    so callers can tell the user to run `gemcode init` first.
    """
    index_path = get_index_path(root)
    chunks_path = get_chunks_path(root)

    if not index_path.exists() or not chunks_path.exists():
        return None

    chunks = json.loads(chunks_path.read_text())
    data = np.load(index_path)
    embeddings = data["embeddings"]
    return chunks, embeddings


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    compute similarity between one query vector and every row in matrix.
    we normalize both to unit length first, then dot product = cosine sim.
    """
    # add tiny epsilon to avoid division by zero on zero vectors
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    m_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    m_normalized = matrix / m_norms
    return m_normalized @ q_norm  # shape: (n_chunks,)


async def query(user_message: str, root: Path, config: Config) -> list[dict]:
    """
    embed the user message and return the top-k most similar chunks.
    returns [] if no index exists, letting the caller decide whether to warn.
    """
    import httpx

    result = load_index(root)
    if result is None:
        return []

    chunks, embeddings = result

    async with httpx.AsyncClient(base_url=config.ollama_url, timeout=30.0) as client:
        resp = await client.post("/api/embeddings", json={
            "model": config.embed_model,
            "prompt": user_message,
        })
        resp.raise_for_status()
        query_vec = np.array(resp.json()["embedding"], dtype=np.float32)

    scores = _cosine_similarity(query_vec, embeddings)
    # argsort ascending, then take last top_k reversed for descending order
    top_indices = np.argsort(scores)[-config.top_k_chunks:][::-1]

    return [chunks[i] for i in top_indices]


def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """turn retrieved chunks into a labeled block the llm can read."""
    parts = []
    for chunk in chunks:
        header = f"--- {chunk['file']} (line {chunk['start_line']}) ---"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(parts)
