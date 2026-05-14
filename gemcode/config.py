from pathlib import Path
from dataclasses import dataclass, field


# the hidden folder we create inside each project to store the index and config.
# mirrors how git uses .git — keeps our files out of the user's way
GEMCODE_DIR = ".gemcode"

# name of the optional per-project ignore file, same syntax as .gitignore
GEMCODEIGNORE_FILE = ".gemcodeignore"

_DEFAULT_IGNORE = [
    "*.pyc", "__pycache__", ".git", "node_modules", ".venv", "venv",
    "dist", "build", "*.egg-info", ".gemcode",
]


def load_ignore_patterns(root: Path) -> list[str]:
    """
    return the full ignore pattern list for a project.
    starts with built-in defaults, then appends any patterns from .gemcodeignore
    if that file exists. lines starting with # are comments, blank lines are skipped.
    this mirrors .gitignore conventions so the format feels familiar.
    """
    patterns = list(_DEFAULT_IGNORE)
    ignore_file = root / GEMCODEIGNORE_FILE
    if ignore_file.exists():
        for line in ignore_file.read_text().splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                patterns.append(stripped)
    return patterns


@dataclass
class Config:
    # ollama runs a local http server; this is its default address
    ollama_url: str = "http://localhost:11434"

    # the model tag as ollama knows it. user must have pulled this via `ollama pull`
    model: str = "gemma3:4b"

    # separate smaller model used only for generating embeddings, not chat.
    # nomic-embed-text is fast and produces 768-dim vectors — good tradeoff for local use
    embed_model: str = "nomic-embed-text"

    # how many semantically similar chunks to retrieve when tree-sitter context isn't enough
    top_k_chunks: int = 5

    # files and dirs to never index. populated from defaults + .gemcodeignore at startup
    # via load_ignore_patterns(); tests and code that constructs Config directly get defaults.
    ignore_patterns: list[str] = field(default_factory=lambda: list(_DEFAULT_IGNORE))

    # extensions we actually know how to parse with tree-sitter or at least read as text
    supported_extensions: list[str] = field(default_factory=lambda: [
        ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs",
        ".c", ".cpp", ".h", ".java", ".rb", ".md", ".txt", ".toml", ".json", ".yaml", ".yml",
    ])


def get_gemcode_dir(root: Path) -> Path:
    """returns the path to .gemcode/ inside a given project root."""
    return root / GEMCODE_DIR


def get_index_path(root: Path) -> Path:
    """the numpy .npz file where we store embeddings between sessions."""
    return get_gemcode_dir(root) / "index.npz"


def get_chunks_path(root: Path) -> Path:
    """plain text chunks stored alongside embeddings so we can retrieve them by index."""
    return get_gemcode_dir(root) / "chunks.json"
