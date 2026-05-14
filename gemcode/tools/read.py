"""
read_file tool implementation.

deliberately simple — resolve the path relative to the project root,
guard against path traversal (someone asking to read ../../etc/passwd),
and return the contents as a string for the model to see.
"""

from pathlib import Path


MAX_FILE_SIZE_BYTES = 500_000  # 500kb — above this we truncate to avoid blowing the context window


def read_file(path_str: str, root: Path) -> str:
    """
    read a file and return its contents.
    path is resolved relative to root and must stay inside root (no traversal).
    returns an error string (not an exception) so the model can see what went wrong
    and decide what to do next rather than crashing the loop.
    """
    target = (root / path_str).resolve()

    # reject paths that escape the project root — basic security boundary
    try:
        target.relative_to(root.resolve())
    except ValueError:
        return f"error: path '{path_str}' is outside the project root"

    if not target.exists():
        return f"error: file '{path_str}' does not exist"
    if not target.is_file():
        return f"error: '{path_str}' is a directory, not a file"

    try:
        raw = target.read_bytes()
    except PermissionError:
        return f"error: permission denied reading '{path_str}'"

    if len(raw) > MAX_FILE_SIZE_BYTES:
        # truncate and warn rather than refusing — partial context is better than none
        content = raw[:MAX_FILE_SIZE_BYTES].decode("utf-8", errors="replace")
        return f"[truncated to {MAX_FILE_SIZE_BYTES} bytes]\n{content}"

    return raw.decode("utf-8", errors="replace")
