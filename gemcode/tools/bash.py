"""
run_command tool implementation.

runs an arbitrary shell command inside the project root.
always asks for confirmation — this is the highest-risk tool since
a command like `rm -rf .` is irreversible. we show the exact command
string and default to 'no' on any ambiguous input.
"""

import subprocess
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

console = Console()

# hard limit on output we feed back to the model — long outputs (e.g. full test runs)
# would bloat the context unnecessarily. we truncate and note how much was cut.
MAX_OUTPUT_CHARS = 8_000


def run_command(command: str, root: Path) -> str:
    """
    ask for confirmation, then run the command in a subprocess with cwd=root.
    stdout and stderr are captured together so the model sees what the user would see.
    """
    # show the command clearly before asking — user needs to see exactly what will run
    console.print(f"\n[yellow]run_command:[/yellow]")
    console.print(Panel(f"[bold]{command}[/bold]", title="proposed command", border_style="yellow"))
    console.print(f"[dim]working directory: {root}[/dim]")

    confirmed = _confirm(f"run this command?")
    if not confirmed:
        return f"command cancelled by user: {command}"

    try:
        result = subprocess.run(
            command,
            shell=True,          # we need shell=True for pipes, aliases, etc.
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,         # hard timeout so a hanging command doesn't freeze gemcode
        )
    except subprocess.TimeoutExpired:
        return f"error: command timed out after 120 seconds: {command}"
    except Exception as e:
        return f"error running command: {e}"

    # combine stdout and stderr the same way a terminal would show them
    combined = ""
    if result.stdout:
        combined += result.stdout
    if result.stderr:
        combined += result.stderr

    if not combined.strip():
        combined = "(no output)"

    # truncate if the output is very long — keep the tail since that's usually where errors are
    if len(combined) > MAX_OUTPUT_CHARS:
        kept = combined[-MAX_OUTPUT_CHARS:]
        truncated_chars = len(combined) - MAX_OUTPUT_CHARS
        combined = f"[...{truncated_chars} chars truncated...]\n{kept}"

    exit_code_note = "" if result.returncode == 0 else f"\n(exit code: {result.returncode})"
    return combined + exit_code_note


def _confirm(prompt: str) -> bool:
    try:
        answer = input(f"{prompt} [y/N] ").strip().lower()
        return answer in ("y", "yes")
    except (KeyboardInterrupt, EOFError):
        return False
