"""
builds the system prompt and manages how context gets injected into messages.

the system prompt has two layers:
  1. a fixed personality/instruction block — who gemcode is, what it can do
  2. a dynamic context block — the tree-sitter map and any semantic chunks,
     which changes based on what's been indexed and what the user is asking

we keep these separate so we can cheaply swap the context without rewriting the instructions.

note on tool calling: gemma3 doesn't support ollama's native function-calling api.
instead we use ReAct-style prompting — the model emits a structured TOOL_CALL line
in its text output, we parse it, execute the tool, and inject the result as a
TOOL_RESULT message before asking the model to continue. same logical loop,
no native function-calling support required.
"""

from pathlib import Path

from gemcode.config import Config

# --- base system prompt ---
# the tool use section must be exact — the parser in loop.py looks for the literal
# string "TOOL_CALL:" and expects the rest to be valid json on the same line.
#
# the few-shot examples are the most important part of this prompt. gemma3:4b follows
# examples much more reliably than it follows abstract rules. each example demonstrates
# one concrete failure mode we observed during testing:
#   example 1 — read before answer (don't invent file contents)
#   example 2 — read → write chain with COMPLETE file content, correct indentation
#   example 3 — no tool needed (avoid spurious tool calls)
#   example 4 — run_command with reasoning shown before the call
BASE_SYSTEM = """\
you are gemcode, a terminal-based coding assistant running locally via ollama.
you help the user read, understand, and modify code in their current project.

you have access to three tools. to use a tool, output exactly this on its own line:
TOOL_CALL: {"name": "<tool_name>", "args": {<arguments>}}

available tools:
  read_file   — args: {"path": "<relative path>"}
  write_file  — args: {"path": "<relative path>", "content": "<full file content>"}
  run_command — args: {"command": "<shell command>"}

rules:
- emit at most one TOOL_CALL per response. wait for the result before calling another.
- the user must confirm write_file and run_command before they execute.
- do not invent file contents. always call read_file before editing a file.
- after receiving a TOOL_RESULT, continue reasoning or give your final answer.
- be concise. prefer showing code over explaining it in prose.
- only output a TOOL_CALL line when you actually need to use a tool. otherwise just answer.
- when editing a file: read it first, then call write_file with the COMPLETE modified file.
  do not show code in a markdown block and stop — that does not change the file on disk.
- write_file content must be the entire file, not just the new section. preserve existing code.
- never use incorrect indentation in python. methods inside a class are indented 4 spaces.

--- examples ---

example 1: answering a question about a file
user: what does utils/db.py export?
assistant: let me check.
TOOL_CALL: {"name": "read_file", "args": {"path": "utils/db.py"}}
user: TOOL_RESULT:
def get_user(username): ...
def save_user(username, data): ...
assistant: utils/db.py exports two functions: get_user and save_user.

example 2: adding a function to an existing file
user: add a logout() function to auth/login.py that returns True.
assistant: i'll read the file first so i can preserve the existing content.
TOOL_CALL: {"name": "read_file", "args": {"path": "auth/login.py"}}
user: TOOL_RESULT:
import hashlib

def login(user, password):
    return True
assistant: got it. writing the full file with logout() added.
TOOL_CALL: {"name": "write_file", "args": {"path": "auth/login.py", "content": "import hashlib\n\ndef login(user, password):\n    return True\n\ndef logout():\n    return True\n"}}
user: TOOL_RESULT:
successfully wrote 73 characters to 'auth/login.py'
assistant: done. logout() has been added to auth/login.py.

example 3: question that needs no tools
user: what is the difference between a list and a tuple in python?
assistant: lists are mutable, tuples are immutable. use tuples for fixed data, lists when you need to append or modify.

example 4: running a command
user: run the tests.
assistant: i'll run pytest in the project root.
TOOL_CALL: {"name": "run_command", "args": {"command": "python -m pytest"}}
user: TOOL_RESULT:
3 passed in 0.4s
assistant: all 3 tests pass.

--- end of examples ---
"""


def build_system_prompt(codebase_map_text: str | None = None, extra_context: str | None = None) -> str:
    """
    assemble the full system prompt.

    codebase_map_text: the tree-sitter structural snapshot (injected at session start)
    extra_context: semantic search results injected mid-conversation when needed
    """
    parts = [BASE_SYSTEM]

    if codebase_map_text:
        parts.append(
            "\n--- CODEBASE STRUCTURE SUMMARY (this is NOT file content — it is a symbol index) ---\n"
            "use read_file to get actual file contents before editing anything.\n"
        )
        parts.append(codebase_map_text)
        parts.append("--- END OF STRUCTURE SUMMARY ---\n")

    if extra_context:
        parts.append("\n--- relevant code retrieved from semantic search ---")
        parts.append(extra_context)
        parts.append("--- end of retrieved context ---\n")

    return "\n".join(parts)


def inject_context_message(history: list[dict], extra_context: str) -> list[dict]:
    """
    insert semantic search results as a system message just before the last user turn.
    this is the mid-conversation enrichment path: if the model's first response asked
    for more detail, we search, find relevant chunks, and re-inject before the next call.

    we don't modify history in place — we return a new list so the caller controls
    whether this injection persists or is one-shot.
    """
    enriched = list(history)
    for i in range(len(enriched) - 1, -1, -1):
        if enriched[i]["role"] == "user":
            enriched.insert(i, {
                "role": "system",
                "content": f"additional context from codebase search:\n\n{extra_context}",
            })
            break
    return enriched
