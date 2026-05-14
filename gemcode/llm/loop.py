"""
the agentic loop — the core of gemcode.

since gemma3 doesn't support ollama's native function-calling api, we use
ReAct-style tool use: the model emits a structured line in its text output,
we detect it, execute the tool, inject the result, and ask the model to continue.

one turn looks like this:

  user: "what does auth/login.py export?"
      ↓
  model: "let me check that file.\nTOOL_CALL: {"name": "read_file", "args": {"path": "auth/login.py"}}"
      ↓
  we execute read_file, get the contents back
      ↓
  we append a "tool" message: "TOOL_RESULT:\n<file contents>"
      ↓
  model sees the result and gives a final answer
      ↓
  we print it, wait for next user input

if the model's first answer is vague (no code, short), we run semantic search,
inject the relevant chunks, and retry once before giving up.
"""

import json
import re
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from gemcode.config import Config
from gemcode.llm.client import OllamaClient
from gemcode.llm.prompts import build_system_prompt, inject_context_message
from gemcode.context import semantic
from gemcode.context.indexer import load_codebase_map_text
from gemcode.tools import executor

console = Console()

# the exact prefix the model is instructed to emit when it wants to call a tool.
# keeping it a simple prefix (not a full json wrapper) makes it robust to the
# model adding extra prose before or after the json object.
_TOOL_CALL_PREFIX = "TOOL_CALL:"


class _MalformedToolCall(Exception):
    """raised when TOOL_CALL: prefix is present but the json is unparseable or missing required keys."""
    def __init__(self, raw: str):
        self.raw = raw  # the broken json string, used to compose the correction hint


def _parse_tool_call(text: str) -> dict | None:
    """
    scan the model's response text for a TOOL_CALL line and parse its json payload.
    returns None if no TOOL_CALL prefix is found at all.
    raises _MalformedToolCall if the prefix is found but the json is broken —
    the caller uses this to inject a correction hint and retry, rather than silently
    dropping the tool intent.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(_TOOL_CALL_PREFIX):
            json_part = stripped[len(_TOOL_CALL_PREFIX):].strip()
            try:
                call = json.loads(json_part)
                if isinstance(call, dict) and "name" in call and "args" in call:
                    return call
                # valid json but wrong shape — tell the model what was missing
                raise _MalformedToolCall(json_part)
            except json.JSONDecodeError:
                raise _MalformedToolCall(json_part)
    return None


def build_context_messages(context_files: list[str], root: Path) -> list[dict]:
    """
    pre-read a list of files and return them as assistant/user message pairs that
    simulate a read_file tool call having already happened. this means the model
    starts the session already knowing the file contents without needing to call
    read_file itself, and without the files consuming space in the system prompt.

    we use the same tool result format as the real tool loop so the model's
    in-context examples match what it sees here.
    """
    from gemcode.tools.read import read_file

    messages = []
    for path_str in context_files:
        content = read_file(path_str, root)
        # inject as a simulated exchange: assistant said "let me load this file",
        # user replied with the contents as a TOOL_RESULT
        messages.append({
            "role": "assistant",
            "content": f"loading context file: {path_str}\nTOOL_CALL: {{\"name\": \"read_file\", \"args\": {{\"path\": \"{path_str}\"}}}}",
        })
        messages.append({
            "role": "user",
            "content": f"TOOL_RESULT:\n{content}",
        })
    return messages


async def run_session(root: Path, config: Config, context_files: list[str] | None = None) -> None:
    """
    main interactive loop. keeps a message history in memory for the duration
    of the run and handles the tool call / semantic search fallback logic per turn.
    """
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory

    client = OllamaClient(config)

    if not await client.is_available():
        console.print("[red]ollama is not running.[/red] start it with `ollama serve`")
        return
    if not await client.model_exists(config.model):
        console.print(f"[red]model '{config.model}' not found.[/red] run `ollama pull {config.model}`")
        return

    codebase_map = load_codebase_map_text(root)
    if codebase_map is None:
        console.print("[yellow]no index found. run `gemcode init` first for best results.[/yellow]")

    system_prompt = build_system_prompt(codebase_map_text=codebase_map)
    history: list[dict] = [{"role": "system", "content": system_prompt}]

    # pre-load any explicitly requested context files into the history before the
    # first user turn so the model already has them without calling read_file
    if context_files:
        history.extend(build_context_messages(context_files, root))
        console.print(f"[dim]pre-loaded {len(context_files)} file(s) into context.[/dim]")

    prompt_session = PromptSession(history=InMemoryHistory())
    console.print("[dim]gemcode ready. ctrl+c or type 'exit' to quit.[/dim]\n")

    while True:
        try:
            user_input = await prompt_session.prompt_async("you> ")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]bye.[/dim]")
            break

        if user_input.strip().lower() in ("exit", "quit"):
            console.print("[dim]bye.[/dim]")
            break
        if not user_input.strip():
            continue

        history.append({"role": "user", "content": user_input})
        history = await _agent_turn(history, client, root, config)

    await client.close()


async def _agent_turn(
    history: list[dict],
    client: OllamaClient,
    root: Path,
    config: Config,
) -> list[dict]:
    """
    handle one complete user turn, including any tool call chains.
    returns the updated history with all assistant messages and tool results appended.

    capped at 10 tool rounds to guard against the model getting stuck in a loop.
    """
    max_tool_rounds = 10
    did_semantic_search = False  # only do one semantic enrichment pass per user turn
    malformed_retry_used = False  # only inject one correction hint per turn to avoid loops

    for round_num in range(max_tool_rounds):
        # stream tokens live so the user sees output immediately rather than waiting
        # for the full response. we accumulate into `content` and check for tool calls
        # only once streaming is complete.
        content = await _stream_response(client, history)

        try:
            tool_call = _parse_tool_call(content)
        except _MalformedToolCall as e:
            if not malformed_retry_used:
                console.print(f"\n[dim yellow]malformed tool call — asking model to fix...[/dim yellow]")
                history.append({"role": "assistant", "content": content})
                history.append({
                    "role": "user",
                    "content": (
                        f"your TOOL_CALL had invalid json: {e.raw!r}\n"
                        "please retry with a correctly formatted TOOL_CALL line, for example:\n"
                        'TOOL_CALL: {"name": "read_file", "args": {"path": "some/file.py"}}'
                    ),
                })
                malformed_retry_used = True
                continue
            else:
                tool_call = None

        if tool_call:
            console.print(f"\n[dim]→ calling {tool_call['name']}({tool_call['args']})[/dim]")
            tool_result = await executor.dispatch(tool_call["name"], tool_call["args"], root)
            history.append({"role": "assistant", "content": content})
            history.append({"role": "user", "content": f"TOOL_RESULT:\n{tool_result}"})
            continue

        if not did_semantic_search and _looks_thin(content):
            user_message = _last_user_message(history)
            chunks = await semantic.query(user_message, root, config)
            if chunks:
                enriched_context = semantic.format_chunks_for_prompt(chunks)
                console.print("[dim](fetching more context via semantic search...)[/dim]")
                history = inject_context_message(history, enriched_context)
                did_semantic_search = True
                continue

        history.append({"role": "assistant", "content": content})
        break

    return history


async def _stream_response(client: OllamaClient, history: list[dict]) -> str:
    """
    stream tokens from ollama and print them as they arrive.

    the challenge: we need to suppress the TOOL_CALL line from being printed to the
    terminal (it's an internal directive, not user-facing prose) while still streaming
    the preamble text that comes before it. we handle this by buffering the current
    line and only flushing it to the terminal once we know it's not a TOOL_CALL line.

    returns the complete accumulated response text for the caller to inspect.
    """
    full_content = ""
    # buffer holds the current incomplete line while we decide whether to print it
    line_buffer = ""
    # once we've seen TOOL_CALL: we stop printing — the rest is the json payload
    suppressing = False
    # track whether we've printed the gemcode> header yet this response
    header_printed = False

    async for chunk in client.chat_stream(history):
        token = chunk.get("message", {}).get("content", "")
        if not token:
            continue

        full_content += token
        line_buffer += token

        # process the buffer character by character looking for newlines
        while "\n" in line_buffer:
            line, line_buffer = line_buffer.split("\n", 1)

            if _TOOL_CALL_PREFIX in line:
                # this line contains the tool call — stop printing, don't show it
                suppressing = True
                # flush a newline to close the current terminal line cleanly
                if header_printed:
                    console.print()
                break

            if not suppressing:
                if not header_printed:
                    console.print("\n[bold cyan]gemcode>[/bold cyan] ", end="")
                    header_printed = True
                console.print(line, end="\n")

    # flush any remaining buffered text (the last line with no trailing newline)
    if line_buffer.strip() and not suppressing:
        if not header_printed:
            console.print("\n[bold cyan]gemcode>[/bold cyan] ", end="")
        console.print(line_buffer, end="")

    if header_printed:
        console.print()  # trailing newline after the full response

    return full_content


def _looks_thin(response: str) -> bool:
    """
    heuristic: decide whether a response lacks grounding in actual file content
    and should be retried with semantic search context injected.

    two signals:
      1. explicit uncertainty phrases — the model is telling us it doesn't have
         enough context. these are reliable signals even in long responses.
      2. short + no code fence — a one-liner with no code is probably a general
         answer, not one grounded in the actual codebase.

    we don't trigger on every short response (e.g. "done." after a write) so we
    check the uncertainty phrases first and fall back to the length heuristic.
    """
    lowered = response.strip().lower()

    # phrases that reliably indicate the model is uncertain or lacking context
    uncertainty_phrases = (
        "i don't have access",
        "i don't have information",
        "i'm not sure",
        "i am not sure",
        "i cannot find",
        "i can't find",
        "not enough context",
        "could you provide",
        "please provide",
        "i don't know",
        "i do not know",
        "without more context",
        "without seeing the",
        "i haven't seen",
    )
    if any(phrase in lowered for phrase in uncertainty_phrases):
        return True

    # short response with no code block — probably a generic answer
    return len(lowered) < 80 and "```" not in lowered


def _last_user_message(history: list[dict]) -> str:
    """walk history backwards, skipping TOOL_RESULT injections, to find the real question."""
    for msg in reversed(history):
        if msg["role"] == "user" and not msg["content"].startswith("TOOL_RESULT"):
            return msg["content"]
    return ""
