"""
dispatches tool calls from the model to the right implementation.

the model sends us a function name and a dict of arguments. we validate
the name is one we actually support (guard against prompt injection trying
to call something that doesn't exist), then call the right module.
"""

from pathlib import Path

from gemcode.tools import read, write, bash


async def dispatch(fn_name: str, args: dict, root: Path) -> str:
    """
    route a tool call to the right handler. returns a string result in all cases —
    including errors — so the loop can always append it to the message history.
    """
    match fn_name:
        case "read_file":
            return read.read_file(args.get("path", ""), root)

        case "write_file":
            return write.write_file(args.get("path", ""), args.get("content", ""), root)

        case "run_command":
            return bash.run_command(args.get("command", ""), root)

        case _:
            # unknown tool name — tell the model so it can self-correct
            return f"error: unknown tool '{fn_name}'. available tools: read_file, write_file, run_command"
