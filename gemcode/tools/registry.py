"""
tool schema definitions in ollama's function-calling format.

ollama follows the openai tool schema spec, so each tool is a dict with
a "type": "function" wrapper and a json-schema for its parameters.
these get sent to the model on every chat call so it knows what tools exist
and what arguments each one expects.
"""

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "read the contents of a file at the given path. "
                "use this before making any edits to a file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "path to the file, relative to the project root",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "create or overwrite a file with the given content. "
                "always read the file first if it already exists. "
                "the user will be asked to confirm before the write happens."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "path to the file, relative to the project root",
                    },
                    "content": {
                        "type": "string",
                        "description": "the full content to write to the file",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "run a shell command in the project root directory. "
                "the user must confirm every command before it runs. "
                "use for things like running tests, installing packages, or git operations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "the shell command to execute",
                    },
                },
                "required": ["command"],
            },
        },
    },
]
