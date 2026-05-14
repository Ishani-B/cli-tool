# gemcode

a local coding assistant that runs entirely on your machine. no api keys, no cloud, no usage limits. powered by [gemma3](https://ollama.com/library/gemma3) via [ollama](https://ollama.com).

gemcode understands your codebase structurally — it parses your files with tree-sitter to build a symbol map, embeds code chunks for semantic search, and runs an agentic loop that can read files, write edits, and run shell commands with your confirmation.

```
you> what does the authenticate method do?

gemcode> i'll check the file.
→ calling read_file({'path': 'auth/login.py'})

gemcode>
LoginHandler.authenticate hashes the submitted password with SHA-256 and
compares it to the stored hash in the database. returns False immediately
if the user doesn't exist.
```

---

## prerequisites

- python 3.10+
- [ollama](https://ollama.com) installed and running

pull the two models gemcode needs:

```bash
ollama pull gemma3:4b        # the chat model (~3.3 GB)
ollama pull nomic-embed-text # the embedding model (~274 MB)
```

---

## installation

```bash
pip install gemcode
```

or from source:

```bash
git clone https://github.com/yourusername/gemcode
cd gemcode
pip install -e .
```

verify everything is set up correctly:

```bash
gemcode doctor
```

this checks that ollama is running, both models are pulled, and the project index exists. it prints exact fix commands for anything missing.

---

## quick start

```bash
cd your-project/

# index the project — builds a symbol map and embeds all code chunks
gemcode init

# start a chat session
gemcode chat
```

that's it. gemcode is now aware of your codebase and can read, explain, and edit files.

---

## commands

### `gemcode init`

scans the current directory and builds two indexes in `.gemcode/`:

- a **tree-sitter symbol map** — every file's imports, classes, and functions extracted into a compact text representation. injected into the system prompt at the start of every session so the model knows what exists and where without reading every file.
- a **semantic embedding index** — every file chunked into 40-line windows and embedded via `nomic-embed-text`. used mid-session when the symbol map isn't enough to answer a specific question.

run once per project. re-run after large refactors.

```bash
gemcode init

# use a different model
gemcode init --model llama3.1:8b --embed-model nomic-embed-text
```

---

### `gemcode reindex`

incrementally updates the index for files that changed since the last `init` or `reindex`. much faster than a full init on large projects — only changed files are re-embedded.

```bash
gemcode reindex
```

uses a manifest (`.gemcode/manifest.json`) to track file modification times. files that are new, modified, or deleted are the only ones that trigger re-embedding.

---

### `gemcode chat`

starts an interactive session. the model has access to three tools and will use them automatically:

| tool | what it does | requires confirmation |
|---|---|---|
| `read_file` | reads any file in the project | no |
| `write_file` | creates or overwrites a file | yes — shows a diff |
| `run_command` | runs a shell command | yes — shows the exact command |

```bash
gemcode chat

# pre-load specific files into context before the session starts
gemcode chat --context src/auth.py --context src/db.py

# single shot — run one message and exit (useful for scripting)
gemcode chat "summarize what main.py does"
```

the `--context` flag pre-reads files into the conversation history so the model can reference them without having to call `read_file` itself. useful when you know upfront which files are relevant.

---

### `gemcode doctor`

checks that everything needed to run gemcode is in place:

```bash
gemcode doctor
```

example output:

```
✓  ollama is running
✓  chat model 'gemma3:4b' is available
✓  embed model 'nomic-embed-text' is available
✓  codebase index exists (.gemcode/index.npz)
✓  codebase map exists (.gemcode/map.json)
✗  manifest exists (.gemcode/manifest.json) — needed for gemcode reindex
   fix: gemcode init
```

---

## how it works

### context strategy

gemcode uses two context systems layered on top of each other:

**tree-sitter map (always-on)**
at the start of every session, the symbol map is injected into the system prompt. it looks like this:

```
[auth/login.py] (python)
  imports: hashlib, utils.db
  classes: LoginHandler
  functions: authenticate, hash_password

[utils/db.py] (python)
  imports: json, pathlib
  functions: get_user, save_user
```

this gives the model a navigable skeleton of the whole repo without dumping thousands of lines of raw code into the context window.

**semantic search (on-demand)**
if the model's response looks uncertain (it says "i'm not sure", "i don't have access", or gives a very short answer with no code), gemcode embeds the user's question, searches the chunk index for the most relevant 40-line windows, and injects them into the conversation before retrying. this is the fallback path — the tree-sitter map handles most questions without it.

### the agentic loop

gemcode uses ReAct-style tool calling rather than native function-calling APIs (gemma3 doesn't support those). the model is instructed to emit tool calls as structured text:

```
TOOL_CALL: {"name": "read_file", "args": {"path": "auth/login.py"}}
```

gemcode parses this, executes the tool, injects the result as `TOOL_RESULT: ...`, and sends the updated history back to the model. this loop continues until the model produces a plain text response.

if the model emits a malformed tool call (broken json), gemcode catches it and injects a one-shot correction hint showing exactly what went wrong and a working example — giving the model a chance to self-fix before giving up.

### what lives on disk

```
your-project/
└── .gemcode/
    ├── map.json       # tree-sitter symbol map (prompt text, rebuilt on every init/reindex)
    ├── chunks.json    # raw text of every 40-line chunk
    ├── index.npz      # numpy array of embeddings, one row per chunk
    └── manifest.json  # {relative_path: mtime} for incremental reindex
```

no database, no daemon, no background process. everything is plain files.

---

## ignoring files

by default gemcode ignores: `__pycache__`, `.git`, `node_modules`, `.venv`, `venv`, `dist`, `build`, `*.egg-info`, `.gemcode`.

to add project-specific patterns, create a `.gemcodeignore` file in your project root. same syntax as `.gitignore`:

```
# secrets and credentials
.env
secrets/
*.pem
*.key

# generated files we don't want indexed
migrations/
*.pb.go
coverage/
```

patterns are merged with the defaults — you can't remove a default pattern, only add to them.

---

## supported languages

tree-sitter symbol extraction (imports, classes, functions) is supported for:

| language | extensions |
|---|---|
| python | `.py` |
| javascript | `.js`, `.jsx` |
| typescript | `.ts`, `.tsx` |

all other supported extensions (`.go`, `.rs`, `.c`, `.cpp`, `.h`, `.java`, `.rb`, `.md`, `.txt`, `.toml`, `.json`, `.yaml`, `.yml`) are chunked and embedded for semantic search but don't get symbol extraction — the model can still read and edit them, it just won't see them in the codebase map.

---

## vs code extension

the `vscode-gemcode/` directory contains a thin VS Code extension that opens a terminal panel and runs gemcode commands in your project root.

**install from source:**

```bash
cd vscode-gemcode
npm install
npm run compile
npm run package        # produces gemcode-0.1.0.vsix
npm run install-local  # installs it into vscode
```

**commands (open with cmd+shift+p):**

| command | shortcut |
|---|---|
| `gemcode: open chat` | `cmd+shift+g` (mac) / `ctrl+shift+g` |
| `gemcode: init / index project` | — |
| `gemcode: reindex changed files` | — |
| `gemcode: run doctor (check setup)` | — |

the extension reuses a single terminal panel named "gemcode" — it won't spawn a new panel on every command invocation.

> **note:** the extension requires `gemcode` to be on your PATH. if you installed via `pip install gemcode` and the scripts directory isn't on PATH, add it. run `gemcode doctor` in the terminal to verify.

---

## configuration

all options can be passed as flags — there's no config file. the most useful ones:

```bash
# use a different chat model (must support tool use or be instruction-tuned)
gemcode init --model llama3.1:8b
gemcode chat --model llama3.1:8b

# use a different embedding model
gemcode init --embed-model mxbai-embed-large

# flags are consistent across all commands
gemcode reindex --model llama3.1:8b --embed-model mxbai-embed-large
```

---

## development

```bash
git clone https://github.com/yourusername/gemcode
cd gemcode
pip install -e ".[dev]"

# run tests (no ollama needed for unit tests)
pytest

# run against a real project
cd /path/to/your/project
gemcode init
gemcode chat
```

the test suite covers tree-sitter extraction, chunking, cosine similarity math, file read/write tool logic, and prompt assembly — all without requiring ollama to be running. integration tests (actual model calls) are run manually.

---

## notes on model quality

gemcode uses `gemma3:4b` by default because it's the best local model at that size for coding tasks. it's not perfect — on complex multi-file edits it occasionally:

- writes syntactically correct but logically wrong code (always review diffs before confirming)
- uses `write_file` when a targeted patch would be better (full-file rewrites are the safest approach with this model)

if you have more RAM and want better results, `llama3.1:8b` or `qwen2.5:7b` produce noticeably cleaner edits. both support native tool calling via ollama so gemcode will automatically use that path instead of ReAct prompting if available.

---

## license

MIT
