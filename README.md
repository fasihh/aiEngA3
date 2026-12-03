# Cafe Assistant

A question-answering assistant for a small café. The café's information (menu, prices, allergens,
opening hours, accessibility, FAQs, staff policies) lives in plain text files. The project does four
things with them, one step at a time:

1. **RAG**: embeds the documents into ChromaDB and finds relevant passages by meaning.
2. **MCP**: exposes that search as tools on an MCP server, with a client that discovers and calls them.
3. **LLM + RAG**: lets an LLM choose a tool, then answers from what the tool returned.
4. **ReAct agent**: a hand-written loop where the LLM can call several tools in turn, look at each
   result, and stop only when it has enough evidence.

```
question
   │
   ▼
ChatAssistant (one tool call)  or  ReActAgent (loop)  ──►  LLM (Groq / OpenRouter)
   │  tool calls
   ▼
McpToolGateway  (MCP client)
   │  JSON-RPC over stdio
   ▼
MCP server:  search_knowledge · list_documents · get_document
   │
   ▼
KnowledgeService ──► ChromaDB  +  multilingual-e5-small embeddings
```

The design and the reasons behind it are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Run everything](#run-everything)
- [Working with each component](#working-with-each-component)
- [Project layout](#project-layout)
- [Extending the project](#extending-the-project)
- [Tests and checks](#tests-and-checks)
- [Troubleshooting](#troubleshooting)

## Requirements

- [uv](https://docs.astral.sh/uv/) (it creates the virtual environment and installs everything).
- Python 3.12 or newer. uv picks `3.12` from `.python-version` and downloads it if needed.
- About 2 GB of disk: CPU-only PyTorch plus the embedding model (about 470 MB, downloaded on first use).
- A free API key from [Groq](https://console.groq.com) or [OpenRouter](https://openrouter.ai).
  Only the chat and agent steps need it. Indexing, search and the MCP server work offline once the
  embedding model has been downloaded.

## Quick start

```bash
# 1. Install dependencies
uv sync

# 2. Add your API key (the .env file is git-ignored)
cp .env.example .env
#    then edit .env: set CAFE_LLM_PROVIDER and the matching key (GROQ_API_KEY or OPENROUTER_API_KEY)

# 3. Build the vector index (the first run downloads the embedding model)
uv run cafe-index

# 4. Ask something
uv run --env-file .env cafe-agent --ask "Can I bring my dog, and what is there to eat?"
```

Anything that calls the LLM must be started with `uv run --env-file .env ...` so the key is loaded.
Anything that does not (indexing, search, the MCP server, the tests) does not need it.

## Configuration

All settings are environment variables with sensible defaults (see
[`src/cafe_assistant/config.py`](src/cafe_assistant/config.py)). Put them in `.env` or export them.

| Variable | Default | What it does |
| --- | --- | --- |
| `CAFE_LLM_PROVIDER` | `groq` | `groq` or `openrouter` |
| `GROQ_API_KEY` / `OPENROUTER_API_KEY` | none | API key for the chosen provider |
| `CAFE_LLM_MODEL` | provider default | Model name. Defaults: `openai/gpt-oss-120b` (Groq), `meta-llama/llama-3.3-70b-instruct` (OpenRouter, not tested here) |
| `CAFE_DOCUMENTS_PATH` | `data/documents` | Folder of `.txt` files to index |
| `CAFE_CHROMA_PATH` | `chroma_db` | Where ChromaDB stores its data |
| `CAFE_COLLECTION` | `knowledge` | ChromaDB collection name |
| `CAFE_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Any sentence-transformers model |
| `CAFE_CHUNKING` | `paragraph` | `paragraph` or `whole` (see [chunking](#2-chunking)) |
| `CAFE_TOP_K` | `5` | Default number of passages a search returns |
| `CAFE_MAX_STEPS` | `8` | Step limit for the ReAct agent |
| `CAFE_ASSISTANT_DESCRIPTION` | `a friendly information assistant for a small café` | Who the assistant says it is, used in the prompts and the MCP server instructions |

If you change the embedding model, the chunking strategy or the documents, rebuild the index with
`uv run cafe-index`.

## Run everything

One script per stage, in the order they build on each other. Run them from the project root.

| Stage | Command | Needs API key | What you see |
| --- | --- | --- | --- |
| Index | `uv run cafe-index` | no | `Indexed 7 documents into 33 chunks` |
| A. RAG | `uv run python walkthrough/01_rag_compare.py` | no | Five questions run against whole-document and paragraph chunking, with distances |
| B. MCP, raw | `uv run python walkthrough/02_mcp_raw.py` | no | Every JSON-RPC line sent and received: `initialize`, `tools/list`, `tools/call` |
| B. MCP, SDK | `uv run python walkthrough/03_mcp_sdk.py` | no | The same exchanges through the SDK client |
| C. LLM + RAG | `uv run --env-file .env python walkthrough/04_llm_rag.py` | yes | The LLM's tool choice, what came back, the answer, and the out-of-scope test with and without the safeguard |
| D. ReAct | `uv run --env-file .env python walkthrough/05_react_agent.py` | yes | A step-by-step trace for the multi-part challenge question and for a simple one |

Saved example output from these scripts is in [reports/](reports/). Model answers vary a little from
run to run, so your output will not match those files word for word.

## Working with each component

### 1. Documents and indexing

Documents are plain `.txt` files in `data/documents/`. A section heading is a line in ALL CAPS on its
own, followed by its paragraphs. The paragraph chunker uses those headings.

```bash
uv run cafe-index                      # uses CAFE_CHUNKING (paragraph by default)
uv run cafe-index --chunking whole     # one chunk per document
```

Indexing rebuilds the collection from scratch, so it is safe to run repeatedly.

To use your own documents, point the project at another folder and re-index:

```bash
CAFE_DOCUMENTS_PATH=/path/to/my/texts uv run cafe-index
```

Use the same `CAFE_DOCUMENTS_PATH` and `CAFE_CHROMA_PATH` when you run the server, chat or agent
afterwards (or put them in `.env`).

### 2. Chunking

Defined in [`infrastructure/chunking/strategies.py`](src/cafe_assistant/infrastructure/chunking/strategies.py).

- `whole`: one chunk per document. Simple, but a long document dilutes any single fact.
- `paragraph`: splits on blank lines, follows the section headings, packs paragraphs up to 500
  characters and prefixes each chunk with the document title and heading.

To compare the two on five questions, run `walkthrough/01_rag_compare.py`.

### 3. Searching without an LLM

```bash
uv run cafe-search "Where can I lock up my bike?"
uv run cafe-search "dairy free options" -k 3
uv run cafe-search "opening hours" --source hours_access.txt
```

Output is ranked best first, with each chunk's id, section and cosine distance (lower is closer).
This is the quickest way to check whether retrieval is the problem when an answer looks wrong.

### 4. The MCP server

Start it on its own (it speaks MCP over stdio, so it waits for a client on stdin):

```bash
uv run cafe-server
```

Tools it exposes:

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search_knowledge` | `query` (required), `top_k` (1 to 20, default 5), `source` (optional document name) | Ranked passages with source and distance |
| `list_documents` | none | Document names, one per line |
| `get_document` | `name` | The full text of one document |

To see the protocol with nothing in between, run the raw walkthrough
(`uv run python walkthrough/02_mcp_raw.py`), or pipe a message in yourself:

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"demo","version":"0"}}}' | uv run cafe-server
```

The server writes only JSON-RPC to stdout. All logs go to stderr, which matters: a stray `print` in
server code corrupts the stream.

Other MCP clients can launch it too. A typical stdio configuration looks like this (use your own
absolute path; I have only tested this project with its own client, not with a desktop app):

```json
{
  "mcpServers": {
    "cafe": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/this/repo", "cafe-server"]
    }
  }
}
```

### 5. The MCP client in Python

[`McpToolGateway`](src/cafe_assistant/infrastructure/mcp/gateway.py) starts the server as a child
process, runs the handshake, and implements the `ToolGateway` interface the agent uses:

```python
import asyncio
from cafe_assistant.domain.models import ToolCall
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway


async def main() -> None:
    async with McpToolGateway() as gateway:
        for tool in await gateway.list_tools():
            print(tool.name, tool.input_schema.get("required", []))
        result = await gateway.call_tool(ToolCall("search_knowledge", {"query": "opening hours"}))
        print(result.is_error, result.content[:200])


asyncio.run(main())
```

### 6. One-shot chat (LLM + RAG)

The LLM may make exactly one tool call, then must answer.

```bash
uv run --env-file .env cafe-chat                       # interactive; empty line to quit
uv run --env-file .env cafe-chat --ask "Do you take reservations?"
uv run --env-file .env cafe-chat --no-guard --ask "..."  # plain prompt, no grounding rules
```

`--no-guard` swaps the grounded system prompt for a plain one. It exists to show what the safeguard
does for questions the documents cannot answer. The prompts live in
[`application/prompts.py`](src/cafe_assistant/application/prompts.py).

If the model wants a second tool call, chat answers "Sorry, I could not produce an answer." That is
the one-shot limit, and the reason the agent exists.

### 7. The ReAct agent

The LLM can call tools repeatedly. After every result it decides whether to look something else up or
to give the final answer.

```bash
uv run --env-file .env cafe-agent                      # interactive
uv run --env-file .env cafe-agent --ask "I'm bringing my cat. Can we sit outside, and what about allergies?"
uv run --env-file .env cafe-agent --ask "..." --max-steps 4
```

Each iteration is printed as it happens:

```
--- iteration 2 --------------------------------------------------
REASON   : the model's own reasoning, shortened
ACT      : search_knowledge({"query": "...", "top_k": 5})
OBSERVE  : 5 passages: faq.txt > ANIMALS (0.21), ...
NEXT     : decide again with the new observation in history
```

What the loop guards against (in [`application/agent/react.py`](src/cafe_assistant/application/agent/react.py)):

- unknown tool names and arguments that do not match the tool's schema (sent back to the LLM as errors);
- repeated identical calls (refused);
- tool failures and malformed LLM output (fed back, never raised);
- oversized tool results (truncated);
- the step limit: on the last step the LLM gets no tools and must answer from what it has, and only
  if that fails does the user see a fixed safe-stop message.

### 8. Changing the LLM

```bash
CAFE_LLM_PROVIDER=openrouter                # in .env, with OPENROUTER_API_KEY set
CAFE_LLM_MODEL=openai/gpt-oss-20b           # optional; any model that supports tool calling
```

Both providers use the OpenAI chat-completions protocol, so a single adapter
([`openai_compatible.py`](src/cafe_assistant/infrastructure/llm/openai_compatible.py)) covers them.
To see which models your Groq key can use:

```bash
uv run --env-file .env python -c "import os; from openai import OpenAI; c = OpenAI(base_url='https://api.groq.com/openai/v1', api_key=os.environ['GROQ_API_KEY']); print(*sorted(m.id for m in c.models.list().data), sep='\n')"
```

## Project layout

```
src/cafe_assistant/
  config.py              settings from environment variables
  domain/                models, interfaces (ports) and errors; plain Python, no I/O
  application/
    indexing.py          load -> chunk -> store
    retrieval.py         search, list and fetch documents
    chat.py              one-shot tool-using chat
    prompts.py           system prompts
    agent/react.py       the ReAct loop
    agent/validation.py  checks tool calls against their JSON Schema
  infrastructure/
    documents/           reads .txt files
    chunking/            whole and paragraph strategies
    embeddings/          sentence-transformers adapter
    vectorstore/         ChromaDB adapter
    llm/                 OpenAI-compatible adapter (Groq, OpenRouter)
    mcp/                 server, client gateway, result formatting
  interface/             CLI commands, MCP server entry point, and the one place objects are wired together
walkthrough/             one runnable script per stage
tests/                   unit tests, plus one end-to-end integration test
reports/                 saved output from the walkthrough scripts
data/documents/          the café's text files
```

Dependencies point inward: `interface -> application -> domain <- infrastructure`. The application
layer only sees interfaces such as `VectorStore`, `LLMClient` and `ToolGateway`, so each adapter can
be replaced without touching the logic.

## Tests and checks

```bash
uv run pytest                      # everything (the integration test needs the index and loads the model)
uv run pytest -m "not integration" # fast unit tests only, no model download needed
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

The unit tests use a fake embedder and a scripted LLM, so they run offline and are deterministic. The
integration test starts the real server over stdio and talks to it with the real client.

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `Set GROQ_API_KEY (see .env.example)` | The key is not loaded. Run with `uv run --env-file .env ...` and check the variable name in `.env`. |
| `404 ... model ... does not exist or you do not have access` | Your account cannot use the default model. Set `CAFE_LLM_MODEL` to one from the model list command in [Changing the LLM](#8-changing-the-llm). |
| Search or the server returns "No matching passages" or nothing at all | The index is empty or built from another folder. Run `uv run cafe-index` with the same `CAFE_*` settings. |
| First run is slow | The embedding model (about 470 MB) is downloading. Later runs reuse it. |
| `You are sending unauthenticated requests to the HF Hub` | A harmless warning. Set `HF_TOKEN` to silence it. |
| `429` or rate-limit errors | Free-tier limits. The client retries a couple of times; otherwise wait, or switch to a smaller model such as `openai/gpt-oss-20b`. |
| Chat says "Sorry, I could not produce an answer." | The model wanted a second tool call, which one-shot chat does not allow. Use `cafe-agent` for questions that need several lookups. |
| The agent returns the step-limit message | It could not finish within `CAFE_MAX_STEPS`. Raise the limit or make the question more specific. |
| MCP client errors about invalid JSON | Something wrote to the server's stdout. Server code must log to stderr only. |
| Documents changed but answers did not | Re-run `uv run cafe-index`. |
