# OWN AI Agent

A command-line AI assistant built in Python. It streams responses from an OpenAI-compatible chat API, calls tools when useful, searches a local company knowledge base, and saves conversations so they can be resumed later.

## Features

- Streamed chat responses and model tool calling
- MCP tools for the current time and a configured default city
- Local weather lookup through `wttr.in`
- Semantic search over text documents in `knowledge_base/`
- Saved, resumable conversations with `/new`, `/chats`, and `/resume`
- A five-step limit on consecutive tool calls

## Requirements

- Python 3.12 or later
- An OpenAI-compatible chat and embeddings API
- The chat model `qwen3:4b` by default; change the model in `simple_ai_assistant.py` if your provider uses another name

The code uses `openai`, `python-dotenv`, `numpy`, `requests`, and `fastmcp`.

## Setup

Clone the repository and open a terminal in its root directory. Create and activate a virtual environment, then install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install openai python-dotenv numpy requests fastmcp
```

Create a `.env` file in the project root:

```dotenv
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL_EMBEDDING=nomic-embed-text
KB_FOLDER=knowledge_base
VECTOR_STORE_FILE=knowledge_base/vector_store.json
CHAT_FOLDER=Chat_Folder
```

These example connection settings are for a local Ollama server with its OpenAI-compatible API enabled. For another provider, use its API base URL, key, and embedding model name. Keep `.env` private; it is ignored by Git.

The assistant's chat model is currently set to `qwen3:4b` in `simple_ai_assistant.py`. If using Ollama, make sure that model and the embedding model are available to your server.

## Run

From the repository root, with the virtual environment active and your API service running:

```powershell
python simple_ai_assistant.py
```

The assistant starts the utility MCP server as a child process. Type a message at the `YOU` prompt. The built-in commands are:

| Command | Action |
| --- | --- |
| `/new` | Start a new conversation |
| `/chats` | List saved conversations |
| `/resume` | Select a saved conversation to continue |
| `bye`, `exit`, `stop`, or `goodbye` | Exit |

## Knowledge base

Place UTF-8 `.txt` documents in the folder configured by `KB_FOLDER`. The repository includes sample HR, leave, medical, hiring, travel, and technical documents. The assistant searches for the most relevant text chunks and uses them to answer organization-specific questions.

`rag.py` reads the vector store configured by `VECTOR_STORE_FILE`. If that file does not exist, it chunks the text files and creates embeddings with `MODEL_EMBEDDING`, then saves the results. Use the same embedding model that produced an existing vector store. If you change embedding models, remove or move the old vector store before starting the assistant so it can be rebuilt.

## Project structure

```text
simple_ai_assistant.py   Interactive chat loop and tool orchestration
tools.py                 Local weather and knowledge-search tools
rag.py                   Text chunking, embeddings, and semantic search
memory.py                Save, list, load, and resume conversations
mcp_client.py            Connect to the utility MCP server
mcp_server/              MCP server implementations
knowledge_base/          Searchable text documents and vector store
Utilities/               Small shared utilities, including debug logging
Code Snippets/           Experiments and example scripts
```

The running assistant launches `mcp_server/utilitiesServer.py` for the time and default-city tools. Weather and knowledge-base searches are currently registered as local tools in `tools.py`. The other MCP server files can be run or integrated separately.

## Conversation data

Conversation JSON files are written under `CHAT_FOLDER` (default: `Chat_Folder/`). They stay on the local machine and are excluded from Git. Treat them as private because they can contain prompts, responses, and retrieved document excerpts.

## Troubleshooting

- **Connection or authentication error:** Check `BASE_URL`, `API_KEY`, and that the API service is running.
- **Embedding request error:** Check `MODEL_EMBEDDING` and confirm the provider serves that model.
- **Vector shape mismatch:** The saved vectors were created by a different embedding model. Move or remove the configured vector store and restart to rebuild it.
- **Knowledge base folder error:** Check that `KB_FOLDER` points to an existing folder containing `.txt` files.
- **Saved chats do not appear:** Check that `CHAT_FOLDER` is set and points to the folder where the JSON files are stored.

## Development notes

There is no dependency lock file yet. The chat model name is currently set in `simple_ai_assistant.py`, while API and knowledge-base paths are read from `.env`.
