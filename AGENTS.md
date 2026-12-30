# AGENTS.md

## Run

- Python 3.14 project managed by `uv`; dependencies are in `uv.lock`.
- Enter the interactive CLI with `uv run python main.py` (or `.venv/bin/python main.py`). It runs until `exit`/`quit`.
- Startup makes network calls: it requires `OPENROUTER_API_KEY` in `.env` and embeds the knowledge base before the prompt loop. It will also fail if `company_policy.txt` cannot be recreated when missing.
- `uv run agentai` is NOT the app: the `agentai:main` script in `src/agentai/__init__.py` only prints a placeholder greeting. Real application code lives solely in root `main.py`.

## Architecture

- `main.py` builds a LangGraph `StateGraph`: `classifier` routes the last user message via structured output to `chat_agent`, `rag_agent` (for `knowledge`), or `coding_agent` (for `code`).
- On import, `main.py` creates an in-memory vector store from two sources: hardcoded `KNOWLEDGE_BASE` (personal profile) and `company_policy.txt` (split into chunks). Both use `RecursiveCharacterTextSplitter` with overlap. If `company_policy.txt` is deleted, `main.py` recreates a default copy.
- `rag_agent` retrieves `VECTOR_CANDIDATE_K = 8` chunks by cosine similarity from `InMemoryVectorStore` (higher is better), then sends all candidates to an LLM reranker (`RerankResult` structured output, one extra LLM call per knowledge query) scoring relevance 0-1. It keeps the top `RERANK_TOP_K = 4` with score >= `RERANK_THRESHOLD = 0.5`, and refuses to answer if none pass. If reranking fails or returns no usable scores, it falls back to vector similarity ordered by `SIMILARITY_THRESHOLD = 0.25`. Tune these constants in `main.py`.
- Conversation state uses `InMemorySaver`; it is not persisted across runs. All chunks and vectors are also in-memory and rebuilt each startup.
- `coding_agent` shells out to the external `opencode` CLI (`opencode run <prompt>`) in `./spaceproject` next to `main.py`. That directory is not checked in; create it before exercising the `code` route, otherwise the node raises `FileNotFoundError`.

## Config quirks

- `llm` is hardcoded to `openai/gpt-4o-mini` via `init_chat_model(..., model_provider="openrouter")`; `.env`'s `MODEL_NAME` is currently unused.
- Embeddings use `OpenAIEmbeddings` with `base_url="https://openrouter.ai/api/v1"` and `OPENROUTER_API_KEY`, not `OPENAI_API_KEY`.
- There are no tests, linters, typecheckers, or CI configs in this repo; verify changes by running the CLI (or importing helpers with a valid key).
