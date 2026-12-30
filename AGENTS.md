# AGENTS.md

## Run & test

- Python 3.14 project managed by `uv`; dependencies are in `uv.lock`.
- Launch the interactive CLI with `uv run python main.py` or `uv run agentai` (same `agentai.cli.main` entrypoint). It runs until `exit`/`quit`.
- Run tests with `uv run python -m unittest discover -s tests -v` (stdlib `unittest`, no network needed).
- Startup makes network calls: `agentai.cli.run_cli` loads `.env`, requires `OPENROUTER_API_KEY`, then builds/embeds the knowledge base before the prompt loop. Importing package modules no longer triggers this.
- No linters, typecheckers, or CI configs exist; `py_compile` plus the unit tests are the available checks.

## Architecture

- `src/agentai/` is the real application package; root `main.py` is only a thin launcher. Modules: `config.py` (env, models, paths, thresholds), `loader.py` (file loading/chunking), `knowledge.py` (policy file, profile data, vector store), `reranker.py` (LLM rerank), `graph.py` (state/nodes/graph), `cli.py` (interactive loop).
- `graph.build_graph(llm, vector_store, workspace)` builds the LangGraph `StateGraph`: `classifier` routes the last user message via structured output to `chat_agent`, `rag_agent` (for `knowledge`), or `coding_agent` (for `code`). Nodes and helpers take dependencies as arguments rather than module globals.
- `build_vector_store` creates an in-memory vector store from hardcoded `KNOWLEDGE_BASE` (personal profile) plus `company_policy.txt` (split into chunks). Both use `RecursiveCharacterTextSplitter` with overlap. If `company_policy.txt` is deleted, `ensure_policy_file` recreates a default copy.
- `rag_agent` retrieves `VECTOR_CANDIDATE_K = 8` chunks by cosine similarity from `InMemoryVectorStore` (higher is better), then sends all candidates to an LLM reranker (`RerankResult` structured output, one extra LLM call per knowledge query) scoring relevance 0-1. It keeps the top `RERANK_TOP_K = 4` with score >= `RERANK_THRESHOLD = 0.5`, and refuses to answer if none pass. If reranking fails or returns no usable scores, it falls back to vector similarity ordered by `SIMILARITY_THRESHOLD = 0.25`. Tune these constants in `src/agentai/config.py`.
- Conversation state uses `InMemorySaver`; it is not persisted across runs. All chunks and vectors are also in-memory and rebuilt each startup.
- `coding_agent` shells out to the external `opencode` CLI (`opencode run <prompt>`) in `<repo>/spaceproject` (see `config.SPACEPROJECT_DIR`). That directory is not checked in; create it before exercising the `code` route, otherwise the node raises `FileNotFoundError`.

## Config quirks

- The LLM is hardcoded to `openai/gpt-4o-mini` via `init_chat_model(..., model_provider="openrouter")`; `.env`'s `MODEL_NAME` is currently unused.
- Embeddings use `OpenAIEmbeddings` with `base_url="https://openrouter.ai/api/v1"` and `OPENROUTER_API_KEY`, not `OPENAI_API_KEY`.
- `POLICY_FILE` and `SPACEPROJECT_DIR` are resolved from the repo root in `config.py`; keep them anchored there if modules move.
