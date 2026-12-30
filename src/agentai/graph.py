import os
import subprocess
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .config import (
    RERANK_THRESHOLD,
    RERANK_TOP_K,
    SIMILARITY_THRESHOLD,
    SPACEPROJECT_DIR,
    VECTOR_CANDIDATE_K,
)
from .reranker import rerank_candidates


# ============ تعريف الحالة والمصنف ============

class IntentClassifier(BaseModel):
    message_intent: Literal["chat", "knowledge", "code"] = Field(
        ...,
        description="Classify whether the user wants to just chat, ask for knowledge, or change code in the project.",
    )


class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None


def classify_intent(state: State, llm):
    print("[1] Classifier started", flush=True)
    structured_llm = llm.with_structured_output(IntentClassifier)

    result = structured_llm.invoke([
        {
            "role": "system",
            "content": """
Classify the user's intent into exactly one category:

- chat: General conversation, greetings, opinions, and casual questions.
- knowledge: Questions asking about facts, company policy, leave, remote work,
  security, or personal information stored in the knowledge base.
- code: Requests to write, explain, debug, or modify code.

Return the appropriate category.
            """,
        },
        {
            "role": "user",
            "content": state["messages"][-1].content,
        },
    ])

    print(f"[2] Classifier succeeded -> Intent: {result.message_intent}", flush=True)
    return {"message_intent": result.message_intent}


# ============ PROMPT LLM FUNCTIONS ============

def prompt_llm_chat(state: State, llm):
    print("[3] Chat Agent started")
    messages = [
        {"role": "system", "content": "You are a talkative chatbot for fun. Be nice."}
    ] + state["messages"]

    try:
        response = llm.invoke(messages)
        print("[4] Chat Agent succeeded")
        return {"messages": [{"role": "assistant", "content": response.content}]}
    except Exception as e:
        print(f"[ERROR] Chat Agent failed: {repr(e)}")
        raise


def prompt_llm_rag(state: State, llm, vector_store):
    print("[3] RAG Agent started")
    query = state["messages"][-1].content

    results_with_scores = vector_store.similarity_search_with_score(
        query, k=VECTOR_CANDIDATE_K
    )
    candidates = sorted(results_with_scores, key=lambda x: x[1], reverse=True)

    print("\n--- [RAG Vector Retrieval Candidates] ---")
    for rank, (doc, score) in enumerate(candidates, start=1):
        source = doc.metadata.get("source", "unknown")
        start_idx = doc.metadata.get("start_index", 0)
        print(
            f"Rank #{rank} | Chunk ID: {doc.metadata.get('chunk_id')} | "
            f"Source: {source} (start={start_idx}) | Cosine Similarity: {score:.4f}\n"
            f"  -> Content: {doc.page_content}"
        )
    print("--------------------------------------------\n")

    reranked = rerank_candidates(query, candidates, llm)

    if reranked is None:
        matched_docs = [
            (doc, similarity, similarity)
            for doc, similarity in candidates
            if similarity >= SIMILARITY_THRESHOLD
        ][:RERANK_TOP_K]
        print(
            f"--- [RAG Fallback Ranking: similarity >= {SIMILARITY_THRESHOLD}] "
            f"Selected {len(matched_docs)} chunk(s) ---\n"
        )
    else:
        print("--- [RAG Rerank Results] ---")
        matched_docs = []
        for rank, (doc, similarity, rerank_score) in enumerate(reranked, start=1):
            is_match = rerank_score >= RERANK_THRESHOLD
            status = "✅ MATCH" if is_match else "❌ BELOW THRESHOLD"
            source = doc.metadata.get("source", "unknown")
            start_idx = doc.metadata.get("start_index", 0)
            print(
                f"Rank #{rank} | Chunk ID: {doc.metadata.get('chunk_id')} | "
                f"Source: {source} (start={start_idx}) | Cosine: {similarity:.4f} | "
                f"Rerank: {rerank_score:.4f} | {status}\n"
                f"  -> Content: {doc.page_content}"
            )
            if is_match and len(matched_docs) < RERANK_TOP_K:
                matched_docs.append((doc, similarity, rerank_score))
        print("--------------------------------------------\n")

    if not matched_docs:
        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": "I do not have sufficiently relevant information in the knowledge base to answer that.",
                }
            ]
        }

    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source')} | Similarity: {similarity:.2f} | "
        f"Relevance: {rerank_score:.2f}]\n{doc.page_content}"
        for doc, similarity, rerank_score in matched_docs
    )

    system_prompt = (
        "You are a RAG assistant. Answer using ONLY the provided context. "
        "If the answer is not clearly in the context, state clearly that you do not know.\n\n"
        f"Context:\n{context}"
    )
    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    response = llm.invoke(messages)

    print("[4] RAG Agent succeeded")
    return {"messages": [{"role": "assistant", "content": response.content}]}


def prompt_llm_code(state: State, workspace: str | os.PathLike = SPACEPROJECT_DIR):
    userprompt = state["messages"][-1].content
    workspace_path = os.fspath(workspace)

    if not os.path.isdir(workspace_path):
        print(f"Workspace not found: {workspace_path}")
        raise FileNotFoundError(f"Workspace not found: {workspace_path}")

    env = os.environ.copy()
    env["PWD"] = workspace_path

    command = ["opencode", "run", userprompt]
    result = subprocess.run(
        command,
        cwd=workspace_path,
        env=env,
        capture_output=True,
        text=True,
    )

    output = result.stdout.strip() or result.stderr.strip()
    return {"messages": [{"role": "assistant", "content": output}]}


# ============ بناء وتشغيل الـ Graph ============

def build_graph(llm, vector_store, workspace: str | os.PathLike = SPACEPROJECT_DIR):
    def classifier_node(state: State):
        return classify_intent(state, llm)

    def chat_node(state: State):
        return prompt_llm_chat(state, llm)

    def rag_node(state: State):
        return prompt_llm_rag(state, llm, vector_store)

    def code_node(state: State):
        return prompt_llm_code(state, workspace)

    graph_builder = StateGraph(State)

    graph_builder.add_node("classifier", classifier_node)
    graph_builder.add_node("chat_agent", chat_node)
    graph_builder.add_node("rag_agent", rag_node)
    graph_builder.add_node("coding_agent", code_node)

    graph_builder.add_edge(START, "classifier")
    graph_builder.add_conditional_edges(
        "classifier",
        lambda state: state.get("message_intent") or "chat",
        {
            "chat": "chat_agent",
            "knowledge": "rag_agent",
            "code": "coding_agent",
        },
    )

    graph_builder.add_edge("chat_agent", END)
    graph_builder.add_edge("rag_agent", END)
    graph_builder.add_edge("coding_agent", END)

    checkpointer = InMemorySaver()
    return graph_builder.compile(checkpointer=checkpointer)
