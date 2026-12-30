import uuid

from .config import create_embeddings, create_llm, load_environment
from .graph import build_graph
from .knowledge import build_vector_store


def run_cli() -> None:
    load_environment()
    llm = create_llm()
    embeddings = create_embeddings()
    vector_store = build_vector_store(embeddings)
    graph = build_graph(llm, vector_store)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    while True:
        user_message = input("Enter message (or 'exit'): ").strip()
        if user_message.lower() in {"exit", "quit"}:
            break
        if not user_message:
            continue
        result = graph.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )
        print(result["messages"][-1].content)


def main() -> None:
    run_cli()
