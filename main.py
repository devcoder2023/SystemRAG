import os
import uuid
import subprocess
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

if not os.getenv("OPENROUTER_API_KEY"):
    raise ValueError("OPENROUTER_API_KEY is missing in .env")

llm = init_chat_model(
    model="openai/gpt-4o-mini",
    model_provider="openrouter",
)


# ============ دالة قراءة الملفات وتقطيعها (Chunking + Overlap) ============

def load_and_chunk_file(
    file_path: str,
    chunk_size: int = 300,
    chunk_overlap: int = 60,
) -> list[Document]:
    """
    تقرأ محتوى ملف (.txt, .md, أو .pdf) وتقسمه إلى Chunks مع تداخل (Overlap)
    للحفاظ على السياق بين نهاية قطعة وبداية القطعة التالية.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    raw_docs: list[Document] = []

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                raw_docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": os.path.basename(file_path), "page": page_num},
                    )
                )
    else:
        # للملفات النصية (.txt, .md, إلخ)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        raw_docs.append(
            Document(
                page_content=content,
                metadata={"source": os.path.basename(file_path)},
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # أقصى عدد أحرف لكل قطعة
        chunk_overlap=chunk_overlap,  # عدد الأحرف المتداخلة بين كل قطعتين متتاليتين
        add_start_index=True,         # يحفظ موقع بداية كل قطعة داخل النص الأصلي
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(raw_docs)

    print(
        f"[LOADER] Loaded '{os.path.basename(file_path)}' -> "
        f"{len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


# ============ تجهيز قاعدة المعرفة (ملف سياسة الشركة + البيانات الأساسية) ============

POLICY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "company_policy.txt")

# إنشاء ملف سياسة شركة تجريبي تلقائياً إن لم يكن موجوداً
if not os.path.exists(POLICY_FILE):
    sample_policy = """Company Policy - Remote Work & Working Hours:
Employees are allowed to work remotely up to 2 days per week with prior approval from their direct manager.
Core working hours are from 9:00 AM to 5:00 PM, Sunday through Thursday.

Company Policy - Annual Leave:
Full-time employees receive 30 calendar days of paid annual leave per year.
Leave requests must be submitted through the HR portal at least 14 days in advance.

Company Policy - Equipment & Security:
The company provides a laptop for work purposes. Installing unauthorized software is strictly prohibited.
Employees must use the company VPN when accessing internal systems from outside the office.
"""
    with open(POLICY_FILE, "w", encoding="utf-8") as f:
        f.write(sample_policy)

# 1. بيانات ثابتة مع ربط السياق بالكيان (John Doe)
KNOWLEDGE_BASE = [
    "John Doe: My name is John Doe. I am 25 years old and I live in New York.",
    "John Doe: I work as a software engineer and I love to code in Python and build AI agents.",
    "John Doe: In my free time, I love to travel and explore new places around the world.",
]

base_splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=30,
    add_start_index=True,
    separators=["\n\n", "\n", ".", " "],
)
base_docs = [
    Document(page_content=content, metadata={"source": "personal_profile"})
    for content in KNOWLEDGE_BASE
]
base_chunks = base_splitter.split_documents(base_docs)

# 2. قراءة وتقطيع ملف سياسة الشركة مع Overlap
policy_chunks = load_and_chunk_file(
    file_path=POLICY_FILE,
    chunk_size=220,
    chunk_overlap=50,
)

# دمج جميع الـ Chunks وإعطاؤها أرقاماً تسلسلية
all_chunks = base_chunks + policy_chunks
for idx, chunk in enumerate(all_chunks):
    chunk.metadata["chunk_id"] = idx

# ============ إعداد Embeddings والـ Vector Store ============

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,
)

vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(all_chunks)

SIMILARITY_THRESHOLD = 0.25


# ============ تعريف الحالة والمصنف ============

class IntentClassifier(BaseModel):
    message_intent: Literal["chat", "knowledge", "code"] = Field(
        ...,
        description="Classify whether the user wants to just chat, ask for knowledge, or change code in the project.",
    )


class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None


def classify_intent(state: State):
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

def prompt_llm_chat(state: State):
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


def prompt_llm_rag(state: State):
    print("[3] RAG Agent started")
    query = state["messages"][-1].content

    results_with_scores = vector_store.similarity_search_with_score(query, k=4)
    sorted_results = sorted(results_with_scores, key=lambda x: x[1], reverse=True)

    print("\n--- [RAG Semantic Similarity Comparison] ---")
    matched_docs = []
    for rank, (doc, score) in enumerate(sorted_results, start=1):
        status = "✅ MATCH" if score >= SIMILARITY_THRESHOLD else "❌ BELOW THRESHOLD"
        source = doc.metadata.get("source", "unknown")
        start_idx = doc.metadata.get("start_index", 0)
        print(
            f"Rank #{rank} | Chunk ID: {doc.metadata.get('chunk_id')} | "
            f"Source: {source} (start={start_idx}) | Score: {score:.4f} | {status}\n"
            f"  -> Content: {doc.page_content}"
        )
        if score >= SIMILARITY_THRESHOLD:
            matched_docs.append((doc, score))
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
        f"[Source: {doc.metadata.get('source')} | Similarity: {score:.2f}]\n{doc.page_content}"
        for doc, score in matched_docs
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


def prompt_llm_code(state: State):
    userprompt = state["messages"][-1].content
    workspace = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spaceproject")

    if not os.path.isdir(workspace):
        print(f"Workspace not found: {workspace}")
        raise FileNotFoundError(f"Workspace not found: {workspace}")

    env = os.environ.copy()
    env["PWD"] = workspace

    command = ["opencode", "run", userprompt]
    result = subprocess.run(
        command,
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
    )

    output = result.stdout.strip() or result.stderr.strip()
    return {"messages": [{"role": "assistant", "content": output}]}


# ============ بناء وتشغيل الـ Graph ============

graph_builder = StateGraph(State)

graph_builder.add_node("classifier", classify_intent)
graph_builder.add_node("chat_agent", prompt_llm_chat)
graph_builder.add_node("rag_agent", prompt_llm_rag)
graph_builder.add_node("coding_agent", prompt_llm_code)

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
graph = graph_builder.compile(checkpointer=checkpointer)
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