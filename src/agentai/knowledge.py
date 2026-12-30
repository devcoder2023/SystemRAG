import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import POLICY_FILE
from .loader import load_and_chunk_file


# ============ تجهيز قاعدة المعرفة (ملف سياسة الشركة + البيانات الأساسية) ============

SAMPLE_POLICY = """Company Policy - Remote Work & Working Hours:
Employees are allowed to work remotely up to 2 days per week with prior approval from their direct manager.
Core working hours are from 9:00 AM to 5:00 PM, Sunday through Thursday.

Company Policy - Annual Leave:
Full-time employees receive 30 calendar days of paid annual leave per year.
Leave requests must be submitted through the HR portal at least 14 days in advance.

Company Policy - Equipment & Security:
The company provides a laptop for work purposes. Installing unauthorized software is strictly prohibited.
Employees must use the company VPN when accessing internal systems from outside the office.
"""

# 1. بيانات ثابتة مع ربط السياق بالكيان (John Doe)
KNOWLEDGE_BASE = [
    "John Doe: My name is John Doe. I am 25 years old and I live in New York.",
    "John Doe: I work as a software engineer and I love to code in Python and build AI agents.",
    "John Doe: In my free time, I love to travel and explore new places around the world.",
]


def ensure_policy_file(policy_file: str | Path = POLICY_FILE) -> None:
    """Create the default company policy file if it does not exist."""
    if not os.path.exists(policy_file):
        with open(policy_file, "w", encoding="utf-8") as f:
            f.write(SAMPLE_POLICY)


def build_chunks(policy_file: str | Path = POLICY_FILE) -> list[Document]:
    """Load and chunk both the fixed profile data and the policy file."""
    ensure_policy_file(policy_file)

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
        file_path=str(policy_file),
        chunk_size=220,
        chunk_overlap=50,
    )

    # دمج جميع الـ Chunks وإعطاؤها أرقاماً تسلسلية
    all_chunks = base_chunks + policy_chunks
    for idx, chunk in enumerate(all_chunks):
        chunk.metadata["chunk_id"] = idx
    return all_chunks


def build_vector_store(
    embeddings,
    policy_file: str | Path = POLICY_FILE,
) -> InMemoryVectorStore:
    """Build the in-memory vector store from the local knowledge base."""
    all_chunks = build_chunks(policy_file)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(all_chunks)
    return vector_store
