import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_FILE = PROJECT_ROOT / "company_policy.txt"
SPACEPROJECT_DIR = PROJECT_ROOT / "spaceproject"

SIMILARITY_THRESHOLD = 0.25  # الحد الأدنى للتشابه الأولي (25%)
RERANK_THRESHOLD = 0.5       # الحد الأدنى للتقييم الدقيق (50%)
VECTOR_CANDIDATE_K = 8       # عدد القطع التي نجلبها في البحث الأولي
RERANK_TOP_K = 4             # أقصى عدد قطع نرسلها للنموذج ليجيب منها


def load_environment() -> None:
    load_dotenv()
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY is missing in .env")


def create_llm():
    return init_chat_model(
        model="openai/gpt-4o-mini",
        model_provider="openrouter",
    )


def create_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
    )
