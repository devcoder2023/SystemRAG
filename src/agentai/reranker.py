from pydantic import BaseModel, Field
from langchain_core.documents import Document


class RerankScore(BaseModel):
    chunk_id: int = Field(..., description="Chunk ID from the candidate list.")
    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Relevance of the chunk to the user query, from 0 (irrelevant) to 1 (highly relevant).",
    )


class RerankResult(BaseModel):
    scores: list[RerankScore]


def rerank_candidates(
    query: str,
    candidates: list[tuple[Document, float]],
    llm,
) -> list[tuple[Document, float, float]] | None:
    """Score vector candidates with an LLM reranker.

    Returns tuples of (document, vector_similarity, rerank_score) sorted by
    rerank score, or None if reranking fails so the caller can fall back to
    vector similarity.
    """
    if not candidates:
        return []

    candidate_text = "\n\n".join(
        f"Chunk ID: {doc.metadata.get('chunk_id')}\n"
        f"Source: {doc.metadata.get('source', 'unknown')}\n"
        f"Content: {doc.page_content}"
        for doc, _ in candidates
    )

    rerank_prompt = (
        "You are a reranking model for a RAG system. Score how well each "
        "candidate chunk answers or supports the user's query.\n"
        "Use the full 0.0-1.0 range: 1.0 means directly answers the query, "
        "0.5 means partially relevant, and 0.0 means unrelated.\n"
        "Score every candidate chunk exactly once using its Chunk ID.\n\n"
        f"User query:\n{query}\n\n"
        f"Candidate chunks:\n{candidate_text}"
    )

    try:
        structured_llm = llm.with_structured_output(RerankResult)
        result = structured_llm.invoke([
            {
                "role": "system",
                "content": "Return relevance scores for all candidate chunks. Do not omit any chunk.",
            },
            {"role": "user", "content": rerank_prompt},
        ])
    except Exception as e:
        print(f"[RERANK] Failed, falling back to vector similarity: {e!r}", flush=True)
        return None

    score_map = {
        item.chunk_id: max(0.0, min(1.0, item.relevance_score))
        for item in result.scores
    }
    if not any(doc.metadata.get("chunk_id") in score_map for doc, _ in candidates):
        print("[RERANK] No usable scores returned, falling back to vector similarity.", flush=True)
        return None

    reranked = [
        (doc, similarity, score_map.get(doc.metadata.get("chunk_id"), 0.0))
        for doc, similarity in candidates
    ]
    reranked.sort(key=lambda item: (item[2], item[1]), reverse=True)
    return reranked
