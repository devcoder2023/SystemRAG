import io
import unittest
from contextlib import redirect_stdout

from langchain_core.documents import Document

from agentai.reranker import RerankResult, RerankScore, rerank_candidates


class StubLLM:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def with_structured_output(self, schema):
        llm = self

        class Structured:
            def invoke(self, messages):
                if llm.error is not None:
                    raise llm.error
                return llm.result

        return Structured()


def make_candidates():
    return [
        (Document(page_content="remote work", metadata={"chunk_id": 1}), 0.8),
        (Document(page_content="laptop security", metadata={"chunk_id": 2}), 0.4),
    ]


class RerankerTests(unittest.TestCase):
    def test_orders_by_rerank_score_then_similarity(self):
        result = RerankResult(
            scores=[
                RerankScore(chunk_id=1, relevance_score=0.3),
                RerankScore(chunk_id=2, relevance_score=0.9),
            ]
        )
        reranked = rerank_candidates("hardware", make_candidates(), StubLLM(result=result))

        self.assertEqual(
            [(doc.metadata["chunk_id"], similarity, score) for doc, similarity, score in reranked],
            [(2, 0.4, 0.9), (1, 0.8, 0.3)],
        )

    def test_missing_score_defaults_to_zero(self):
        result = RerankResult(scores=[RerankScore(chunk_id=1, relevance_score=0.7)])
        reranked = rerank_candidates("x", make_candidates(), StubLLM(result=result))

        self.assertEqual(reranked[0][0].metadata["chunk_id"], 1)
        self.assertEqual(reranked[1][2], 0.0)

    def test_failure_returns_none_for_fallback(self):
        with redirect_stdout(io.StringIO()):
            result = rerank_candidates(
                "x", make_candidates(), StubLLM(error=RuntimeError("boom"))
            )
        self.assertIsNone(result)

    def test_no_usable_scores_returns_none(self):
        result = RerankResult(scores=[RerankScore(chunk_id=99, relevance_score=0.9)])
        with redirect_stdout(io.StringIO()):
            reranked = rerank_candidates("x", make_candidates(), StubLLM(result=result))
        self.assertIsNone(reranked)

    def test_empty_candidates_returns_empty_list(self):
        self.assertEqual(rerank_candidates("x", [], StubLLM()), [])


if __name__ == "__main__":
    unittest.main()
