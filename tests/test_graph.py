import io
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from langchain_core.documents import Document

from agentai.graph import build_graph, prompt_llm_code, prompt_llm_rag


class FailingRerankLLM:
    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                raise RuntimeError("rerank unavailable")

        return Structured()

    def invoke(self, messages):
        return SimpleNamespace(content="final answer")


class FakeVectorStore:
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="Employees may work remotely two days per week.",
                    metadata={"chunk_id": 0, "source": "company_policy.txt", "start_index": 0},
                ),
                0.6,
            )
        ]


class GraphTests(unittest.TestCase):
    def test_build_graph_registers_expected_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = build_graph(FailingRerankLLM(), FakeVectorStore(), workspace=tmp)
        nodes = set(graph.get_graph().nodes)
        self.assertTrue(
            {"classifier", "chat_agent", "rag_agent", "coding_agent"} <= nodes
        )

    def test_rag_falls_back_to_similarity_when_rerank_fails(self):
        state = {"messages": [SimpleNamespace(content="Can I work remotely?")]}
        with redirect_stdout(io.StringIO()):
            result = prompt_llm_rag(state, FailingRerankLLM(), FakeVectorStore())
        self.assertEqual(result["messages"][0]["content"], "final answer")

    def test_code_agent_missing_workspace_raises(self):
        state = {"messages": [SimpleNamespace(content="edit code")]}
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                prompt_llm_code(state, workspace="/tmp/no-such-agentai-workspace")


if __name__ == "__main__":
    unittest.main()
