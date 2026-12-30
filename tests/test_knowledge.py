import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agentai.knowledge import (
    KNOWLEDGE_BASE,
    SAMPLE_POLICY,
    build_chunks,
    build_vector_store,
    ensure_policy_file,
)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class KnowledgeTests(unittest.TestCase):
    def test_ensure_policy_file_creates_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy_file = Path(tmp) / "company_policy.txt"
            ensure_policy_file(policy_file)
            self.assertEqual(policy_file.read_text(encoding="utf-8"), SAMPLE_POLICY)

    def test_ensure_policy_file_preserves_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy_file = Path(tmp) / "company_policy.txt"
            policy_file.write_text("custom policy", encoding="utf-8")
            ensure_policy_file(policy_file)
            self.assertEqual(policy_file.read_text(encoding="utf-8"), "custom policy")

    def test_build_chunks_assigns_ids_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy_file = Path(tmp) / "company_policy.txt"
            with redirect_stdout(io.StringIO()):
                chunks = build_chunks(policy_file)
            self.assertTrue(policy_file.exists())
        self.assertEqual(
            [chunk.metadata["chunk_id"] for chunk in chunks],
            list(range(len(chunks))),
        )
        sources = {chunk.metadata["source"] for chunk in chunks}
        self.assertIn("personal_profile", sources)
        self.assertIn("company_policy.txt", sources)
        self.assertTrue(
            any(content in chunk.page_content for chunk in chunks for content in KNOWLEDGE_BASE)
        )

    def test_build_vector_store_uses_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy_file = Path(tmp) / "company_policy.txt"
            with redirect_stdout(io.StringIO()):
                store = build_vector_store(FakeEmbeddings(), policy_file)
            results = store.similarity_search("policy", k=2)

        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
