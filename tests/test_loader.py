import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agentai.loader import load_and_chunk_file


class LoaderTests(unittest.TestCase):
    def test_loads_and_chunks_text_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text(
                "First paragraph about remote work. " * 5
                + "\n\nSecond paragraph about annual leave. " * 5,
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                chunks = load_and_chunk_file(
                    str(path), chunk_size=60, chunk_overlap=10
                )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.metadata["source"], "notes.txt")
            self.assertIn("start_index", chunk.metadata)
            self.assertLessEqual(len(chunk.page_content), 60)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_and_chunk_file("/tmp/does-not-exist-agentai.txt")


if __name__ == "__main__":
    unittest.main()
