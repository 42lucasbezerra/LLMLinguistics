import tempfile
import unittest
from pathlib import Path

from llmlinguistics.data_loader import Document, load_documents


class LoadDocumentsTests(unittest.TestCase):
    def test_expands_folders_and_reads_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            (root / "nested" / "b.txt").write_text("beta", encoding="utf-8")

            self.assertEqual(
                load_documents([root]),
                [
                    Document(root / "a.txt", ["alpha"]),
                    Document(root / "nested" / "b.txt", ["beta"]),
                ],
            )


if __name__ == "__main__":
    unittest.main()
