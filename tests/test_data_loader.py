import tempfile
import unittest
from pathlib import Path

from llmlinguistics.data_loader import Document, dataset_paths, load_documents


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


class DatasetPathsTests(unittest.TestCase):
    def test_folder_of_only_subfolders_gives_one_dataset_per_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("model_b", "model_a"):
                (root / "runs" / name).mkdir(parents=True)
                (root / "runs" / name / "1.txt").write_text("text", encoding="utf-8")
            (root / "runs" / ".DS_Store").write_text("", encoding="utf-8")

            self.assertEqual(
                dataset_paths([root / "runs"]),
                [("runs/model_a", root / "runs" / "model_a"), ("runs/model_b", root / "runs" / "model_b")],
            )

    def test_folders_with_files_and_single_files_stay_one_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mixed" / "nested").mkdir(parents=True)
            (root / "mixed" / "a.txt").write_text("alpha", encoding="utf-8")
            (root / "single.txt").write_text("beta", encoding="utf-8")

            self.assertEqual(
                dataset_paths([root / "mixed", root / "single.txt"]),
                [("mixed", root / "mixed"), ("single", root / "single.txt")],
            )


if __name__ == "__main__":
    unittest.main()
