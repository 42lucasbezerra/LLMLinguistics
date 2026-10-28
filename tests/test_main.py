import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llmlinguistics.__main__ import main
from test_metrics import make_document


class ZipfTableOutputTests(unittest.TestCase):
    def test_writes_one_zipf_csv_per_dataset(self) -> None:
        datasets = {
            "model_a": [make_document([[["the", "cat", "the"]]])],
            "model_b": [make_document([[["a", "dog"]]])],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in datasets:
                (root / name).mkdir()
            out_dir = root / "zipf"

            with (
                patch("llmlinguistics.__main__.load_documents", lambda paths: paths[0].name),
                patch("llmlinguistics.__main__.process_documents", lambda name: datasets[name]),
                patch("llmlinguistics.__main__.calculate_metrics", lambda documents: {}),
                patch("builtins.print"),
            ):
                main([str(root / "model_a"), str(root / "model_b"), "--zipf-dir", str(out_dir)])

            with open(out_dir / "model_a.csv", newline="", encoding="utf-8") as f:
                self.assertEqual(
                    list(csv.reader(f)),
                    [
                        ["rank", "word", "count", "frequency"],
                        ["1", "the", "2", str(2 / 3)],
                        ["2", "cat", "1", str(1 / 3)],
                    ],
                )
            self.assertTrue((out_dir / "model_b.csv").exists())


if __name__ == "__main__":
    unittest.main()
