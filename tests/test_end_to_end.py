import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llmlinguistics.__main__ import main

TEXT = """Here is a short text. It has three sentences, and the text repeats a word.

A new paragraph starts here!"""


class EndToEndTests(unittest.TestCase):
    """Runs the real pipeline, Stanza included, from a dataset folder to the output files."""

    def test_dataset_folder_to_output_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_a").mkdir()
            (root / "model_a" / "1.txt").write_text(TEXT, encoding="utf-8")

            with patch("builtins.print"):
                main([str(root / "model_a"), "--output-dir", str(root / "out")])

            with open(root / "out" / "model_a" / "metrics.json", encoding="utf-8") as f:
                metrics = json.load(f)
            with open(root / "out" / "model_a" / "zipf.csv", newline="", encoding="utf-8") as f:
                zipf_rows = list(csv.DictReader(f))
            self.assertTrue((root / "out" / "model_a" / "zipf.png").exists())

        self.assertEqual(metrics["word_count"], 20)  # 5 + 10 + 5, punctuation excluded
        self.assertEqual(metrics["message_statistics"]["sentences_per_message"]["mean"], 3)
        self.assertEqual(metrics["message_statistics"]["words_per_sentence"]["max"], 10)
        self.assertEqual(zipf_rows[0]["word"], "a")  # "a" appears 3 times: the most frequent word
        self.assertEqual(zipf_rows[0]["count"], "3")


if __name__ == "__main__":
    unittest.main()
