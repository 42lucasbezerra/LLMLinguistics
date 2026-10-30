import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from llmlinguistics.__main__ import main
from test_metrics import make_document

DATASETS = {
    "model_a": [make_document([[["the", "cat", "the"]]])],
    "model_b": [make_document([[["a", "dog"]]])],
}

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class OutputTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in DATASETS:
            (self.root / name).mkdir()
        for target, replacement in {
            "llmlinguistics.__main__.load_documents": lambda paths: DATASETS[paths[0].name],
            "llmlinguistics.processed_document.process_document": lambda document: document,
            "llmlinguistics.__main__.calculate_metrics": lambda documents: {"word_count": len(documents[0].tokens[0])},
        }.items():
            patcher = patch(target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_main(self, *args: str) -> None:
        with patch("builtins.print"):
            main([str(self.root / "model_a"), str(self.root / "model_b"), *args])

    def test_writes_metrics_json_into_each_dataset_folder(self) -> None:
        out_dir = self.root / "out"
        self.run_main("--output-dir", str(out_dir))

        for name, expected in {"model_a": {"word_count": 3}, "model_b": {"word_count": 2}}.items():
            with open(out_dir / name / "metrics.json", encoding="utf-8") as f:
                self.assertEqual(json.load(f), expected)

    def test_writes_zipf_csv_into_each_dataset_folder(self) -> None:
        out_dir = self.root / "out"
        self.run_main("--output-dir", str(out_dir))

        with open(out_dir / "model_a" / "zipf.csv", newline="", encoding="utf-8") as f:
            self.assertEqual(
                list(csv.reader(f)),
                [
                    ["rank", "word", "count", "frequency"],
                    ["1", "the", "2", str(2 / 3)],
                    ["2", "cat", "1", str(1 / 3)],
                ],
            )
        self.assertTrue((out_dir / "model_b" / "zipf.csv").exists())

    def test_writes_zipf_plot_into_each_dataset_folder(self) -> None:
        out_dir = self.root / "out"
        self.run_main("--output-dir", str(out_dir))

        for name in DATASETS:
            self.assertEqual((out_dir / name / "zipf.png").read_bytes()[:8], PNG_SIGNATURE)

    def test_max_tokens_limits_metrics_and_zipf_table(self) -> None:
        out_dir = self.root / "out"
        self.run_main("--output-dir", str(out_dir), "--max-tokens", "2")

        with open(out_dir / "model_a" / "metrics.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"word_count": 2})
        with open(out_dir / "model_a" / "zipf.csv", newline="", encoding="utf-8") as f:
            self.assertEqual([row[1] for row in csv.reader(f)], ["word", "cat", "the"])

    def test_rejects_max_tokens_below_one(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_main("--output-dir", str(self.root / "out"), "--max-tokens", "0")
        self.assertFalse((self.root / "out").exists())

    def test_output_dir_defaults_to_output(self) -> None:
        with patch("llmlinguistics.__main__.DEFAULT_OUTPUT_DIR", self.root / "output"):
            self.run_main()

        self.assertTrue((self.root / "output" / "model_a" / "metrics.json").exists())

    def test_folder_of_subfolders_writes_into_a_folder_named_after_it(self) -> None:
        runs = self.root / "temperature_0"
        for name in DATASETS:
            (runs / name).mkdir(parents=True)
        out_dir = self.root / "out"
        with patch("builtins.print"):
            main([str(runs), "--output-dir", str(out_dir)])

        for name in DATASETS:
            self.assertTrue((out_dir / "temperature_0" / name / "metrics.json").exists())

    def test_logs_progress_for_each_dataset(self) -> None:
        with self.assertLogs("llmlinguistics", "INFO") as logs:
            self.run_main("--output-dir", str(self.root / "out"))

        output = "\n".join(logs.output)
        self.assertIn("[1/2] model_a: 1 document", output)
        self.assertIn("[2/2] model_b: 1 document", output)
        self.assertIn("All done", output)

    def test_rejects_datasets_with_the_same_name(self) -> None:
        (self.root / "other" / "model_a").mkdir(parents=True)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(self.root / "model_a"), str(self.root / "other" / "model_a"), "--output-dir", str(self.root / "out")])
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
