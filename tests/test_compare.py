import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from llmlinguistics.compare import (
    axis_label,
    axis_values,
    find_metric_files,
    flatten,
    group_metrics,
    main,
    run_names,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DISTRIBUTION = {"count": 3, "mean": 2.0, "median": 2.0, "std": 1.0, "min": 1, "max": 3}


class CompareTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_run(self, relative: str, metrics: dict[str, object]) -> Path:
        path = self.root / relative / "metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metrics), encoding="utf-8")
        return path

    def test_finds_metrics_in_subfolders_and_skips_folders_without_them(self) -> None:
        a = self.write_run("outputs/a", {"word_count": 1})
        b = self.write_run("outputs/nested/b", {"word_count": 2})
        (self.root / "outputs" / "unfinished").mkdir()

        self.assertEqual(find_metric_files([self.root / "outputs"]), [a.resolve(), b.resolve()])

    def test_names_runs_by_folder_relative_to_their_shared_folder(self) -> None:
        files = [
            self.root / "outputs" / "a" / "metrics.json",
            self.root / "outputs" / "brown" / "claude" / "metrics.json",
        ]
        self.assertEqual(run_names(files), ["a", "brown/claude"])
        self.assertEqual(run_names(files[:1]), ["a"])

    def test_flattens_nested_metrics_and_keeps_distributions_whole(self) -> None:
        results = {"mtld": 9.5, "skip": "text", "message_statistics": {"words_per_message": DISTRIBUTION}}

        self.assertEqual(
            flatten(results),
            {"mtld": 9.5, "message_statistics.words_per_message": DISTRIBUTION},
        )

    def test_groups_known_metrics_and_puts_unknown_ones_last(self) -> None:
        runs = {"a": {"new_metric": 1, "mtld": 2.0}, "b": {"word_count": 3}}

        self.assertEqual(
            group_metrics(runs),
            {"Size and vocabulary richness": ["word_count", "mtld"], "Other metrics": ["new_metric"]},
        )

    def test_plots_distributions_by_their_mean(self) -> None:
        runs = {"a": {"mtld": 2.0, "message_statistics.words_per_message": DISTRIBUTION}}

        self.assertEqual(
            axis_values(runs),
            {"mtld": {"a": 2.0}, "message_statistics.words_per_message": {"a": 2.0}},
        )
        self.assertEqual(
            axis_label("message_statistics.words_per_message", DISTRIBUTION),
            "words per\nmessage\n(average)",
        )

    def test_writes_plots_and_table_in_natural_run_order(self) -> None:
        for name, count in {"run__10": 10, "run__2": 2}.items():
            self.write_run(f"outputs/{name}", {
                "word_count": count,
                "zipf_slope": float("nan"),
                "message_statistics": {"words_per_sentence": DISTRIBUTION},
            })
        out_dir = self.root / "comparison"

        main([str(self.root / "outputs"), "--output-dir", str(out_dir)])

        for name in ("comparison", "size_and_vocabulary_richness", "zipf_slope", "sentence_length"):
            self.assertEqual((out_dir / f"{name}.png").read_bytes()[:8], PNG_SIGNATURE)
        with open(out_dir / "comparison.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["run"] for row in rows], ["run__2", "run__10"])
        self.assertEqual(rows[0]["word_count"], "2")
        self.assertEqual(rows[0]["message_statistics.words_per_sentence.median"], "2.0")

    def test_rejects_inputs_without_metrics(self) -> None:
        (self.root / "empty").mkdir()

        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            main([str(self.root / "empty")])
        self.assertIn("no metrics.json found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
