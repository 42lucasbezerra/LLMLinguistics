import unittest
from pathlib import Path
from unittest.mock import patch

from llmlinguistics.processed_document import ProcessedDocument
from llmlinguistics.data_loader import Document
from llmlinguistics.metric_calculator import calculate_metrics


def make_processed_document(name: str) -> ProcessedDocument:
    return ProcessedDocument(
        document=Document(Path(name), [name]),
        cleaned_messages=[name],
        tokens=[[name]],
        tokens_per_message=[1],
        token_lengths=[len(name)],
        letter_count=len(name),
        token_count=1,
        type_count=1,
        sentences=[[name]],
        sentence_tokens=[[[name]]],
    )


class CalculateMetricsTests(unittest.TestCase):
    def test_empty_registry_returns_empty_results(self) -> None:
        with patch("llmlinguistics.metric_calculator.METRICS", {}):
            self.assertEqual(calculate_metrics([make_processed_document("a")]), {})

    def test_runs_registered_metrics(self) -> None:
        metric = lambda input_data: len(input_data)
        processed_documents = [make_processed_document("one"), make_processed_document("two")]
        with patch("llmlinguistics.metric_calculator.METRICS", {"sample": metric}):
            self.assertEqual(calculate_metrics(processed_documents), {"sample": 2})


if __name__ == "__main__":
    unittest.main()
