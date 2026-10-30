import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llmlinguistics.preprocessing import Sentence
from llmlinguistics.processed_document import process_document, process_documents
from llmlinguistics.data_loader import Document
from test_metrics import make_document


class ProcessDocumentTests(unittest.TestCase):
    def test_feeds_each_step_into_the_next(self) -> None:
        fake_steps = SimpleNamespace(
            preclean=lambda messages: [m.strip() for m in messages],
            segment=lambda messages: [
                [Sentence(s, s.split()) for s in m.split(". ")] for m in messages
            ],
            to_words=lambda segmented: [
                [Sentence(s.text, [t.lower() for t in s.tokens]) for s in m] for m in segmented
            ],
            count_tokens_per_message=lambda tokens: [len(t) for t in tokens],
            token_lengths=lambda tokens: [len(w) for t in tokens for w in t],
            count_letters=lambda tokens: sum(len(w) for t in tokens for w in t),
            count_tokens=lambda tokens: sum(len(t) for t in tokens),
            count_types=lambda tokens: len({w for t in tokens for w in t}),
        )
        document = Document(Path("doc.txt"), [" The cat. It sat ", "the dog"])

        with patch("llmlinguistics.processed_document.preprocessing", fake_steps):
            processed = process_document(document)

        self.assertEqual(processed.cleaned_messages, ["The cat. It sat", "the dog"])
        self.assertEqual(processed.sentences, [["The cat", "It sat"], ["the dog"]])
        self.assertEqual(
            processed.sentence_tokens, [[["the", "cat"], ["it", "sat"]], [["the", "dog"]]]
        )
        self.assertEqual(processed.tokens, [["the", "cat", "it", "sat"], ["the", "dog"]])
        self.assertEqual(processed.tokens_per_message, [4, 2])
        self.assertEqual(processed.token_lengths, [3, 3, 2, 3, 3, 3])
        self.assertEqual(processed.letter_count, 17)
        self.assertEqual(processed.token_count, 6)
        self.assertEqual(processed.type_count, 5)


class ProcessDocumentsTests(unittest.TestCase):
    def test_logs_progress_about_every_tenth_of_the_way(self) -> None:
        documents = [Document(Path(f"{i}.txt"), []) for i in range(20)]
        with (
            patch("llmlinguistics.processed_document.process_document", lambda document: document),
            self.assertLogs("llmlinguistics.processed_document", "INFO") as logs,
        ):
            self.assertEqual(process_documents(documents), documents)

        self.assertEqual(len(logs.output), 10)
        self.assertIn("2/20", logs.output[0])
        self.assertIn("20/20", logs.output[-1])


class MaxTokensTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            make_document([[["a", "b"], ["c", "d"]], [["e"]]]),
            make_document([[["f", "g"]]]),
        ]
        self.processed = []

        def fake_process_document(document):
            self.processed.append(document)
            return document

        patcher = patch("llmlinguistics.processed_document.process_document", fake_process_document)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_leaves_a_dataset_within_the_limit_unchanged(self) -> None:
        self.assertEqual(process_documents(self.documents, 8), self.documents)
        self.assertEqual(process_documents(self.documents, 100), self.documents)

    def test_stops_processing_once_the_limit_is_reached(self) -> None:
        process_documents(self.documents, 5)

        self.assertEqual(self.processed, self.documents[:1])

    def test_cuts_mid_sentence_and_updates_derived_values(self) -> None:
        [document] = process_documents(self.documents, 3)

        self.assertEqual(document.tokens, [["a", "b", "c"]])
        self.assertEqual(document.sentence_tokens, [[["a", "b"], ["c"]]])
        self.assertEqual(document.sentences, [["a b", "c d"]])
        self.assertEqual(document.cleaned_messages, ["a b c d"])
        self.assertEqual(document.tokens_per_message, [3])
        self.assertEqual(document.token_count, 3)
        self.assertEqual(document.type_count, 3)
        self.assertEqual(document.letter_count, 3)

    def test_stops_at_a_message_boundary_without_an_empty_message(self) -> None:
        [document] = process_documents(self.documents, 4)

        self.assertEqual(document.tokens, [["a", "b", "c", "d"]])

    def test_limit_carries_across_documents(self) -> None:
        documents = process_documents(self.documents, 6)

        self.assertEqual([d.tokens for d in documents], [[["a", "b", "c", "d"], ["e"]], [["f"]]])


if __name__ == "__main__":
    unittest.main()
