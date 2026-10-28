import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llmlinguistics.preprocessing import Sentence
from llmlinguistics.processed_document import process_document, process_documents
from llmlinguistics.data_loader import Document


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


if __name__ == "__main__":
    unittest.main()
