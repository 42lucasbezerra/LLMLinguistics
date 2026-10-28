import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llmlinguistics.processed_document import process_document
from llmlinguistics.data_loader import Document


class ProcessDocumentTests(unittest.TestCase):
    def test_feeds_cleaned_tokens_into_each_step(self) -> None:
        fake_steps = SimpleNamespace(
            preclean=lambda messages: [m.lower() for m in messages],
            tokenize=lambda messages: [m.split() for m in messages],
            count_tokens_per_message=lambda tokens: [len(t) for t in tokens],
            token_lengths=lambda tokens: [len(w) for t in tokens for w in t],
            count_letters=lambda tokens: sum(len(w) for t in tokens for w in t),
            count_tokens=lambda tokens: sum(len(t) for t in tokens),
            count_types=lambda tokens: len({w for t in tokens for w in t}),
        )
        document = Document(Path("doc.txt"), ["The cat", "the dog"])

        with patch("llmlinguistics.processed_document.preprocessing", fake_steps):
            processed = process_document(document)

        self.assertEqual(processed.cleaned_messages, ["the cat", "the dog"])
        self.assertEqual(processed.tokens, [["the", "cat"], ["the", "dog"]])
        self.assertEqual(processed.tokens_per_message, [2, 2])
        self.assertEqual(processed.token_lengths, [3, 3, 3, 3])
        self.assertEqual(processed.letter_count, 12)
        self.assertEqual(processed.token_count, 4)
        self.assertEqual(processed.type_count, 3)


if __name__ == "__main__":
    unittest.main()
