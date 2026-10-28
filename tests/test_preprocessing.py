import unittest

from llmlinguistics import preprocessing
from llmlinguistics.preprocessing import Sentence


class PrecleanTests(unittest.TestCase):
    def test_normalizes_whitespace_but_keeps_paragraph_breaks(self) -> None:
        self.assertEqual(
            preprocessing.preclean(["  Hello\t world  \r\n\r\n\r\n\nNext   para \nsame para  "]),
            ["Hello world\n\nNext para\nsame para"],
        )

    def test_normalizes_unicode_compatibility_characters(self) -> None:
        # The "fi" ligature and the non-breaking space become their plain equivalents.
        self.assertEqual(preprocessing.preclean(["ﬁne day"]), ["fine day"])


class SegmentTests(unittest.TestCase):
    """Runs the real Stanza tokenizer (downloads the English model on first use)."""

    def test_splits_sentences_and_tokens(self) -> None:
        self.assertEqual(
            preprocessing.segment(["Hello world. It's a test.\n\nNew paragraph"]),
            [
                [
                    Sentence("Hello world.", ["Hello", "world", "."]),
                    Sentence("It's a test.", ["It's", "a", "test", "."]),
                    Sentence("New paragraph", ["New", "paragraph"]),
                ]
            ],
        )

    def test_messages_are_segmented_separately(self) -> None:
        segmented = preprocessing.segment(["One.", "Two."])
        self.assertEqual([[s.text for s in message] for message in segmented], [["One."], ["Two."]])

    def test_empty_message_has_no_sentences(self) -> None:
        self.assertEqual(preprocessing.segment(["", "   "]), [[], []])


class ToWordsTests(unittest.TestCase):
    def test_lowercases_and_drops_punctuation_tokens(self) -> None:
        sentence = Sentence("x", ["The", "cat", ",", "e.g.", "5,000", "--", "It's", "*", "Ünïcode"])
        self.assertEqual(
            preprocessing.to_words([[sentence]]),
            [[Sentence("x", ["the", "cat", "e.g.", "5,000", "it's", "ünïcode"])]],
        )

    def test_drops_sentences_without_words(self) -> None:
        self.assertEqual(
            preprocessing.to_words([[Sentence("Hi.", ["Hi", "."]), Sentence("---", ["---"])]]),
            [[Sentence("Hi.", ["hi"])]],
        )


class CountTests(unittest.TestCase):
    tokens = [["the", "cat", "sat"], ["the", "e.g."], []]

    def test_count_tokens_per_message(self) -> None:
        self.assertEqual(preprocessing.count_tokens_per_message(self.tokens), [3, 2, 0])

    def test_token_lengths(self) -> None:
        self.assertEqual(preprocessing.token_lengths(self.tokens), [3, 3, 3, 3, 4])

    def test_count_letters_ignores_non_letters(self) -> None:
        self.assertEqual(preprocessing.count_letters(self.tokens), 3 + 3 + 3 + 3 + 2)

    def test_count_tokens(self) -> None:
        self.assertEqual(preprocessing.count_tokens(self.tokens), 5)

    def test_count_types(self) -> None:
        self.assertEqual(preprocessing.count_types(self.tokens), 4)


if __name__ == "__main__":
    unittest.main()
