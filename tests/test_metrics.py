import math
import unittest
from pathlib import Path

from llmlinguistics.data_loader import Document
from llmlinguistics.metrics import METRICS
from llmlinguistics.metrics.counts import type_count, word_count
from llmlinguistics.metrics.distinct_n import distinct_n
from llmlinguistics.metrics.entropy import normalized_shannon_entropy, shannon_entropy
from llmlinguistics.metrics.guiraud import guiraud_index
from llmlinguistics.metrics.hapax import hapax_ratio
from llmlinguistics.metrics.message_stats import message_statistics, summarize
from llmlinguistics.metrics.mtld import mtld
from llmlinguistics.metrics.zipf import zipf_slope, zipf_table
from llmlinguistics.processed_document import ProcessedDocument


def make_document(messages: list[list[list[str]]]) -> ProcessedDocument:
    """Build a processed document from messages -> sentences -> tokens.

    Sentence text is the tokens joined by spaces, and message text is the sentences joined by spaces.
    """
    sentences = [[" ".join(sentence) for sentence in message] for message in messages]
    cleaned_messages = [" ".join(message) for message in sentences]
    tokens = [[token for sentence in message for token in sentence] for message in messages]
    return ProcessedDocument(
        document=Document(Path("doc.txt"), cleaned_messages),
        cleaned_messages=cleaned_messages,
        tokens=tokens,
        tokens_per_message=[len(t) for t in tokens],
        token_lengths=[len(w) for t in tokens for w in t],
        letter_count=sum(len(w) for t in tokens for w in t),
        token_count=sum(len(t) for t in tokens),
        type_count=len({w for t in tokens for w in t}),
        sentences=sentences,
        sentence_tokens=messages,
    )


class CountTests(unittest.TestCase):
    def test_word_count(self) -> None:
        self.assertEqual(word_count(["a", "b", "a"]), 3)
        self.assertEqual(word_count([]), 0)

    def test_type_count(self) -> None:
        self.assertEqual(type_count(["a", "b", "a"]), 2)
        self.assertEqual(type_count([]), 0)


class DistinctNTests(unittest.TestCase):
    def test_distinct_1_is_type_token_ratio(self) -> None:
        self.assertEqual(distinct_n([["a", "b", "a", "c"]], 1), 0.75)

    def test_distinct_2(self) -> None:
        # Bigrams: (a b), (b a), (a b) -> 2 distinct out of 3.
        self.assertAlmostEqual(distinct_n([["a", "b", "a", "b"]], 2), 2 / 3)

    def test_distinct_3(self) -> None:
        # Trigrams: (a b c), (b c a), (c a b), (a b c) -> 3 distinct out of 4.
        self.assertEqual(distinct_n([["a", "b", "c", "a", "b", "c"]], 3), 0.75)

    def test_ngrams_do_not_cross_segment_boundaries(self) -> None:
        # Joined, these would contain the bigram (b b); kept apart, only (a b) and (b c) exist.
        self.assertEqual(distinct_n([["a", "b"], ["b", "c"]], 2), 1.0)

    def test_segments_shorter_than_n_contribute_nothing(self) -> None:
        self.assertEqual(distinct_n([["a"], ["a", "b"]], 2), 1.0)

    def test_no_ngrams_is_nan(self) -> None:
        self.assertTrue(math.isnan(distinct_n([["a"]], 2)))
        self.assertTrue(math.isnan(distinct_n([], 1)))

    def test_rejects_non_positive_n(self) -> None:
        with self.assertRaises(ValueError):
            distinct_n([["a"]], 0)


class GuiraudIndexTests(unittest.TestCase):
    def test_types_over_square_root_of_tokens(self) -> None:
        self.assertEqual(guiraud_index(["a", "b", "a", "b"]), 1.0)
        self.assertAlmostEqual(guiraud_index(["a", "b", "c"]), 3 / math.sqrt(3))

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(guiraud_index([])))


class MtldTests(unittest.TestCase):
    def test_repetitive_text_has_short_factors(self) -> None:
        # Each direction: TTR drops to 0.5 every second token, giving 2 full factors over 4 tokens.
        self.assertEqual(mtld(["a", "a", "a", "a"]), 2.0)

    def test_averages_forward_and_backward_passes(self) -> None:
        # Forward  a b a | c : TTR hits 2/3 at the third token -> 1 factor; "c" leaves TTR 1.0,
        #   which adds a partial factor of 0 -> 4 / 1 = 4.
        # Backward c a b a  : TTR ends at 3/4, never reaching 0.72 -> partial factor (1 - 0.75) / (1 - 0.72),
        #   giving 4 / (0.25 / 0.28) = 4.48.
        self.assertAlmostEqual(mtld(["a", "b", "a", "c"]), (4 + 4.48) / 2)

    def test_custom_threshold(self) -> None:
        # With threshold 0.5, "a b a" never drops to 0.5: TTR ends at 2/3 in both directions.
        expected = 3 / ((1 - 2 / 3) / (1 - 0.5))
        self.assertAlmostEqual(mtld(["a", "b", "a"], threshold=0.5), expected)

    def test_all_unique_tokens_is_nan(self) -> None:
        self.assertTrue(math.isnan(mtld(["a", "b", "c"])))

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(mtld([])))


class ShannonEntropyTests(unittest.TestCase):
    def test_uniform_distribution(self) -> None:
        self.assertEqual(shannon_entropy(["a", "b"]), 1.0)
        self.assertEqual(shannon_entropy(["a", "b", "c", "d", "a", "b", "c", "d"]), 2.0)

    def test_skewed_distribution(self) -> None:
        # p = (3/4, 1/4)
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(shannon_entropy(["a", "a", "a", "b"]), expected)

    def test_single_type_has_zero_entropy(self) -> None:
        self.assertEqual(str(shannon_entropy(["a", "a", "a"])), "0.0")  # not "-0.0"

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(shannon_entropy([])))


class NormalizedShannonEntropyTests(unittest.TestCase):
    def test_uniform_distribution_is_one(self) -> None:
        self.assertEqual(normalized_shannon_entropy(["a", "b", "c", "d"]), 1.0)

    def test_divides_by_maximum_entropy(self) -> None:
        tokens = ["a", "a", "a", "b"]
        self.assertAlmostEqual(normalized_shannon_entropy(tokens), shannon_entropy(tokens) / 1.0)

    def test_fewer_than_two_types_is_nan(self) -> None:
        self.assertTrue(math.isnan(normalized_shannon_entropy(["a", "a"])))
        self.assertTrue(math.isnan(normalized_shannon_entropy([])))


class HapaxRatioTests(unittest.TestCase):
    def test_types_occurring_once_over_tokens(self) -> None:
        # "a" and "c" occur once, out of 4 tokens.
        self.assertEqual(hapax_ratio(["a", "b", "b", "c"]), 0.5)

    def test_no_hapaxes(self) -> None:
        self.assertEqual(hapax_ratio(["a", "a"]), 0.0)

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(hapax_ratio([])))


class ZipfSlopeTests(unittest.TestCase):
    def test_perfect_zipf_distribution_has_slope_minus_one(self) -> None:
        # Frequencies 12, 6, 4, 3 are exactly 12 / rank.
        tokens = ["a"] * 12 + ["b"] * 6 + ["c"] * 4 + ["d"] * 3
        self.assertAlmostEqual(zipf_slope(tokens), -1.0)

    def test_steeper_distribution(self) -> None:
        # Frequencies 36, 9, 4 are exactly 36 / rank^2.
        tokens = ["a"] * 36 + ["b"] * 9 + ["c"] * 4
        self.assertAlmostEqual(zipf_slope(tokens), -2.0)

    def test_flat_distribution_has_slope_zero(self) -> None:
        self.assertAlmostEqual(zipf_slope(["a", "b", "c"]), 0.0)

    def test_fewer_than_two_types_is_nan(self) -> None:
        self.assertTrue(math.isnan(zipf_slope(["a", "a"])))
        self.assertTrue(math.isnan(zipf_slope([])))


class ZipfTableTests(unittest.TestCase):
    def test_words_ranked_by_frequency(self) -> None:
        self.assertEqual(
            zipf_table(["b", "a", "b", "c", "b", "a"]),
            [
                {"rank": 1, "word": "b", "count": 3, "frequency": 0.5},
                {"rank": 2, "word": "a", "count": 2, "frequency": 2 / 6},
                {"rank": 3, "word": "c", "count": 1, "frequency": 1 / 6},
            ],
        )

    def test_ties_are_ordered_alphabetically(self) -> None:
        self.assertEqual([row["word"] for row in zipf_table(["c", "a", "b"])], ["a", "b", "c"])

    def test_empty(self) -> None:
        self.assertEqual(zipf_table([]), [])


class SummarizeTests(unittest.TestCase):
    def test_summary_statistics(self) -> None:
        self.assertEqual(
            summarize([1, 2, 3, 6]),
            {"count": 4, "mean": 3.0, "median": 2.5, "std": math.sqrt(3.5), "min": 1, "max": 6},
        )

    def test_empty_values(self) -> None:
        summary = summarize([])
        self.assertEqual(summary["count"], 0)
        for key in ("mean", "median", "std", "min", "max"):
            self.assertTrue(math.isnan(summary[key]), key)


class MessageStatisticsTests(unittest.TestCase):
    def test_statistics_across_documents(self) -> None:
        documents = [
            make_document([[["hi", "there"], ["ok"]]]),  # "hi there ok": 2 sentences
            make_document([[["hello"]]]),  # "hello": 1 sentence
        ]
        stats = message_statistics(documents)

        self.assertEqual(stats["words_per_sentence"], summarize([2, 1, 1]))
        self.assertEqual(stats["characters_per_sentence"], summarize([8, 2, 5]))
        self.assertEqual(stats["words_per_message"], summarize([3, 1]))
        self.assertEqual(stats["characters_per_message"], summarize([11, 5]))
        self.assertEqual(stats["sentences_per_message"], summarize([2, 1]))


class RegisteredMetricsTests(unittest.TestCase):
    def test_every_metric_runs_on_a_dataset(self) -> None:
        documents = [
            make_document([[["the", "cat", "sat"], ["the", "cat", "ran"]]]),
            make_document([[["a", "dog", "sat"]], [["the", "dog"]]]),
        ]
        results = {name: metric(documents) for name, metric in METRICS.items()}

        self.assertEqual(
            set(results),
            {
                "word_count",
                "type_count",
                "distinct_1",
                "distinct_2",
                "distinct_3",
                "guiraud_index",
                "mtld",
                "normalized_shannon_entropy",
                "hapax_ratio",
                "zipf_slope",
                "message_statistics",
            },
        )
        # Tokens are pooled across all documents in the dataset.
        self.assertEqual(results["word_count"], 11)
        self.assertEqual(results["type_count"], 6)  # the, cat, sat, ran, a, dog
        self.assertAlmostEqual(results["hapax_ratio"], 2 / 11)  # ran, a
        self.assertAlmostEqual(results["distinct_1"], 6 / 11)
        # Bigrams stay within messages: "the cat sat the cat ran" | "a dog sat" | "the dog".
        self.assertAlmostEqual(results["distinct_2"], 7 / 8)


if __name__ == "__main__":
    unittest.main()
