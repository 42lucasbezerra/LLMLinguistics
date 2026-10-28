"""Message-level length statistics.

Describes how long messages and their sentences are, as distributions over the dataset:

- words_per_sentence: tokens in each sentence (sentence length).
- characters_per_sentence: characters in each sentence's text, spaces and punctuation included.
- words_per_message: tokens in each message.
- characters_per_message: characters in each cleaned message.
- sentences_per_message: sentences in each message.

Each is summarised by count, mean, median, std (population standard deviation), min and max.
For example, a high mean with a low std means uniformly long sentences, while a high max shows
occasional run-ons.
"""

import math
import statistics
from collections.abc import Sequence

from ..processed_document import ProcessedDocument


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Count, mean, median, population standard deviation, min and max (NaN when empty)."""
    if not values:
        return {"count": 0, "mean": math.nan, "median": math.nan, "std": math.nan, "min": math.nan, "max": math.nan}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def message_statistics(documents: Sequence[ProcessedDocument]) -> dict[str, dict[str, float]]:
    """Summaries of sentence and message lengths across every message in the dataset."""
    messages = [message for document in documents for message in document.cleaned_messages]
    sentences = [message for document in documents for message in document.sentences]
    sentence_tokens = [message for document in documents for message in document.sentence_tokens]
    words_per_message = [count for document in documents for count in document.tokens_per_message]
    return {
        "words_per_sentence": summarize([len(s) for message in sentence_tokens for s in message]),
        "characters_per_sentence": summarize([len(s) for message in sentences for s in message]),
        "words_per_message": summarize(words_per_message),
        "characters_per_message": summarize([len(message) for message in messages]),
        "sentences_per_message": summarize([len(message) for message in sentences]),
    }
