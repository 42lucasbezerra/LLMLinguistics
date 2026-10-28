from collections.abc import Callable, Sequence
from typing import TypeAlias

from ..processed_document import ProcessedDocument

Metric: TypeAlias = Callable[[Sequence[ProcessedDocument]], object]


def all_tokens(documents: Sequence[ProcessedDocument]) -> list[str]:
    """Every token in the dataset, in order, pooled across documents and messages."""
    return [token for document in documents for message in document.tokens for token in message]


def all_messages(documents: Sequence[ProcessedDocument]) -> list[list[str]]:
    """The tokens of every message in the dataset, one list per message."""
    return [message for document in documents for message in document.tokens]


def over_tokens(function: Callable[[Sequence[str]], object]) -> Metric:
    """Turn a function of a token sequence into a metric over the dataset's pooled tokens."""
    return lambda documents: function(all_tokens(documents))


def over_messages(function: Callable[[Sequence[Sequence[str]]], object]) -> Metric:
    """Turn a function of per-message token lists into a metric over the dataset's messages."""
    return lambda documents: function(all_messages(documents))
