"""Preprocessing steps run once per document when it is processed.

Each step is a placeholder to be implemented; see processed_document.process_document for the order.
"""


def preclean(messages: list[str]) -> list[str]:
    """Normalize raw messages (whitespace, markup, casing, ...) before tokenizing."""
    raise NotImplementedError


def tokenize(messages: list[str]) -> list[list[str]]:
    """Split each cleaned message into words."""
    raise NotImplementedError


def sentencize(messages: list[str]) -> list[list[str]]:
    """Split each cleaned message into the text of its sentences."""
    raise NotImplementedError


def tokenize_sentences(sentences: list[list[str]]) -> list[list[list[str]]]:
    """Split each sentence of each message into words."""
    raise NotImplementedError


def count_tokens_per_message(tokens: list[list[str]]) -> list[int]:
    """Number of tokens in each message."""
    raise NotImplementedError


def token_lengths(tokens: list[list[str]]) -> list[int]:
    """Length of every token, across all messages."""
    raise NotImplementedError


def count_letters(tokens: list[list[str]]) -> int:
    """Total number of letters across all tokens."""
    raise NotImplementedError


def count_tokens(tokens: list[list[str]]) -> int:
    """Total number of tokens."""
    raise NotImplementedError


def count_types(tokens: list[list[str]]) -> int:
    """Number of distinct tokens."""
    raise NotImplementedError
