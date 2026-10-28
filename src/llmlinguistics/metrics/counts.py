"""Raw size counts.

These are not comparable between datasets of different sizes on their own, but they are
needed to interpret every size-sensitive metric (TTR, hapax legomena, ...).
"""

from collections.abc import Sequence


def word_count(tokens: Sequence[str]) -> int:
    """Word count: the total number of tokens (running words) in the text."""
    return len(tokens)


def type_count(tokens: Sequence[str]) -> int:
    """Type count: the number of distinct tokens (vocabulary size) in the text."""
    return len(set(tokens))
