"""Hapax ratio: the share of tokens that are hapax legomena.

Hapax legomena are word types that occur exactly once in the text. They are typically rare or
specialised words. The ratio is hapaxes / tokens, so it can be compared across datasets of
different sizes, although like TTR it still drifts down as text grows. A high ratio means a
wide, long-tailed vocabulary. A low one means the text keeps returning to the same words.
"""

import math
from collections import Counter
from collections.abc import Sequence


def hapax_ratio(tokens: Sequence[str]) -> float:
    """Number of types with a frequency of exactly 1, divided by the number of tokens; NaN if empty."""
    if not tokens:
        return math.nan
    return sum(1 for count in Counter(tokens).values() if count == 1) / len(tokens)
