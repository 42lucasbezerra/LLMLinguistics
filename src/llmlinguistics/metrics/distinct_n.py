"""Distinct-n (Li et al., 2016).

The share of n-grams in the text that are unique: distinct n-grams / total n-grams. It ranges
from 0 to 1, where 1 means no n-gram is ever repeated and values near 0 mean the text keeps
reusing the same phrases. Distinct-1 (unigrams) is the type-token ratio (TTR): types / tokens.
Higher n measures phrase-level rather than word-level repetition.

Like TTR, it falls as the text gets longer (common words and phrases inevitably recur), so only
compare datasets of similar size.
"""

import math
from collections.abc import Sequence


def distinct_n(segments: Sequence[Sequence[str]], n: int) -> float:
    """Distinct n-grams / total n-grams across all segments, or NaN if there are no n-grams.

    N-grams are taken within each segment (e.g. message) and never span two segments, so
    unrelated texts placed side by side don't produce spurious n-grams.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    ngrams = [
        tuple(segment[i : i + n]) for segment in segments for i in range(len(segment) - n + 1)
    ]
    if not ngrams:
        return math.nan
    return len(set(ngrams)) / len(ngrams)
