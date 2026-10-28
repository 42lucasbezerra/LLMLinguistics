"""Shannon entropy of the unigram (word) distribution, in bits.

H = -sum(p(w) * log2 p(w)) over every word type w, where p(w) is its relative frequency. It is
the average surprise of a word drawn from the text: how many yes/no questions it would take, on
average, to guess the next word knowing only the word frequencies. 0 means a single word
repeated. The maximum, log2(types), is reached when all words are equally frequent. Higher
values mean the probability mass is spread over more words rather than concentrated on a few
favourites.

Normalized entropy divides by that maximum, H / log2(types), giving 0 to 1: how evenly usage is
spread over the vocabulary the text actually has, independent of how big that vocabulary is.
"""

import math
from collections import Counter
from collections.abc import Sequence


def shannon_entropy(tokens: Sequence[str]) -> float:
    """Entropy in bits of the token frequency distribution; NaN if empty."""
    if not tokens:
        return math.nan
    total = len(tokens)
    return sum((count / total) * math.log2(total / count) for count in Counter(tokens).values())


def normalized_shannon_entropy(tokens: Sequence[str]) -> float:
    """Entropy divided by its maximum, log2(types); NaN if there are fewer than two types."""
    types = len(set(tokens))
    if types < 2:
        return math.nan
    return shannon_entropy(tokens) / math.log2(types)
