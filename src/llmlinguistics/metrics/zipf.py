"""Zipf's law: the text's rank-frequency distribution and its slope.

Zipf's law says a word's frequency is roughly proportional to 1 / rank^s, where rank 1 is the
most frequent word. On a log-log plot of frequency against rank this is a straight line with
slope -s.

- zipf_table lists every word from most to least frequent, with its count and normalized
  frequency (count / total tokens). These are the points of the Zipf plot.
- zipf_slope is the least-squares slope of log(frequency) on log(rank) over those points.
  Natural language typically sits near -1. A steeper (more negative) slope means usage is
  concentrated on a few very frequent words. A flatter slope (closer to 0) means frequencies
  are spread more evenly across the vocabulary.
"""

import math
from collections import Counter
from collections.abc import Sequence


def zipf_table(tokens: Sequence[str]) -> list[dict[str, object]]:
    """One row per word type: rank, word, count and frequency, most frequent first.

    Words with equal counts are ordered alphabetically so the table is deterministic.
    """
    total = len(tokens)
    ranked = sorted(Counter(tokens).items(), key=lambda item: (-item[1], item[0]))
    return [
        {"rank": rank, "word": word, "count": count, "frequency": count / total}
        for rank, (word, count) in enumerate(ranked, start=1)
    ]


def zipf_slope(tokens: Sequence[str]) -> float:
    """Least-squares slope of log(frequency) vs log(rank); NaN with fewer than two types."""
    table = zipf_table(tokens)
    if len(table) < 2:
        return math.nan
    xs = [math.log(row["rank"]) for row in table]
    ys = [math.log(row["count"]) for row in table]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance = sum((x - mean_x) ** 2 for x in xs)
    return covariance / variance
