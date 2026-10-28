"""Measure of Textual Lexical Diversity, MTLD (McCarthy & Jarvis, 2010).

The average number of consecutive tokens it takes before the running type-token ratio drops to
a threshold (0.72 by default). Read the text token by token while tracking the TTR of the
current stretch. Each time it falls to the threshold, one "factor" is complete and the count
restarts. A leftover stretch at the end counts as a partial factor, in proportion to how far its
TTR fell towards the threshold. MTLD = tokens / factors, averaged over a forward and a backward
pass.

Higher values mean the text sustains new vocabulary for longer before repeating itself. Unlike
TTR, MTLD is largely independent of text length, so it is the better choice when comparing
datasets of different sizes. It is undefined (NaN) for a text with no repetition at all, since
no factor is ever completed.
"""

import math
from collections.abc import Sequence

DEFAULT_THRESHOLD = 0.72


def mtld(tokens: Sequence[str], threshold: float = DEFAULT_THRESHOLD) -> float:
    """Mean of the forward and backward MTLD passes; NaN if empty or no token ever repeats."""
    forward = _factor_count(tokens, threshold)
    backward = _factor_count(tokens[::-1], threshold)
    if forward == 0 or backward == 0:
        return math.nan
    return (len(tokens) / forward + len(tokens) / backward) / 2


def _factor_count(tokens: Sequence[str], threshold: float) -> float:
    """Number of full factors in one pass, plus the partial factor left at the end."""
    factors = 0.0
    types: set[str] = set()
    segment_length = 0
    ttr = 1.0
    for token in tokens:
        types.add(token)
        segment_length += 1
        ttr = len(types) / segment_length
        if ttr <= threshold:
            factors += 1
            types.clear()
            segment_length = 0
            ttr = 1.0
    return factors + (1 - ttr) / (1 - threshold)
