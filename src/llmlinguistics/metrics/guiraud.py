"""Guiraud's index (Guiraud, 1954), also called root TTR.

Types / sqrt(tokens). Dividing by the square root instead of the token count makes it less
sensitive to text length than plain TTR, though not fully length-independent. Higher values
mean a richer vocabulary. It has no fixed upper bound: a text where every token is unique
scores sqrt(tokens).
"""

import math
from collections.abc import Sequence


def guiraud_index(tokens: Sequence[str]) -> float:
    """Number of types divided by the square root of the number of tokens; NaN if empty."""
    if not tokens:
        return math.nan
    return len(set(tokens)) / math.sqrt(len(tokens))
