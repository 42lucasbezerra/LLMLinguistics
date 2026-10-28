from functools import partial

from .base import Metric, over_messages, over_tokens
from .counts import type_count, word_count
from .distinct_n import distinct_n
from .entropy import normalized_shannon_entropy
from .guiraud import guiraud_index
from .hapax import hapax_ratio
from .message_stats import message_statistics
from .mtld import mtld
from .zipf import zipf_slope

# Every metric is dataset-level: a dataset (e.g. all output from one model) is treated as one text,
# pooling the tokens of all its documents, so datasets can be compared directly.
METRICS: dict[str, Metric] = {
    "word_count": over_tokens(word_count),
    "type_count": over_tokens(type_count),
    "distinct_1": over_messages(partial(distinct_n, n=1)),
    "distinct_2": over_messages(partial(distinct_n, n=2)),
    "distinct_3": over_messages(partial(distinct_n, n=3)),
    "guiraud_index": over_tokens(guiraud_index),
    "mtld": over_tokens(mtld),
    "normalized_shannon_entropy": over_tokens(normalized_shannon_entropy),
    "hapax_ratio": over_tokens(hapax_ratio),
    "zipf_slope": over_tokens(zipf_slope),
    "message_statistics": message_statistics,
}

__all__ = ["METRICS", "Metric"]
