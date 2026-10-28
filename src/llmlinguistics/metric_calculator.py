from collections.abc import Sequence

from .processed_document import ProcessedDocument
from .metrics import METRICS


def calculate_metrics(input_data: Sequence[ProcessedDocument]) -> dict[str, object]:
    """Run every registered metric against the supplied processed documents."""
    return {name: metric(input_data) for name, metric in METRICS.items()}
