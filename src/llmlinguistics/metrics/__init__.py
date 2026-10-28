from .base import Metric

METRICS: dict[str, Metric] = {}

__all__ = ["METRICS", "Metric"]