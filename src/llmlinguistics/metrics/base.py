from collections.abc import Callable, Sequence
from typing import TypeAlias

from ..processed_document import ProcessedDocument

Metric: TypeAlias = Callable[[Sequence[ProcessedDocument]], object]
