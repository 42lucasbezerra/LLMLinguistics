import logging
from dataclasses import dataclass

from . import preprocessing
from .data_loader import Document

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedDocument:
    """A document plus every value derived from it, computed once at load time."""

    document: Document
    cleaned_messages: list[str]
    tokens: list[list[str]]
    tokens_per_message: list[int]
    token_lengths: list[int]
    letter_count: int
    token_count: int
    type_count: int
    sentences: list[list[str]]
    sentence_tokens: list[list[list[str]]]


def process_document(document: Document) -> ProcessedDocument:
    """Run every preprocessing step on a document and collect the results."""
    cleaned_messages = preprocessing.preclean(document.messages)
    segmented = preprocessing.to_words(preprocessing.segment(cleaned_messages))
    sentence_tokens = [[sentence.tokens for sentence in message] for message in segmented]
    tokens = [[token for sentence in message for token in sentence] for message in sentence_tokens]
    return ProcessedDocument(
        document=document,
        cleaned_messages=cleaned_messages,
        tokens=tokens,
        tokens_per_message=preprocessing.count_tokens_per_message(tokens),
        token_lengths=preprocessing.token_lengths(tokens),
        letter_count=preprocessing.count_letters(tokens),
        token_count=preprocessing.count_tokens(tokens),
        type_count=preprocessing.count_types(tokens),
        sentences=[[sentence.text for sentence in message] for message in segmented],
        sentence_tokens=sentence_tokens,
    )


def process_documents(documents: list[Document]) -> list[ProcessedDocument]:
    """Process every document, logging progress about every tenth of the way through."""
    step = max(1, len(documents) // 10)
    processed = []
    for done, document in enumerate(documents, start=1):
        processed.append(process_document(document))
        if done % step == 0 or done == len(documents):
            logger.info("  processed %d/%d documents (%d%%)", done, len(documents), 100 * done // len(documents))
    return processed
