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
    return _build(
        document,
        cleaned_messages,
        sentences=[[sentence.text for sentence in message] for message in segmented],
        sentence_tokens=[[sentence.tokens for sentence in message] for message in segmented],
    )


def _build(
    document: Document,
    cleaned_messages: list[str],
    sentences: list[list[str]],
    sentence_tokens: list[list[list[str]]],
) -> ProcessedDocument:
    """Collect the given sentences and every value derived from their tokens."""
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
        sentences=sentences,
        sentence_tokens=sentence_tokens,
    )


def truncate_document(document: ProcessedDocument, max_tokens: int) -> ProcessedDocument:
    """Keep only the document's first max_tokens tokens; a message cut short is rebuilt from its sentences."""
    if document.token_count <= max_tokens:
        return document
    cleaned_messages, sentences, sentence_tokens = [], [], []
    remaining = max_tokens
    for cleaned, texts, message in zip(document.cleaned_messages, document.sentences, document.sentence_tokens):
        if remaining == 0:
            break
        count = sum(len(sentence) for sentence in message)
        if count > remaining:
            kept = []
            for sentence in message:
                if remaining == 0:
                    break
                kept.append(sentence[:remaining])
                remaining -= len(kept[-1])
            message, texts = kept, texts[: len(kept)]
            cleaned = " ".join(texts)
        else:
            remaining -= count
        cleaned_messages.append(cleaned)
        sentences.append(texts)
        sentence_tokens.append(message)
    return _build(document.document, cleaned_messages, sentences, sentence_tokens)


def process_documents(documents: list[Document], max_tokens: int | None = None) -> list[ProcessedDocument]:
    """Process documents in order, stopping once max_tokens tokens are collected (if given).

    Logs progress about every tenth of the way through.
    """
    step = max(1, len(documents) // 10)
    processed = []
    remaining = max_tokens
    for done, document in enumerate(documents, start=1):
        result = process_document(document)
        if remaining is not None:
            result = truncate_document(result, remaining)
            remaining -= result.token_count
        processed.append(result)
        if done % step == 0 or done == len(documents):
            logger.info("  processed %d/%d documents (%d%%)", done, len(documents), 100 * done // len(documents))
        if remaining == 0:
            logger.info("  reached %d tokens after %d/%d documents", max_tokens, done, len(documents))
            break
    return processed
