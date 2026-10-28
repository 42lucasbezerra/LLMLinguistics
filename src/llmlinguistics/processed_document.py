from dataclasses import dataclass

from . import preprocessing
from .data_loader import Document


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
    tokens = preprocessing.tokenize(cleaned_messages)
    sentences = preprocessing.sentencize(cleaned_messages)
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
        sentence_tokens=preprocessing.tokenize_sentences(sentences),
    )


def process_documents(documents: list[Document]) -> list[ProcessedDocument]:
    return [process_document(document) for document in documents]
