"""Preprocessing steps run once per document when it is processed.

See processed_document.process_document for the order: preclean -> segment -> to_words -> counts.
"""

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import cache

LANGUAGE = "en"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sentence:
    """One sentence: its text as written, and its tokens."""

    text: str
    tokens: list[str]


def preclean(messages: list[str]) -> list[str]:
    """Normalize Unicode (NFKC) and whitespace, keeping paragraph breaks for the sentence splitter.

    Runs of spaces and tabs become one space, and runs of blank lines become one blank line.
    Letter case is kept, because the tokenizer uses it to find sentence boundaries.
    """
    cleaned = []
    for message in messages:
        text = unicodedata.normalize("NFKC", message).replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[^\S\n]+", " ", text)
        text = re.sub(r" ?\n ?", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        cleaned.append(text.strip())
    return cleaned


@cache
def _stanza_pipeline():
    # Harmless on Windows without Developer Mode (caching still works), but noisy on first download.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import stanza

    logger.info("  loading the Stanza tokenizer (first run downloads the model)...")
    return stanza.Pipeline(
        LANGUAGE,
        processors="tokenize,mwt",  # English requires mwt alongside tokenize
        download_method=stanza.DownloadMethod.REUSE_RESOURCES,
        logging_level="WARN",
    )


def segment(messages: list[str]) -> list[list[Sentence]]:
    """Split each message into sentences and tokens with Stanza's neural tokenizer.

    Tokens are as Stanza produces them: original case, punctuation included, and contractions
    kept whole ("It's" is one token). The English model is downloaded on first use.
    """
    segmented = []
    for message in messages:
        if not message.strip():
            segmented.append([])
            continue
        document = _stanza_pipeline()(message)
        segmented.append(
            [Sentence(sentence.text, [token.text for token in sentence.tokens]) for sentence in document.sentences]
        )
    return segmented


def is_word(token: str) -> bool:
    """A token is a word if it contains at least one letter or digit, so punctuation is excluded."""
    return any(character.isalnum() for character in token)


def to_words(segmented: list[list[Sentence]]) -> list[list[Sentence]]:
    """Keep only word tokens, lowercased so "The" and "the" are the same type.

    Sentences with no words left (e.g. a line of dashes) are dropped.
    """
    result = []
    for message in segmented:
        sentences = [
            Sentence(sentence.text, [token.lower() for token in sentence.tokens if is_word(token)])
            for sentence in message
        ]
        result.append([sentence for sentence in sentences if sentence.tokens])
    return result


def count_tokens_per_message(tokens: list[list[str]]) -> list[int]:
    """Number of tokens in each message."""
    return [len(message) for message in tokens]


def token_lengths(tokens: list[list[str]]) -> list[int]:
    """Length of every token, across all messages."""
    return [len(token) for message in tokens for token in message]


def count_letters(tokens: list[list[str]]) -> int:
    """Total number of letters across all tokens."""
    return sum(character.isalpha() for message in tokens for token in message for character in token)


def count_tokens(tokens: list[list[str]]) -> int:
    """Total number of tokens."""
    return sum(len(message) for message in tokens)


def count_types(tokens: list[list[str]]) -> int:
    """Number of distinct tokens."""
    return len({token for message in tokens for token in message})
