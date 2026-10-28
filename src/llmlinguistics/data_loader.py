from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """Raw data loaded from one file: the text of each message, unprocessed."""

    source: Path
    messages: list[str]


def iter_files(paths: Sequence[Path]) -> Iterator[Path]:
    """Yield every file in the given paths, expanding folders recursively."""
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.is_file())
        else:
            yield path


def load_documents(paths: Sequence[Path]) -> list[Document]:
    """Load every input file as a document.

    Placeholder: treats each file as a single plain UTF-8 message. Extend with
    format-specific parsing (CSV, JSONL, ...) that splits files into messages.
    """
    return [Document(path, [path.read_text(encoding="utf-8")]) for path in iter_files(paths)]
