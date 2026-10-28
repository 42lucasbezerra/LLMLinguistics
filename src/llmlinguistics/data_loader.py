from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """Raw data loaded from one file: the text of each message, unprocessed."""

    source: Path
    messages: list[str]


def dataset_paths(paths: Sequence[Path]) -> list[tuple[str, Path]]:
    """Expand each folder that holds only subfolders into those subfolders, one dataset each.

    Returns (name, path) pairs. So a folder of runs (runs/model_a/, runs/model_b/, ...) gives one
    dataset per run, named "runs/model_a", "runs/model_b", ..., while a folder with files directly
    in it, or a single file, stays one dataset named after its file or folder name (without
    extension). Hidden entries such as .DS_Store are ignored when deciding.
    """
    datasets: list[tuple[str, Path]] = []
    for path in paths:
        children = [child for child in path.iterdir() if not child.name.startswith(".")] if path.is_dir() else []
        if children and all(child.is_dir() for child in children):
            datasets.extend((f"{path.resolve().name}/{child.name}", child) for child in sorted(children))
        else:
            datasets.append((path.stem, path))
    return datasets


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
