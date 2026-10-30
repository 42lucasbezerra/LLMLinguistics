import argparse
import csv
import json
import logging
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .processed_document import process_documents
from .data_loader import dataset_paths, load_documents
from .metric_calculator import calculate_metrics
from .metrics.base import all_tokens
from .metrics.zipf import zipf_slope, zipf_table
from .plotting import plot_zipf

DEFAULT_OUTPUT_DIR = Path("outputs")
# The smallest temperature_0 dataset (brown_chat_gpt-4-turbo), so every model there is compared at the same size.
DEFAULT_MAX_TOKENS = 300000

logger = logging.getLogger("llmlinguistics")


def write_zipf_table(rows: list[dict[str, object]], path: Path) -> None:
    """Write a Zipf table (see metrics.zipf.zipf_table) as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "word", "count", "frequency"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calculate linguistic metrics for dataset files or folders."
    )
    parser.add_argument(
        "inputs",
        metavar="PATH",
        nargs="+",
        type=Path,
        help=(
            "One or more dataset files or folders. Each is named after its file or folder name. "
            "A folder containing only subfolders (e.g. one per model) gives one dataset per subfolder, "
            "named <folder>/<subfolder>."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Where to write results; each dataset gets a <dataset>/ folder with metrics.json, "
            f"zipf.csv and zipf.png (default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=(
            "Analyse only each dataset's first N word tokens, so length-sensitive metrics are comparable "
            f"(default: {DEFAULT_MAX_TOKENS})."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    output_dir = args.output_dir or DEFAULT_OUTPUT_DIR
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))

    # Each dataset is named after its file or folder; names must be unique so outputs don't clash.
    names, datasets = zip(*dataset_paths(args.inputs))
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        parser.error("inputs must have distinct names, but these repeat: " + ", ".join(duplicates))

    # Each input is treated as its own dataset so results can be compared.
    logger.info("Analysing %d dataset(s); results will go to %s", len(names), output_dir)
    run_start = time.perf_counter()
    for index, (name, path) in enumerate(zip(names, datasets), start=1):
        dataset_start = time.perf_counter()
        dataset_dir = output_dir / name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        documents = load_documents([path])
        logger.info("[%d/%d] %s: %d document(s)", index, len(names), name, len(documents))
        processed_documents = process_documents(documents, args.max_tokens)

        logger.info("  calculating metrics...")
        results = calculate_metrics(processed_documents)
        (dataset_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

        tokens = all_tokens(processed_documents)
        rows = zipf_table(tokens)
        write_zipf_table(rows, dataset_dir / "zipf.csv")
        if rows:
            logger.info("  plotting the Zipf distribution...")
            plot_zipf(rows, dataset_dir / "zipf.png", title=name, slope=zipf_slope(tokens))
        else:
            logger.warning("  no words found, so there is no Zipf plot for %s", name)

        logger.info(
            "  done in %.1fs: %s words, %s distinct -> %s",
            time.perf_counter() - dataset_start,
            f"{results.get('word_count', 0):,}",
            f"{results.get('type_count', 0):,}",
            dataset_dir,
        )
    logger.info("All done: %d dataset(s) in %.1fs", len(names), time.perf_counter() - run_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
