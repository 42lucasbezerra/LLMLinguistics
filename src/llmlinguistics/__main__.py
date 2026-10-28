import argparse
import csv
import json
import logging
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .processed_document import process_documents
from .data_loader import load_documents
from .metric_calculator import calculate_metrics
from .metrics.base import all_tokens
from .metrics.zipf import zipf_table

DEFAULT_OUTPUT_DIR = Path("outputs")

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
        help="One or more dataset files or folders. Each is named after its file or folder name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Where to write metrics/<dataset>.json and zipf/<dataset>.csv "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    output_dir = args.output_dir or DEFAULT_OUTPUT_DIR

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))

    # Each input is a dataset named after its file or folder; names must be unique so outputs don't clash.
    names = [path.stem for path in args.inputs]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        parser.error("inputs must have distinct names, but these repeat: " + ", ".join(duplicates))

    metrics_dir = output_dir / "metrics"
    zipf_dir = output_dir / "zipf"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    zipf_dir.mkdir(parents=True, exist_ok=True)

    # Each input is treated as its own dataset so results can be compared.
    logger.info("Analysing %d dataset(s); results will go to %s", len(names), output_dir)
    run_start = time.perf_counter()
    for index, (name, path) in enumerate(zip(names, args.inputs), start=1):
        dataset_start = time.perf_counter()
        documents = load_documents([path])
        logger.info("[%d/%d] %s: %d document(s)", index, len(names), name, len(documents))
        processed_documents = process_documents(documents)
        logger.info("  calculating metrics...")
        results = calculate_metrics(processed_documents)
        (metrics_dir / f"{name}.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        write_zipf_table(zipf_table(all_tokens(processed_documents)), zipf_dir / f"{name}.csv")
        logger.info(
            "  done in %.1fs: %s words, %s distinct",
            time.perf_counter() - dataset_start,
            f"{results.get('word_count', 0):,}",
            f"{results.get('type_count', 0):,}",
        )
    logger.info(
        "All done: %d dataset(s) in %.1fs. Metrics in %s, Zipf tables in %s",
        len(names),
        time.perf_counter() - run_start,
        metrics_dir,
        zipf_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
