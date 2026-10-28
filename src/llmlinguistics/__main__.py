import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

from .processed_document import process_documents
from .data_loader import load_documents
from .metric_calculator import calculate_metrics
from .metrics.base import all_tokens
from .metrics.zipf import zipf_table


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
        help="One or more dataset files or folders.",
    )
    parser.add_argument(
        "--zipf-dir",
        type=Path,
        help="Also write each dataset's Zipf table (every word, ranked by frequency) to DIR/<dataset>.csv.",
    )
    args = parser.parse_args(argv)

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))

    if args.zipf_dir:
        args.zipf_dir.mkdir(parents=True, exist_ok=True)

    # Each input is treated as its own dataset so results can be compared.
    results = {}
    for path in args.inputs:
        processed_documents = process_documents(load_documents([path]))
        results[str(path)] = calculate_metrics(processed_documents)
        if args.zipf_dir:
            write_zipf_table(zipf_table(all_tokens(processed_documents)), args.zipf_dir / f"{path.stem}.csv")
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
